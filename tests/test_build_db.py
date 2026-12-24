"""Verify the DB builder with offline chemical and input fixtures.

The large train regression is opt-in via CASMI_DB_FULL_TRAIN_TEST=1. Normal
tests do not download data, install packages, or execute a Kaggle job.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

ROOT = Path(__file__).resolve().parents[1]
BENZOIC = "O=C(O)c1ccccc1"
BENZOATE = "O=C([O-])c1ccccc1"
PHENYLALANINE = "N[C@@H](Cc1ccccc1)C(=O)O"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
_FULL_KEY_BUILDER: ModuleType | None = None


def init_full_key_worker() -> None:
    """Import the standalone scorer once in each spawned full-regression worker."""
    global _FULL_KEY_BUILDER
    RDLogger.DisableLog("rdApp.*")
    spec = importlib.util.spec_from_file_location(
        "db_full_key_worker", ROOT / "pipeline/1_build_db/build_db.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import full regression scorer")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _FULL_KEY_BUILDER = module


def check_full_key_batch(smiles_values: list[str]) -> int:
    """Return the number of stereo-removal mismatches without exposing structures.

    Args:
        smiles_values: A batch of distinct train SMILES.

    Returns:
        The number whose official key changes after removing stereochemistry.
    """
    if _FULL_KEY_BUILDER is None:
        raise RuntimeError("Full regression worker was not initialized")
    mismatches = 0
    for smiles in smiles_values:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Invalid structure in full train regression")
        flat = Chem.MolToSmiles(mol, isomericSmiles=False)
        mismatches += _FULL_KEY_BUILDER.official_key(
            smiles
        ) != _FULL_KEY_BUILDER.official_key(flat)
    return mismatches


@pytest.fixture(scope="module")
def builder() -> ModuleType:
    """Import the standalone module without its executable dependency bootstrap."""
    spec = importlib.util.spec_from_file_location(
        "build_db_test_module", ROOT / "pipeline/1_build_db/build_db.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.init_worker()
    return module


def write_tier(
    directory: Path,
    prefix: str,
    smiles: list[str],
    *,
    extra: bool = False,
) -> dict[str, Path]:
    """Write independently aligned PubChem arrays with distinct metadata values.

    Args:
        directory: Destination for the fixture arrays.
        prefix: Filename prefix, including the trailing underscore.
        smiles: SMILES in ascending exact mass order.
        extra: Whether to use the delta/growth schema without patents.

    Returns:
        The semantic array names mapped to their paths.
    """
    directory.mkdir(parents=True, exist_ok=True)
    encoded = [value.encode("ascii") for value in smiles]
    arrays = {
        "mass": np.array(
            [Descriptors.ExactMolWt(Chem.MolFromSmiles(value)) for value in smiles],
            dtype=np.float64,
        ),
        "off": np.array(
            [0, *np.cumsum([len(value) for value in encoded])], dtype=np.int64
        ),
        "smiles": np.frombuffer(b"".join(encoded), dtype=np.uint8),
        "ik14": np.array(
            [Chem.MolToInchiKey(Chem.MolFromSmiles(value))[:14] for value in smiles],
            dtype="S14",
        ),
        "cid": np.arange(len(smiles), dtype=np.int32) * 10,
        "lsid": np.arange(len(smiles), dtype=np.float16) + 1,
        "lpmid": np.arange(len(smiles), dtype=np.float16) + 2,
        "np": np.array([index % 8 for index in range(len(smiles))], dtype=np.uint8),
        "lotus_refs": np.arange(len(smiles), dtype=np.uint32 if extra else np.uint16),
    }
    if not extra:
        arrays["lpatent"] = np.arange(len(smiles), dtype=np.float16) + 3
    paths = {}
    for name, values in arrays.items():
        paths[name] = directory / f"{prefix}{name}.npy"
        np.save(paths[name], values, allow_pickle=False)
    return paths


def reduce_parts(builder: ModuleType, directory: Path) -> pl.DataFrame:
    """Reduce all occupied fixture bins and return the final rows."""
    part_files = sorted((directory / "parts").glob("*.parquet"))
    bins = sorted(set(pl.read_parquet(part_files, columns=["bin"])["bin"].to_list()))
    structure_dir = directory / "structures"
    structure_dir.mkdir()
    for bin_value in bins:
        builder.reduce_bin(
            str(directory / "parts/*.parquet"),
            bin_value,
            structure_dir / f"mass_{bin_value:04d}.parquet",
        )
    return pl.read_parquet(sorted(structure_dir.glob("*.parquet")))


@pytest.mark.parametrize(
    ("smiles", "status"),
    [
        ("O=C([O-])c1ccccc1.[Na+]", "multi"),
        ("[13CH3]c1ccccc1C(=O)O", "isotope"),
        ("CCO", "mass"),
        ("C" * 100, "mass"),
        ("not_a_smiles", "parse"),
        ("", "parse"),
    ],
)
def test_external_filter_reasons(builder: ModuleType, smiles: str, status: str) -> None:
    """Reject unsupported records with the appropriate audit reason."""
    actual_status, row = builder.process_record(smiles, builder.PUBCHEM, {})
    assert actual_status == status
    assert row is None


def test_train_isotope_is_removed_from_all_chemical_fields(builder: ModuleType) -> None:
    """Normalize train isotope labels consistently with its stored SMILES."""
    status, row = builder.process_record("[13CH3]c1ccccc1C(=O)O", builder.TRAIN, {})
    assert status == "kept"
    assert row is not None
    flat_mol = Chem.MolFromSmiles(row["smiles"])
    assert flat_mol is not None
    assert all(atom.GetIsotope() == 0 for atom in flat_mol.GetAtoms())
    assert row["mass"] == pytest.approx(Descriptors.ExactMolWt(flat_mol), abs=1e-10)
    assert row["formula"] == "C8H8O2"
    assert row["ikey"] == Chem.MolToInchiKey(flat_mol)[:14]


def test_train_multicomponent_record_is_not_admitted(builder: ModuleType) -> None:
    """Enforce Policy's single-component rule even if a train source changes."""
    status, row = builder.process_record("O=C([O-])c1ccccc1.[Na+]", builder.TRAIN, {})
    assert status == "multi"
    assert row is None


def test_pubchem_uses_supplied_identity_without_inchi_call(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use a supplied PubChem key without recomputing its InChI representation."""

    def reject_inchi(*args: object, **kwargs: object) -> str:
        """Reject unnecessary work on the optimized PubChem path."""
        raise AssertionError("Supplied PubChem key was recomputed")

    monkeypatch.setattr(builder, "MolToInchiKey", reject_inchi)
    status, row = builder.process_record(
        BENZOIC, builder.PUBCHEM, {"ikey": "AAAAAAAAAAAAAA"}
    )
    assert status == "kept"
    assert row is not None and row["ikey"] == "AAAAAAAAAAAAAA"


def test_pubchem_reuses_smiles_and_preserves_computed_descriptors(
    builder: ModuleType,
) -> None:
    """Keep stereo-free input text while retaining RDKit-derived output values."""
    supplied = "OC(=O)c1ccccc1"
    _, fast = builder.process_record(
        supplied, builder.PUBCHEM, {"ikey": "WPYMKLBDIGXBTP"}
    )
    _, fallback = builder.process_record(supplied, builder.PUBCHEM, {"ikey": None})
    _, coconut = builder.process_record(supplied, builder.COCONUT, {})
    assert fast is not None and fallback is not None and coconut is not None
    assert fast["smiles"] == fallback["smiles"] == supplied
    assert coconut["smiles"] == BENZOIC
    assert fast["ikey"] == fallback["ikey"] == coconut["ikey"] == "WPYMKLBDIGXBTP"
    for name in fast:
        if name not in {"smiles", "ikey"}:
            assert fast[name] == fallback[name]


def test_pubchem_stereo_fallback_is_still_normalized(builder: ModuleType) -> None:
    """Normalize unexpected stereochemistry rather than preserving stereo markers."""
    status, row = builder.process_record(PHENYLALANINE, builder.PUBCHEM, {})
    assert status == "kept"
    assert row is not None and row["smiles"] == "NC(Cc1ccccc1)C(=O)O"


def test_key_fallback_is_counted_separately_from_record_counts(
    builder: ModuleType, tmp_path: Path
) -> None:
    """Count a missing supplied key without inflating the number of input records."""
    path = tmp_path / "fallback.parquet"
    counts, checks = builder.process_batch(
        [(BENZOIC, {"ikey": None})], builder.PUBCHEM, path, key_check_every=1
    )
    assert counts == {"kept": 1}
    assert checks["computed"] == 1
    assert checks["mismatch"] == 0
    assert pl.read_parquet(path)["ikey"].item() == "WPYMKLBDIGXBTP"


@pytest.mark.parametrize("wrong_count", [1, 200])
def test_key_sampling_counts_errors_and_rejects_misaligned_arrays(
    builder: ModuleType, tmp_path: Path, wrong_count: int
) -> None:
    """Keep sparse disagreements but atomically reject a misaligned key array."""
    path = tmp_path / "keys.parquet"
    records = [
        (
            BENZOIC,
            {"ikey": "AAAAAAAAAAAAAA" if index < wrong_count else "WPYMKLBDIGXBTP"},
        )
        for index in range(200)
    ]
    if wrong_count == 200:
        with pytest.raises(ValueError):
            builder.process_batch(records, builder.PUBCHEM, path, key_check_every=1)
        assert not path.exists()
    else:
        counts, checks = builder.process_batch(
            records, builder.PUBCHEM, path, key_check_every=1
        )
        assert counts == {"kept": 200}
        assert checks == {"checked": 200, "mismatch": 1, "computed": 0}
        assert path.exists()
        assert not Path(str(path) + ".tmp").exists()


@pytest.mark.parametrize("corruption", ["missing", "dtype", "length"])
def test_tier_identity_array_is_mandatory_and_typed(
    builder: ModuleType, tmp_path: Path, corruption: str
) -> None:
    """Reject absent or incompatible S14 key arrays before starting chemistry work."""
    paths = write_tier(tmp_path, "pc_", [BENZOIC])
    if corruption == "missing":
        del paths["ik14"]
    elif corruption == "dtype":
        np.save(paths["ik14"], np.array(["WPYMKLBDIGXBTP"], dtype="U14"))
    else:
        np.save(paths["ik14"], np.array([], dtype="S14"))
    with pytest.raises((ValueError, TypeError)):
        builder.validate_tier("main", paths)


def test_charged_and_unusual_element_structures_are_kept(builder: ModuleType) -> None:
    """Retain valid charged molecules and elements outside the PubChem subset."""
    _, neutral = builder.process_record(BENZOIC, builder.TRAIN, {})
    status, charged = builder.process_record(BENZOATE, builder.COCONUT, {})
    assert status == "kept"
    assert neutral is not None and charged is not None
    assert neutral["ikey"] == charged["ikey"] == "WPYMKLBDIGXBTP"
    assert neutral["formula"] != charged["formula"]
    assert neutral["charge"] == 0
    assert charged["charge"] == -1
    selenium_status, selenium = builder.process_record(
        "C[Se]c1ccccc1", builder.COCONUT, {}
    )
    assert selenium_status == "kept"
    assert selenium is not None and "Se" in selenium["formula"]


def test_reduce_stereochemistry_and_source_metadata(
    builder: ModuleType, tmp_path: Path
) -> None:
    """Merge stereoisomers while preserving provenance and observed metadata."""
    parts = tmp_path / "parts"
    parts.mkdir()
    records = [
        (builder.TRAIN, PHENYLALANINE, {"np_member": 0}),
        (builder.COCONUT, "N[C@H](Cc1ccccc1)C(=O)O", {"lsid": 2.0, "np_member": 1}),
        (builder.NP_TABLE, PHENYLALANINE, {"np_member": 2, "lotus_refs": 7}),
        (builder.PUBCHEM, PHENYLALANINE, {"pubchem_cid": 6140, "lsid": 1.0}),
        (builder.PUBCHEM, PHENYLALANINE, {"pubchem_cid": 994, "lotus_refs": 3}),
    ]
    for index, (source, smiles, docs) in enumerate(records):
        counts, checks = builder.process_batch(
            [(smiles, docs)], source, parts / f"part-{index}.parquet"
        )
        assert counts["kept"] == 1
        assert sum(counts.values()) == 1
    df_result = reduce_parts(builder, tmp_path)
    assert df_result.height == 1
    result = df_result.row(0, named=True)
    assert result["smiles"] == "NC(Cc1ccccc1)C(=O)O"
    assert result["sources"] == 15
    assert result["pubchem_cid"] == 994
    assert result["lsid"] == 2.0
    assert result["lpmid"] is None
    assert result["lpatent"] is None
    assert result["np_member"] == 3
    assert result["lotus_refs"] == 7
    assert df_result.schema["pubchem_cid"] == pl.UInt32
    assert df_result.schema["morgan_on_bits"] == pl.List(pl.UInt16)
    assert df_result.schema["sources"] == pl.UInt8
    assert df_result.columns == builder.OUTPUT_COLUMNS
    assert "key" not in df_result.columns
    assert 0 <= min(result["morgan_on_bits"]) <= max(result["morgan_on_bits"]) < 4096


def test_reduce_preserves_charge_forms_and_nulls(
    builder: ModuleType, tmp_path: Path
) -> None:
    """Keep protonation forms as different formula rows and retain unknown counts."""
    parts = tmp_path / "parts"
    parts.mkdir()
    builder.process_batch(
        [(BENZOIC, {}), (BENZOATE, {})], builder.TRAIN, parts / "part.parquet"
    )
    df_result = reduce_parts(builder, tmp_path)
    assert df_result.height == 2
    assert df_result["ikey"].n_unique() == 1
    assert set(df_result["charge"]) == {0, -1}
    assert df_result["lsid"].null_count() == 2
    assert df_result["pubchem_cid"].null_count() == 2


def test_all_rejected_batch_still_writes_a_valid_empty_part(
    builder: ModuleType, tmp_path: Path
) -> None:
    """Represent an empty batch without preventing later schema-aware reduction."""
    part = tmp_path / "part.parquet"
    counts, _ = builder.process_batch(
        [("CCO", {}), ("not_a_smiles", {})], builder.PUBCHEM, part
    )
    assert counts.get("mass") == counts.get("parse") == 1
    assert pq.read_table(part).num_rows == 0
    assert pq.read_schema(part) == builder.PART_SCHEMA
    assert builder.reduce_bin(str(part), 100, tmp_path / "unused.parquet") == 0
    assert not (tmp_path / "unused.parquet").exists()


@pytest.mark.parametrize(
    ("name", "prefix", "extra"),
    [
        ("main", "pc_", False),
        ("delta", "delta_pc_", True),
        ("growth", "growth_pc_", True),
    ],
)
def test_pubchem_arrays_remain_aligned(
    builder: ModuleType, tmp_path: Path, name: str, prefix: str, extra: bool
) -> None:
    """Decode each independent tier and keep missing patents distinct from zero."""
    smiles = ["CCO", "c1ccccc1", BENZOIC]
    paths = write_tier(tmp_path, prefix, smiles, extra=extra)
    keys = np.load(paths["ik14"])
    keys[1] = b""
    np.save(paths["ik14"], keys)
    tier = builder.validate_tier(name, paths)
    records = list(builder.tier_records(tier, 0, 3))
    assert [record[0] for record in records] == smiles
    for index, (_, docs) in enumerate(records):
        assert docs["pubchem_cid"] == (index * 10 or None)
        assert docs["np_member"] == index
        assert docs["lotus_refs"] == index
        assert docs["lsid"] == float(index + 1)
        assert docs["lpmid"] == float(index + 2)
        assert docs["lpatent"] == (None if extra else float(index + 3))
        assert docs["ikey"] == (
            None
            if index == 1
            else Chem.MolToInchiKey(Chem.MolFromSmiles(smiles[index]))[:14]
        )
    assert [row[0] for row in builder.tier_records(tier, 1, 2)] == [smiles[1]]


@pytest.mark.parametrize(
    "corruption", ["length", "offset_end", "offset_order", "mass_order", "dtype"]
)
def test_pubchem_invalid_arrays_fail_before_processing(
    builder: ModuleType, tmp_path: Path, corruption: str
) -> None:
    """Reject misalignment, malformed offsets, unsorted mass, and wrong types."""
    paths = write_tier(tmp_path, "pc_", ["CCO", "c1ccccc1", BENZOIC])
    if corruption == "length":
        np.save(paths["cid"], np.array([1, 2], dtype=np.int32))
    elif corruption == "offset_end":
        offsets = np.load(paths["off"])
        offsets[-1] += 1
        np.save(paths["off"], offsets)
    elif corruption == "offset_order":
        offsets = np.load(paths["off"])
        offsets[1] = offsets[2] + 1
        np.save(paths["off"], offsets)
    elif corruption == "mass_order":
        np.save(paths["mass"], np.load(paths["mass"])[::-1])
    else:
        np.save(paths["cid"], np.array([1, 2, 3], dtype=np.float32))
    with pytest.raises((ValueError, TypeError)):
        builder.validate_tier("main", paths)


def write_window_fixture(
    builder: ModuleType, db_dir: Path, masses: list[float]
) -> None:
    """Write artificial masses in separate bins to exercise file selection only."""
    _, seed = builder.process_record(BENZOIC, builder.TRAIN, {})
    assert seed is not None
    grouped: dict[int, list[dict]] = {}
    for index, mass in enumerate(masses):
        row = {
            **seed,
            "ikey": f"fixture-{index:02d}",
            "mass": mass,
            "sources": 1,
        }
        grouped.setdefault(int(mass // 5 * 5), []).append(row)
    directory = db_dir / "structures"
    directory.mkdir(parents=True)
    for mass_bin, rows in grouped.items():
        df_rows = pl.from_arrow(pa.Table.from_pylist(rows, schema=builder.PART_SCHEMA))
        df_rows.with_columns(pl.lit(1, dtype=pl.UInt8).alias("sources")).select(
            builder.OUTPUT_COLUMNS
        ).write_parquet(directory / f"mass_{mass_bin:04d}.parquet")


def test_load_window_includes_both_sides_of_a_bin_boundary(
    builder: ModuleType, tmp_path: Path
) -> None:
    """Read adjacent files and include exact lower and upper mass limits."""
    write_window_fixture(builder, tmp_path, [149.998, 149.999, 150.001, 150.002])
    result = builder.load_window(tmp_path, 150.0, ppm=0, min_delta=0.001)
    assert set(result["mass"]) == {149.999, 150.001}
    projected = builder.load_window(
        tmp_path, 150.0, ppm=0, min_delta=0.001, columns=["mass", "smiles"]
    )
    assert projected.columns == ["mass", "smiles"]
    assert projected.height == 2


def test_load_window_reads_intermediate_bins(
    builder: ModuleType, tmp_path: Path
) -> None:
    """Keep middle bins when a requested window spans more than two bins."""
    write_window_fixture(builder, tmp_path, [110.0, 115.0, 120.0, 125.0])
    result = builder.load_window(tmp_path, 117.5, ppm=0, min_delta=10.0)
    assert set(result["mass"]) == {110.0, 115.0, 120.0, 125.0}
    assert builder.load_window(tmp_path, 500.0).is_empty()


def test_official_key_deduplication_retains_the_best_rank(builder: ModuleType) -> None:
    """Deduplicate tautomers only after ranking and skip invalid candidate strings."""
    first = "O=C(CO)C(O)CO"
    second = "O=CC(O)C(O)CO"
    assert (
        builder.official_key(first) == builder.official_key(second) == "UQPHVQVXLPRNCX"
    )
    assert builder.official_key("not_a_smiles") is None
    assert builder.dedupe_by_official_key([first, second, "not_a_smiles", BENZOIC]) == [
        first,
        BENZOIC,
    ]
    assert builder.dedupe_by_official_key([first, BENZOIC], limit=1) == [first]


@pytest.fixture
def local_inputs(tmp_path: Path) -> dict[str, Path]:
    """Prepare every input needed by main without network access or real data."""
    competition = tmp_path / "competition"
    prior = tmp_path / "prior"
    knowledge = tmp_path / "knowledge"
    for path in (competition, prior, knowledge):
        path.mkdir()
    pl.DataFrame(
        {"normalized_smiles": [BENZOIC, BENZOIC, PHENYLALANINE]}
    ).write_parquet(competition / "train.parquet")
    mass = Descriptors.ExactMolWt(Chem.MolFromSmiles(BENZOIC))
    pl.DataFrame(
        {
            "molecule_id": ["fixture-one", "fixture-one"],
            "precursor_mz": [mass + 1.007276, mass - 1.007276],
            "adduct": ["[M+H]+", "[M-H]-"],
        }
    ).write_parquet(competition / "test.parquet")
    # A deliberately different CSV order catches positional metadata assignment.
    pl.DataFrame(
        {
            "log1p_patents": [3.0, 9.0],
            "np_npatlas": [0, 0],
            "smiles": [BENZOIC, ASPIRIN],
            "np_coconut": [0, 1],
            "log1p_pubmed": [2.0, 9.0],
            "pubchem_cid": [243, 0],
            "np_lotus": [1, 0],
            "log1p_substances": [4.0, 9.0],
        }
    ).write_csv(prior / "pool_popularity.csv")
    pl.DataFrame(
        {
            "n_references": [7],
            "in_npatlas": [True],
            "smiles": [BENZOIC],
            "in_lotus": [True],
        }
    ).write_parquet(knowledge / "natural_products.parquet")
    write_tier(prior / "casmi26-pubchem-tier", "pc_", [BENZOIC, PHENYLALANINE, ASPIRIN])
    write_tier(prior, "delta_pc_", [BENZOIC], extra=True)
    write_tier(prior, "growth_pc_", [ASPIRIN], extra=True)
    coconut_zip = tmp_path / "coconut.zip"
    with zipfile.ZipFile(coconut_zip, "w") as archive:
        archive.writestr(
            "coconut_csv_lite-11-2026.csv", f"canonical_smiles\n{BENZOIC}\n{ASPIRIN}\n"
        )
    return {
        "competition_dir": competition,
        "prior_dir": prior,
        "knowledge_dir": knowledge,
        "coconut_zip": coconut_zip,
    }


def build_config(
    builder: ModuleType, root: Path, inputs: dict[str, Path], **overrides: object
) -> object:
    """Return an isolated configuration with all outputs outside attached inputs."""
    values = {
        **inputs,
        "mode": "map",
        "shard_index": 0,
        "shard_count": 1,
        "work_dir": root / "work",
        "map_dir": root / "map",
        "db_dir": root / "db",
        "input_root": root / "attached",
        "batch_size": 2,
        "n_workers": 1,
        "tier_names": ("main", "delta", "growth"),
    } | overrides
    values["input_root"].mkdir(parents=True, exist_ok=True)
    return builder.Config(**values)


def attach_map(map_dir: Path, destination: Path) -> Path:
    """Copy only Dataset-required files, without assuming a fixed nesting depth."""
    destination.mkdir(parents=True)
    for path in [
        map_dir / "map_manifest.json",
        *sorted(map_dir.glob("part-*.parquet")),
    ]:
        shutil.copy2(path, destination / path.name)
    return destination


def run_map(
    builder: ModuleType, root: Path, inputs: dict[str, Path], **overrides: object
) -> tuple[object, dict]:
    """Execute one offline Map run and return its configuration and manifest."""
    config = build_config(builder, root, inputs, **overrides)
    builder.main(config)
    manifest = json.loads((config.map_dir / "map_manifest.json").read_text())
    return config, manifest


def run_reduce(
    builder: ModuleType,
    root: Path,
    inputs: dict[str, Path],
    input_root: Path,
    **overrides: object,
) -> tuple[object, dict]:
    """Reduce attached Map Datasets without performing downloads or Map work."""
    config = build_config(
        builder, root, inputs, mode="reduce", input_root=input_root, **overrides
    )
    builder.main(config)
    return config, json.loads((config.db_dir / "manifest.json").read_text())


def artifact_hashes(db_dir: Path) -> dict[str, str]:
    """Hash only reusable DB content, excluding timestamps and execution logs."""
    paths = [
        *sorted((db_dir / "structures").glob("*.parquet")),
        db_dir / "bit_counts.npz",
    ]
    return {
        path.relative_to(db_dir).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in paths
    }


@pytest.fixture
def complete_map(
    builder: ModuleType, tmp_path: Path, local_inputs: dict[str, Path]
) -> tuple[object, dict, Path]:
    """Build and attach a complete single-shard fixture Map Dataset."""
    config, manifest = run_map(builder, tmp_path / "source", local_inputs)
    attached = tmp_path / "input/a"
    attach_map(config.map_dir, attached)
    return config, manifest, attached


def test_main_offline_pipeline_and_deterministic_artifacts(
    builder: ModuleType, tmp_path: Path, local_inputs: dict[str, Path]
) -> None:
    """Build Map then Reduce twice and verify the final schema and bit statistics."""
    outputs = []
    for index in range(2):
        root = tmp_path / f"run-{index}"
        config, map_manifest = run_map(builder, root, local_inputs)
        assert map_manifest["status"] == "complete" and map_manifest["kind"] == "map"
        assert map_manifest["small_jobs_total"] == len(
            [name for name in map_manifest["parts"] if name.startswith("part-small-")]
        )
        assert all((config.map_dir / name).is_file() for name in map_manifest["parts"])
        attach_map(config.map_dir, config.input_root / "dataset/db_v1_map")
        reduced, manifest = run_reduce(
            builder, root / "reduce", local_inputs, config.input_root
        )
        assert manifest["status"] == "complete" and manifest["is_partial"] is False
        assert "map_elapsed_s" not in manifest
        assert len(manifest["map_runs"]) == 1
        df_structures = pl.read_parquet(
            sorted((reduced.db_dir / "structures").glob("*.parquet"))
        )
        assert df_structures.height == 3
        benzoic = df_structures.filter(pl.col("ikey") == "WPYMKLBDIGXBTP").row(
            0, named=True
        )
        assert benzoic["sources"] == 15
        assert benzoic["pubchem_cid"] == 243
        assert benzoic["lsid"] == 4.0 and benzoic["lpmid"] == 2.0
        assert benzoic["lpatent"] == 3.0
        assert benzoic["np_member"] == 7 and benzoic["lotus_refs"] == 7
        aspirin_key = Chem.MolToInchiKey(Chem.MolFromSmiles(ASPIRIN))[:14]
        aspirin = df_structures.filter(pl.col("ikey") == aspirin_key).row(0, named=True)
        assert aspirin["lpatent"] == 5.0 and aspirin["lsid"] == 3.0
        with np.load(reduced.db_dir / "bit_counts.npz") as bit_counts:
            for source, name in enumerate(("train", "coconut", "np_table", "pubchem")):
                selected = df_structures.filter(
                    (pl.col("sources") & (1 << source)) != 0
                )
                expected = np.zeros(4096, dtype=np.int64)
                for bits in selected["morgan_on_bits"]:
                    expected[bits.to_numpy()] += 1
                np.testing.assert_array_equal(bit_counts[name], expected)
                assert int(bit_counts[f"{name}_rows"]) == selected.height
        outputs.append(artifact_hashes(reduced.db_dir))
    assert outputs[0] == outputs[1]


def test_shards_cover_all_ranges_and_reduce_to_identical_artifacts(
    builder: ModuleType,
    tmp_path: Path,
    local_inputs: dict[str, Path],
    complete_map: tuple[object, dict, Path],
) -> None:
    """Interleave tiers across two shards and preserve the single-shard output."""
    _, full_manifest, attached = complete_map
    full, _ = run_reduce(builder, tmp_path / "baseline", local_inputs, attached.parent)
    shard_input = tmp_path / "sharded-input"
    shard_names = []
    for shard in range(2):
        config, manifest = run_map(
            builder,
            tmp_path / f"shard-{shard}",
            local_inputs,
            shard_index=shard,
            shard_count=2,
        )
        assert manifest["status"] == "complete"
        names = set(manifest["parts"])
        if shard:
            assert not any(name.startswith("part-small-") for name in names)
            assert manifest["small_jobs_total"] is None
        shard_names.append(names)
        attach_map(config.map_dir, shard_input / ("a" if shard == 0 else "b/db_v1_map"))
    assert not shard_names[0] & shard_names[1]
    assert shard_names[0] | shard_names[1] == set(full_manifest["parts"])
    assert {name for name in shard_names[0] if not name.startswith("part-small-")} == {
        "part-main-000000000.parquet",
        "part-delta-000000000.parquet",
    }
    reduced, _ = run_reduce(
        builder, tmp_path / "sharded-reduce", local_inputs, shard_input
    )
    assert artifact_hashes(reduced.db_dir) == artifact_hashes(full.db_dir)


def test_resume_uses_attached_parts_and_skips_completed_small_sources(
    builder: ModuleType,
    tmp_path: Path,
    local_inputs: dict[str, Path],
    complete_map: tuple[object, dict, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resume only missing parts without refetching completed COCONUT input."""
    _, complete, attached = complete_map
    baseline, _ = run_reduce(
        builder, tmp_path / "baseline", local_inputs, attached.parent
    )
    first, first_manifest = run_map(
        builder,
        tmp_path / "first",
        local_inputs,
        shard_index=0,
        shard_count=2,
    )
    input_root = tmp_path / "resume-input"
    first_attached = attach_map(first.map_dir, input_root / "a")
    # Both failed and partial runs contain reusable completed parts.
    previous = json.loads((first_attached / "map_manifest.json").read_text())
    previous["status"] = "failed"
    (first_attached / "map_manifest.json").write_text(json.dumps(previous))

    def reject_coconut(*args: object, **kwargs: object) -> tuple[Path, str]:
        """Reject a redundant COCONUT fetch when all small-source parts exist."""
        raise AssertionError("Completed small sources were read again")

    monkeypatch.setattr(builder, "prepare_coconut", reject_coconut)
    resumed, rest = run_map(
        builder,
        tmp_path / "rest",
        local_inputs,
        input_root=input_root,
    )
    assert rest["status"] == "complete"
    assert not any(name.startswith("part-small-") for name in rest["parts"])
    assert not set(rest["parts"]) & set(first_manifest["parts"])
    assert set(rest["parts"]) | set(first_manifest["parts"]) == set(complete["parts"])
    assert not any(
        (resumed.map_dir / name).exists() for name in first_manifest["parts"]
    )
    attach_map(resumed.map_dir, input_root / "b/db_v1_map")
    reduced, manifest = run_reduce(
        builder, tmp_path / "resumed-reduce", local_inputs, input_root
    )
    assert manifest["status"] == "complete"
    assert artifact_hashes(reduced.db_dir) == artifact_hashes(baseline.db_dir)


def test_zero_map_time_limit_stops_normally_and_counts_remaining_parts(
    builder: ModuleType,
    tmp_path: Path,
    local_inputs: dict[str, Path],
    complete_map: tuple[object, dict, Path],
) -> None:
    """Save a resumable empty partial run rather than raising at the time limit."""
    _, complete, _ = complete_map
    config, partial = run_map(
        builder, tmp_path / "zero", local_inputs, map_time_limit_s=0
    )
    assert partial["status"] == "partial"
    assert partial["parts"] == {}
    assert partial["remaining_parts"] == len(complete["parts"])
    assert not list(config.map_dir.glob("part-*.parquet"))


def test_main_marks_a_tier_limited_reduction_as_partial(
    builder: ModuleType, tmp_path: Path, local_inputs: dict[str, Path]
) -> None:
    """Distinguish a successful limited smoke DB from a full database."""
    config, _ = run_map(builder, tmp_path / "smoke", local_inputs, max_tier_rows=1)
    attach_map(config.map_dir, config.input_root / "dataset")
    reduced, manifest = run_reduce(
        builder,
        tmp_path / "reduce",
        local_inputs,
        config.input_root,
        max_tier_rows=1,
    )
    assert manifest["status"] == "complete" and manifest["is_partial"] is True
    with pytest.raises((FileExistsError, ValueError)):
        builder.main(reduced)


@pytest.mark.parametrize("setting", ["batch_size", "max_tier_rows"])
@pytest.mark.parametrize("mode", ["map", "reduce"])
def test_attached_manifest_settings_must_match_the_current_run(
    builder: ModuleType,
    tmp_path: Path,
    local_inputs: dict[str, Path],
    complete_map: tuple[object, dict, Path],
    setting: str,
    mode: str,
) -> None:
    """Reject mixed smoke or batch layouts in both continuation and reduction."""
    _, _, attached = complete_map
    path = attached / "map_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["settings"][setting] = 1
    path.write_text(json.dumps(manifest))
    config = build_config(
        builder,
        tmp_path / "incompatible",
        local_inputs,
        mode=mode,
        input_root=attached.parent,
    )
    with pytest.raises(ValueError):
        builder.main(config)


@pytest.mark.parametrize("field", ["versions", "tiers", "small_jobs_total", "coconut"])
def test_reduce_rejects_incompatible_map_manifests(
    builder: ModuleType,
    tmp_path: Path,
    local_inputs: dict[str, Path],
    complete_map: tuple[object, dict, Path],
    field: str,
) -> None:
    """Reject differing dependency, tier, small-job, or COCONUT identities."""
    _, _, attached = complete_map
    duplicate = attached.parent / "other"
    shutil.copytree(attached, duplicate)
    path = duplicate / "map_manifest.json"
    manifest = json.loads(path.read_text())
    if field == "versions":
        manifest["versions"]["pyarrow"] = "0.0.0"
    elif field == "tiers":
        manifest["tiers"]["main"]["rows"] += 1
    elif field == "small_jobs_total":
        manifest["small_jobs_total"] += 1
    else:
        manifest["inputs"]["coconut"]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        run_reduce(builder, tmp_path / "reject", local_inputs, attached.parent)


@pytest.mark.parametrize("corruption", ["missing_entry", "missing_file", "row_count"])
def test_reduce_rejects_incomplete_or_inconsistent_parts(
    builder: ModuleType,
    tmp_path: Path,
    local_inputs: dict[str, Path],
    complete_map: tuple[object, dict, Path],
    corruption: str,
) -> None:
    """Reject missing ranges, missing Dataset files, and inconsistent kept counts."""
    _, _, attached = complete_map
    path = attached / "map_manifest.json"
    manifest = json.loads(path.read_text())
    name = "part-main-000000000.parquet"
    if corruption == "missing_entry":
        del manifest["parts"][name]
    elif corruption == "missing_file":
        (attached / name).unlink()
    else:
        manifest["parts"][name]["counts"]["kept"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises((ValueError, FileNotFoundError)) as error:
        run_reduce(builder, tmp_path / "reject", local_inputs, attached.parent)
    assert name in str(error.value)


def test_duplicate_parts_warn_and_ignore_unlisted_or_temporary_files(
    builder: ModuleType,
    tmp_path: Path,
    local_inputs: dict[str, Path],
    complete_map: tuple[object, dict, Path],
) -> None:
    """Use listed parts once, ignore stray files, and warn on duplicates."""
    _, _, attached = complete_map
    baseline, _ = run_reduce(
        builder, tmp_path / "baseline", local_inputs, attached.parent
    )
    duplicate = attached.parent / "duplicate/db_v1_map"
    shutil.copytree(attached, duplicate)
    duplicate_manifest = duplicate / "map_manifest.json"
    metadata = json.loads(duplicate_manifest.read_text())
    metadata["script_sha256"] = "different-config-and-script-record-only"
    duplicate_manifest.write_text(json.dumps(metadata))
    (attached / "part-main-999999999.parquet").write_bytes(b"not parquet")
    (attached / "part-main-888888888.parquet.tmp").write_bytes(b"unfinished")
    messages = []
    original_warning = builder.LOGGER.warning

    def capture_warning(message: str, *args: object, **kwargs: object) -> None:
        """Capture warnings even when the script configures a nonpropagating logger."""
        messages.append(message % args if args else message)
        original_warning(message, *args, **kwargs)

    from unittest.mock import patch

    with patch.object(builder.LOGGER, "warning", side_effect=capture_warning):
        reduced, manifest = run_reduce(
            builder, tmp_path / "duplicate", local_inputs, attached.parent
        )
    assert messages
    assert artifact_hashes(reduced.db_dir) == artifact_hashes(baseline.db_dir)
    assert sum(item["read"] for item in manifest["map_counts"].values()) == sum(
        sum(part["counts"].values())
        for part in json.loads((attached / "map_manifest.json").read_text())[
            "parts"
        ].values()
    )


@pytest.mark.parametrize("field", ["map_dir", "db_dir", "work_dir"])
def test_output_directories_cannot_be_attached_inputs(
    builder: ModuleType, tmp_path: Path, local_inputs: dict[str, Path], field: str
) -> None:
    """Reject output nesting under input_root for every configured output location."""
    input_root = tmp_path / "input"
    config = build_config(
        builder,
        tmp_path / "unsafe",
        local_inputs,
        input_root=input_root,
        **{field: input_root / "output"},
    )
    with pytest.raises(ValueError):
        builder.validate_config(config)


@pytest.mark.parametrize(
    "overrides",
    [
        {"mode": "unsupported"},
        {"shard_count": 0},
        {"shard_index": -1},
        {"shard_index": 2, "shard_count": 2},
        {"map_time_limit_s": -1},
    ],
)
def test_invalid_map_configuration_is_rejected(
    builder: ModuleType,
    tmp_path: Path,
    local_inputs: dict[str, Path],
    overrides: dict[str, object],
) -> None:
    """Reject invalid execution modes, shard assignments, and wall-time limits."""
    config = build_config(builder, tmp_path / "invalid", local_inputs, **overrides)
    with pytest.raises(ValueError):
        builder.validate_config(config)


def test_manifest_discovery_follows_symlinks_without_duplicate_paths(
    builder: ModuleType,
    tmp_path: Path,
) -> None:
    """Find the same Dataset manifest once through multiple mounted symlinks."""
    source = tmp_path / "dataset"
    source.mkdir()
    (source / "map_manifest.json").write_text("{}")
    input_root = tmp_path / "input"
    input_root.mkdir()
    (input_root / "first").symlink_to(source, target_is_directory=True)
    (input_root / "second").symlink_to(source, target_is_directory=True)
    assert builder.find_map_manifests(input_root) == [
        (source / "map_manifest.json").resolve()
    ]


def test_map_has_no_queued_work_beyond_worker_count(
    builder: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bound submitted but unfinished tasks to n_workers without a waiting queue."""
    outstanding: dict[Future, tuple] = {}
    maximum = 0

    class FakeExecutor:
        """Expose queue growth by delaying completion until wait is called."""

        def __init__(self, **kwargs: object) -> None:
            """Accept the standard executor's worker and initialization settings."""

        def submit(self, function: object, *args: object, **kwargs: object) -> Future:
            """Record a task that has not completed yet."""
            nonlocal maximum
            future = Future()
            outstanding[future] = (function, args, kwargs)
            maximum = max(maximum, len(outstanding))
            return future

        def shutdown(self, **kwargs: object) -> None:
            """Assert that normal shutdown has drained every submitted task."""
            assert not outstanding

    def finish_one(futures: object, **kwargs: object) -> tuple[set, set]:
        """Complete exactly one submitted task to force the scheduler to drain."""
        future = next(iter(futures))
        function, args, named = outstanding.pop(future)
        future.set_result(function(*args, **named))
        return {future}, set(futures) - {future}

    monkeypatch.setattr(builder, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(builder, "wait", finish_one)
    directory = tmp_path / "map"
    directory.mkdir()
    config = builder.Config(n_workers=2, map_dir=directory)
    jobs = [
        builder.BatchJob(
            builder.TRAIN,
            index,
            directory / f"part-small-0-{index:06d}.parquet",
            records=[(BENZOIC, {})],
        )
        for index in range(7)
    ]
    assert builder.map_inputs(jobs, config) is False
    assert maximum == 2


@pytest.mark.parametrize(
    "worker_failure", [False, True], ids=["success", "worker-error"]
)
def test_map_with_spawned_workers(
    tmp_path: Path, local_inputs: dict[str, Path], worker_failure: bool
) -> None:
    """Complete or fail real spawn workers without hanging or installing packages."""
    if worker_failure:
        path = local_inputs["prior_dir"] / "casmi26-pubchem-tier/pc_smiles.npy"
        values = np.load(path)
        values[0] = 255
        np.save(path, values, allow_pickle=False)
    config_values = {
        **{key: str(value) for key, value in local_inputs.items()},
        "work_dir": str(tmp_path / "spawn-work"),
        "map_dir": str(tmp_path / "spawn-map"),
        "db_dir": str(tmp_path / "spawn-db"),
        "input_root": str(tmp_path / "spawn-input"),
    }
    code = "\n".join(
        [
            "import json, sys",
            "from pathlib import Path",
            "sys.path.insert(0, sys.argv[1])",
            "import build_db",
            "raw = json.loads(sys.argv[2])",
            "values = {key: Path(value) for key,value in raw.items()}",
            "config = build_db.Config(**values, mode='map', shard_count=1,",
            "    n_workers=2, batch_size=2)",
            "build_db.main(config)",
        ]
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(ROOT / "pipeline/1_build_db"),
            json.dumps(config_values),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    manifest = json.loads((tmp_path / "spawn-map/map_manifest.json").read_text())
    if worker_failure:
        assert result.returncode != 0, result.stdout + result.stderr
        assert manifest["status"] == "failed"
        assert "UnicodeDecodeError" in manifest["error"]
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert manifest["status"] == "complete"


def test_map_timeout_stops_owned_spawn_workers(tmp_path: Path) -> None:
    """Terminate freshly spawned workers when the no-progress deadline expires."""
    code = "\n".join(
        [
            "import multiprocessing, sys",
            "from pathlib import Path",
            "sys.path.insert(0, sys.argv[1])",
            "import build_db",
            "config = build_db.Config(n_workers=2, batch_timeout_s=0.000001,",
            "    map_dir=Path(sys.argv[2]).parent)",
            "job = build_db.BatchJob(source=build_db.TRAIN, number=0,",
            f"    part_path=Path(sys.argv[2]), records=[({BENZOIC!r}, {{}})])",
            "try:",
            "    build_db.map_inputs([job], config)",
            "except TimeoutError:",
            "    assert not multiprocessing.active_children(), 'Owned workers remain'",
            "else:",
            "    raise AssertionError('The no-progress timeout did not fire')",
        ]
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(ROOT / "pipeline/1_build_db"),
            str(tmp_path / "timed-out-part.parquet"),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(
    os.environ.get("CASMI_DB_FULL_TRAIN_TEST") != "1"
    or not (ROOT / "data/train.parquet").exists(),
    reason="Full train regression is explicitly opt-in and requires local train data.",
)
def test_full_train_regression(builder: ModuleType, tmp_path: Path) -> None:
    """Reproduce the documented train-only row counts and chlorogenic-acid window."""
    df_train = pl.read_parquet(
        ROOT / "data/train.parquet", columns=["normalized_smiles"]
    ).unique()
    parts = tmp_path / "parts"
    parts.mkdir()
    counts: Counter = Counter()
    for index, df_batch in enumerate(df_train.iter_slices(20_000)):
        records = [(smiles, {}) for smiles in df_batch["normalized_smiles"]]
        counts.update(
            builder.process_batch(
                records, builder.TRAIN, parts / f"part-{index:03d}.parquet"
            )[0]
        )
    assert counts["kept"] == 276_823
    assert counts["mass"] == 743
    assert counts["parse"] == 0
    df_structures = reduce_parts(builder, tmp_path)
    assert df_structures.height == 275_206
    assert len(list((tmp_path / "structures").glob("*.parquet"))) == 240
    strict = builder.load_window(tmp_path, 354.0955)
    assert strict.height == 37
    assert strict.filter(pl.col("formula") == "C16H18O9").height == 9
    chlorogenic = strict.filter(pl.col("ikey") == "CWVRJTMFETXNAD").row(0, named=True)
    assert len(chlorogenic["morgan_on_bits"]) == 46
    assert builder.load_window(tmp_path, 354.0955, min_delta=0.005).height == 46


@pytest.mark.skipif(
    os.environ.get("CASMI_DB_FULL_TRAIN_TEST") != "1"
    or not (ROOT / "data/train.parquet").exists(),
    reason="Full train key regression is opt-in and requires local train data.",
)
def test_full_train_official_keys_ignore_stereochemistry(builder: ModuleType) -> None:
    """Check official-key invariance for every distinct train SMILES."""
    values = pl.read_parquet(
        ROOT / "data/train.parquet", columns=["normalized_smiles"]
    )["normalized_smiles"].unique()
    executor = ProcessPoolExecutor(
        max_workers=min(12, os.cpu_count() or 1),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=init_full_key_worker,
    )
    try:
        futures = [
            executor.submit(check_full_key_batch, values.slice(start, 2_000).to_list())
            for start in range(0, len(values), 2_000)
        ]
        mismatches = sum(
            future.result() for future in as_completed(futures, timeout=3600)
        )
    except BaseException:
        builder.terminate_executor(executor)
        raise AssertionError("Full train official-key comparison failed") from None
    else:
        executor.shutdown(wait=True)
    if mismatches:
        pytest.fail("Official keys changed after stereo removal", pytrace=False)

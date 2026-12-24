"""Verify the evaluation foundation without exposing lock records.

Small fixtures exercise the public data and runtime APIs offline. Full train
checks run only with CASMI_EVAL_FULL_TEST=1 and reuse a completed local build.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "pipeline/2_build_eval/casmi_eval.py"
BENZOIC = "O=C(O)c1ccccc1"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ASPIRIN_ISOMER = "O=C(O)c1ccc(OC(C)=O)cc1"
PHENYLALANINE = "N[C@@H](Cc1ccccc1)C(=O)O"
ETHOXY = "CCOc1ccccc1"
GLUCOSE = "OCC1OC(O)C(O)C(O)C1O"
TEST_SCHEMA = {
    "molecule_id": pl.String,
    "spectrum_id": pl.String,
    "ms2_mzs": pl.List(pl.Float64),
    "ms2_normalized_intensities": pl.List(pl.Float64),
    "base_peak_intensity": pl.Float64,
    "adduct": pl.String,
    "ionization_mode": pl.String,
    "instrument_type": pl.String,
    "precursor_mz": pl.Float64,
    "collision_energy_orig": pl.String,
    "collision_energy_ev": pl.List(pl.Float64),
    "collision_energy_orig_units": pl.String,
}


@pytest.fixture(scope="module")
def ce() -> ModuleType:
    """Import the standalone module without executing its dependency bootstrap.

    The module keeps its file name and its folder goes on sys.path, so the spawned
    workers of a full build can import it again.
    """
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("casmi_eval", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def train_row(smiles: str, library: str, **overrides: object) -> dict:
    """Create one valid train record with realistic column names and types.

    Args:
        smiles: Ground-truth structure used only by the fixture.
        library: Source library for query and reference selection.
        overrides: Explicit changes to the default spectrum.

    Returns:
        A train record suitable for writing a miniature input Parquet.
    """
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    result = {
        "ingest_lib": library,
        "normalized_smiles": smiles,
        "inchikey": "WRONG-PROVIDED-KEY",
        "inchikey14": "WRONGPROVIDEDK",
        "molecular_formula": rdMolDescriptors.CalcMolFormula(mol),
        "ionization_mode": "positive",
        "instrument_type": "QTOF",
        "adduct": "[M+H]+",
        "adduct_orig": "[M+H]+",
        "precursor_mz": Descriptors.ExactMolWt(mol) + 1.007276,
        "precursor_error_ppm": 0.0,
        "ms2_mzs": [40.0, 60.0],
        "ms2_normalized_intensities": [1.0, 0.5],
        "num_peaks": 2,
        "base_peak_intensity": 2000.0,
        "collision_energy_ev": [20.0],
        "collision_energy_orig": "20",
        "collision_energy_orig_units": "eV",
    }
    return result | overrides


def key_rows(ce: ModuleType, smiles_values: list[str]) -> pl.DataFrame:
    """Compute independent descriptors for a small runtime key-map fixture."""
    rows = []
    for smiles in smiles_values:
        mol = Chem.MolFromSmiles(smiles)
        assert mol is not None
        rows.append(
            {
                "normalized_smiles": smiles,
                "key": ce.official_key(smiles),
                "ikey": Chem.MolToInchiKey(mol)[:14],
                "mass": Descriptors.ExactMolWt(mol),
                "formula": rdMolDescriptors.CalcMolFormula(mol),
                "np_score": 1.0,
                "scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
            }
        )
    return pl.DataFrame(rows).sort("normalized_smiles")


def runtime_tables(
    ce: ModuleType,
    smiles_values: list[str],
    *,
    subsets: list[str] | None = None,
    roles: list[str] | None = None,
) -> object:
    """Construct complete public Tables with controllable roles and visibility.

    Args:
        ce: Imported evaluation module.
        smiles_values: Distinct fixture structures in their intended order.
        subsets: Review or lock for each structure.
        roles: Eval, held_out, fit, or val for each structure.

    Returns:
        The module's immutable Tables instance.
    """
    subsets = subsets or ["review"] * len(smiles_values)
    roles = roles or ["eval"] * len(smiles_values)
    df_map = key_rows(ce, smiles_values)
    structure_rows, panel_rows, truth_rows, split_rows = [], [], [], []
    for index, (smiles, subset, role) in enumerate(zip(smiles_values, subsets, roles)):
        key = ce.official_key(smiles)
        descriptor = df_map.filter(pl.col("normalized_smiles") == smiles).row(
            0, named=True
        )
        structure_rows.append(
            {
                **{name: value for name, value in descriptor.items() if name != "ikey"},
                "smiles": smiles,
                "public_libs": 1,
                "public_refs": 2,
                "in_enveda180": False,
                "in_np250": role == "eval",
                "has_query_b": False,
                "has_query_ts": True,
                "nn_public": 0.2,
            }
        )
        split_rows.append({"key": key, "role": role})
        if role == "eval":
            panel_rows.append(
                {
                    "key": key,
                    "panel": "A",
                    "subset": subset,
                    "scaffold_in_fit": False,
                }
            )
            truth_rows.append(
                {
                    "molecule_id": f"fixture-{index}",
                    "panel": "A",
                    "subset": subset,
                    "key": key,
                    "smiles": smiles,
                    "mass": descriptor["mass"],
                    "formula": descriptor["formula"],
                }
            )
    df_structures = pl.DataFrame(structure_rows).drop("normalized_smiles").sort("key")
    return ce.Tables(
        key_map=df_map,
        structures=df_structures,
        panels=pl.DataFrame(panel_rows).sort("key"),
        splits=pl.DataFrame(split_rows).sort("key"),
        truth=pl.DataFrame(truth_rows).sort("molecule_id"),
        s1_refs=pl.DataFrame(schema={"key": pl.String, "row_idx": pl.UInt32}),
    )


def pseudo_test(
    ce: ModuleType, tables: object, *, shifts: dict[str, float] | None = None
) -> pl.DataFrame:
    """Create one anonymous query per truth molecule with optional mass errors."""
    shifts = shifts or {}
    rows = []
    for truth in tables.truth.iter_rows(named=True):
        original = train_row(truth["smiles"], "enveda-np-examples")
        rows.append(
            {
                **{column: original.get(column) for column in ce.TEST_COLUMNS},
                "molecule_id": truth["molecule_id"],
                "spectrum_id": f"s-{truth['molecule_id']}",
                "precursor_mz": original["precursor_mz"]
                + shifts.get(truth["smiles"], 0.0),
            }
        )
    return pl.DataFrame(rows, schema=TEST_SCHEMA)


@pytest.mark.parametrize(
    "smiles",
    [
        "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
        GLUCOSE,
    ],
)
def test_official_key_glucose(ce: ModuleType, smiles: str) -> None:
    """Match the competition's two glucose examples."""
    assert ce.official_key(smiles) == "WQZGKKKJIJFFOK"


def test_tautomer_keys_and_cache(ce: ModuleType) -> None:
    """Canonicalize tautomers and cache repeated official-key computations."""
    assert ce.official_key("O=C(CO)C(O)CO") == "UQPHVQVXLPRNCX"
    assert ce.official_key("O=CC(O)C(O)CO") == "UQPHVQVXLPRNCX"
    assert ce.official_key("not_a_smiles") is None
    assert hasattr(ce.official_key, "cache_info")
    expected = hashlib.sha256(b"casmi-eval-v1:T:example").hexdigest()
    assert ce.salted_hash("T", "example") == expected


def test_import_preserves_environment_logging_and_files(tmp_path: Path) -> None:
    """Import in a fresh process and reject application-level side effects."""
    code = "\n".join(
        [
            "import importlib.util, logging, os, pathlib, subprocess, sys",
            "sys.dont_write_bytecode = True",
            "import numpy, polars, pyarrow, rdkit",
            "from rdkit import Chem, RDConfig",
            "before_env = dict(os.environ)",
            "before_files = set(pathlib.Path.cwd().rglob('*'))",
            "before_handlers = list(logging.getLogger().handlers)",
            "def reject(*args, **kwargs):",
            "    raise AssertionError('Import attempted dependency installation')",
            "subprocess.check_call = reject",
            "name = 'eval_import_check'",
            "spec = importlib.util.spec_from_file_location(name, sys.argv[1])",
            "module = importlib.util.module_from_spec(spec)",
            "sys.modules[spec.name] = module",
            "spec.loader.exec_module(module)",
            "assert dict(os.environ) == before_env, 'Import changed environment'",
            "after_files = set(pathlib.Path.cwd().rglob('*'))",
            "assert after_files == before_files, 'Import wrote files'",
            "after_handlers = logging.getLogger().handlers",
            "assert after_handlers == before_handlers, 'Import configured logging'",
            "assert not module.LOGGER.handlers, 'Import attached a logger handler'",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "case",
    [
        "missing_id",
        "missing_smiles",
        "empty",
        "null_id",
        "null_smiles",
        "duplicate",
        "too_many",
        "empty_smiles",
        "extra_id",
        "missing_molecule",
    ],
)
def test_submission_rejection_rules(ce: ModuleType, case: str) -> None:
    """Reject every documented malformed submission shape or identifier set."""
    df_sub = pl.DataFrame({"molecule_id": ["one", "two"], "smiles": ["C", "CC"]})
    if case == "missing_id":
        df_sub = df_sub.drop("molecule_id")
    elif case == "missing_smiles":
        df_sub = df_sub.drop("smiles")
    elif case == "empty":
        df_sub = df_sub.head(0)
    elif case == "null_id":
        df_sub = df_sub.with_columns(pl.lit(None, dtype=pl.String).alias("molecule_id"))
    elif case == "null_smiles":
        df_sub = df_sub.with_columns(pl.lit(None, dtype=pl.String).alias("smiles"))
    elif case == "duplicate":
        df_sub = df_sub.with_columns(pl.lit("one").alias("molecule_id"))
    elif case == "too_many":
        df_sub = df_sub.with_columns(pl.lit(";".join(["C"] * 26)).alias("smiles"))
    elif case == "empty_smiles":
        df_sub = df_sub.with_columns(pl.lit("").alias("smiles"))
    elif case == "extra_id":
        df_sub = df_sub.with_columns(pl.lit("unrequested").alias("molecule_id"))
    else:
        df_sub = df_sub.head(1)
    with pytest.raises((ValueError, TypeError)):
        ce.validate_submission(df_sub, ["one", "two"])


def test_submission_scoring_uses_official_keys_and_consumes_invalid_slots(
    ce: ModuleType,
) -> None:
    """Preserve rank positions for invalid candidates and score absent truth as zero."""
    truth = pl.DataFrame(
        {
            "molecule_id": ["one", "two", "three"],
            "key": [ce.official_key(BENZOIC)] * 3,
        }
    )
    submissions = pl.DataFrame(
        {
            "molecule_id": ["one", "two", "three"],
            "smiles": [f"C;CC;{BENZOIC}", f"not_a_smiles;{BENZOIC}", "C;CC"],
        }
    )
    ce.validate_submission(submissions, ["one", "two", "three"])
    scored = ce.score_submission(submissions, truth).sort("molecule_id")
    ranks = dict(zip(scored["molecule_id"], scored["rank"]))
    rr = dict(zip(scored["molecule_id"], scored["rr"]))
    assert ranks == {"one": 3, "two": 2, "three": None}
    assert rr["one"] == pytest.approx(1 / 3)
    assert rr["two"] == pytest.approx(1 / 2)
    assert rr["three"] == 0.0


def test_make_test_like_limits_spectra_and_removes_unusable_peaks(
    ce: ModuleType,
) -> None:
    """Anonymize queries, cap spectra, and renormalize after removing high peaks."""
    key = ce.official_key(ASPIRIN)
    precursor = Descriptors.ExactMolWt(Chem.MolFromSmiles(ASPIRIN)) + 1.007276
    rows = [
        train_row(
            ASPIRIN,
            "public-lib",
            row_idx=index,
            key=key,
            ms2_mzs=[40.0, precursor + 2, precursor + 2.001],
            ms2_normalized_intensities=[0.5, 0.25, 1.0],
            base_peak_intensity=None,
        )
        for index in range(20)
    ]
    df_panel = pl.DataFrame(
        {
            "key": [key],
            "subset": ["review"],
            "smiles": [ASPIRIN],
            "mass": [precursor - 1.007276],
            "formula": ["C9H8O4"],
        }
    )
    df_rows = pl.DataFrame(rows).with_columns(
        pl.col("base_peak_intensity").cast(pl.Float64)
    )
    first, truth = ce.make_test_like(df_rows, "T", df_panel)
    second, truth_again = ce.make_test_like(df_rows.reverse(), "T", df_panel)
    assert first.columns == ce.TEST_COLUMNS
    assert first.schema == pl.Schema(TEST_SCHEMA)
    assert first.height == 16
    assert first.equals(second) and truth.equals(truth_again)
    assert first["molecule_id"].n_unique() == 1
    assert first["spectrum_id"].n_unique() == 16
    assert first["spectrum_id"].is_sorted()
    for mzs, intensities, mz in first.select(
        "ms2_mzs", "ms2_normalized_intensities", "precursor_mz"
    ).iter_rows():
        assert len(mzs) == len(intensities) == 2
        assert max(mzs) <= mz + 2
        assert max(intensities) == 1.0
    assert "ingest_lib" not in first.columns
    assert first["base_peak_intensity"].null_count() == first.height


def test_candidate_mask_handles_all_ikey_variants_and_external_sources(
    ce: ModuleType,
) -> None:
    """Hide train-only variants of an eval key while retaining external rows."""
    tables = runtime_tables(ce, ["O=C(CO)C(O)CO", BENZOIC])
    mapping = key_rows(ce, ["O=C(CO)C(O)CO", "O=CC(O)C(O)CO", BENZOIC])
    tables = ce.Tables(
        key_map=mapping,
        structures=tables.structures,
        panels=tables.panels,
        splits=tables.splits,
        truth=tables.truth,
        s1_refs=tables.s1_refs,
    )
    # The two tautomers share an official key but have different DB identity keys.
    first = mapping.filter(pl.col("normalized_smiles") == "O=C(CO)C(O)CO")[
        "ikey"
    ].item()
    second = mapping.filter(pl.col("normalized_smiles") == "O=CC(O)C(O)CO")[
        "ikey"
    ].item()
    assert first != second
    df_window = pl.DataFrame(
        {
            "ikey": [first, first, second, second, "outside", "outside"],
            "sources": [1, 9, 1, 8, 1, 8],
            "row_marker": list(range(6)),
        }
    )
    result = ce.mask_candidates(df_window, "S2", tables)
    assert result["row_marker"].to_list() == [1, 3, 4, 5]
    assert ce.mask_candidates(df_window, "S1", tables).equals(df_window)
    assert ce.mask_candidates(df_window, "submit", tables).equals(df_window)
    with pytest.raises(ValueError):
        ce.mask_candidates(df_window, "G", tables)


def test_reference_and_training_masks_follow_roles(
    ce: ModuleType, tmp_path: Path
) -> None:
    """Exclude eval and held-out references and retain only declared S1 truth rows."""
    values = [BENZOIC, ASPIRIN, PHENYLALANINE, ETHOXY]
    tables = runtime_tables(ce, values, roles=["eval", "held_out", "fit", "val"])
    rows = [
        train_row(BENZOIC, "enveda-np-examples"),
        train_row(BENZOIC, "public-one"),
        train_row(BENZOIC, "public-two"),
        train_row(ASPIRIN, "public-one"),
        train_row(PHENYLALANINE, "public-one"),
        train_row(ETHOXY, "public-one"),
    ]
    path = tmp_path / "train.parquet"
    pl.DataFrame(rows).write_parquet(path)
    tables = ce.Tables(
        key_map=tables.key_map,
        structures=tables.structures,
        panels=tables.panels,
        splits=tables.splits,
        truth=tables.truth,
        s1_refs=pl.DataFrame({"key": [ce.official_key(BENZOIC)], "row_idx": [1]}),
    )
    s1 = ce.reference_rows(path, "S1", tables).collect()
    s2 = ce.reference_rows(path, "S2", tables).collect()
    g = ce.reference_rows(path, "G", tables).collect()
    assert s1.filter(pl.col("ingest_lib") == "enveda-np-examples").height == 0
    assert s1.filter(pl.col("key") == ce.official_key(BENZOIC))[
        "row_idx"
    ].to_list() == [1]
    assert s2.filter(pl.col("key") == ce.official_key(BENZOIC)).height == 0
    assert (
        g.filter(
            pl.col("key").is_in([ce.official_key(BENZOIC), ce.official_key(ASPIRIN)])
        ).height
        == 0
    )
    assert ce.reference_rows(path, "submit", tables).collect().height == len(rows)
    assert ce.training_keys(tables).to_list() == [ce.official_key(PHENYLALANINE)]
    assert ce.training_keys(tables, "val").to_list() == [ce.official_key(ETHOXY)]
    with pytest.raises(ValueError):
        ce.training_keys(tables, "eval")


def write_runtime_db(ce: ModuleType, db_dir: Path, smiles_values: list[str]) -> None:
    """Store real fixture descriptors as external DB rows in the required schema."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    rows_by_bin: dict[int, list[dict]] = {}
    for smiles in smiles_values:
        mol = Chem.MolFromSmiles(smiles)
        assert mol is not None
        mass = Descriptors.ExactMolWt(mol)
        row = {
            "bin": int(mass // 5 * 5),
            "source": 3,
            "source_bit": 8,
            "ikey": Chem.MolToInchiKey(mol)[:14],
            "smiles": smiles,
            "mass": mass,
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "charge": Chem.GetFormalCharge(mol),
            "np": 1.0,
            "morgan_on_bits": list(generator.GetFingerprint(mol).GetOnBits()),
            "pubchem_cid": None,
            "lsid": None,
            "lpmid": None,
            "lpatent": None,
            "np_member": 0,
            "lotus_refs": None,
        }
        rows_by_bin.setdefault(row["bin"], []).append(row)
    directory = db_dir / "structures"
    directory.mkdir(parents=True)
    for mass_bin, rows in rows_by_bin.items():
        frame = pl.from_arrow(pa.Table.from_pylist(rows, schema=ce.PART_SCHEMA))
        assert isinstance(frame, pl.DataFrame)
        frame.with_columns(
            pl.lit(8, dtype=pl.UInt8).alias("sources"),
            pl.col("pubchem_cid").cast(pl.UInt32),
        ).select(ce.OUTPUT_COLUMNS).write_parquet(
            directory / f"mass_{mass_bin:04d}.parquet"
        )


def test_evaluate_loss_decomposition_and_generation_nulls(
    ce: ModuleType, tmp_path: Path
) -> None:
    """Distinguish formula, isomer, missing-DB, mass-window, and top-25 losses."""
    values = [BENZOIC, ASPIRIN, PHENYLALANINE, ETHOXY, GLUCOSE]
    tables = runtime_tables(ce, values)
    df_test = pseudo_test(ce, tables, shifts={ETHOXY: 0.5})
    df_test.write_parquet(tmp_path / "test_like_A.parquet")
    db_dir = tmp_path / "db"
    write_runtime_db(ce, db_dir, [BENZOIC, ASPIRIN, ETHOXY, GLUCOSE])
    predictions = [BENZOIC, f"C;{ASPIRIN_ISOMER};{ASPIRIN}", "C", "C", "C"]

    def predict(df_queries: pl.DataFrame, condition: str) -> pl.DataFrame:
        """Return fixed predictions while checking the production-style call shape."""
        assert df_queries.columns == ce.TEST_COLUMNS
        assert condition == "S2"
        return pl.DataFrame(
            {
                "molecule_id": [f"fixture-{index}" for index in range(5)],
                "smiles": predictions,
            }
        )

    records, submissions = ce.evaluate(
        predict,
        [("S2", "A")],
        tmp_path,
        tables,
        run_id="fixture-run",
        track="db",
        db_dir=db_dir,
    )
    assert records.height == submissions.height == 5
    losses = ["loss_absent", "loss_window", "loss_top25", "loss_formula", "loss_isomer"]
    assert (
        records.select(
            (pl.sum_horizontal(losses) - (1 - pl.col("rr"))).abs().max()
        ).item()
        < 1e-9
    )
    indexed = {row["key"]: row for row in records.iter_rows(named=True)}
    correct = indexed[ce.official_key(BENZOIC)]
    assert correct["rank"] == 1 and correct["rr"] == 1.0
    ranked = indexed[ce.official_key(ASPIRIN)]
    assert ranked["rank"] == 3 and ranked["formula_rank"] == 2
    assert ranked["loss_formula"] == pytest.approx(0.5)
    assert ranked["loss_isomer"] == pytest.approx(1 / 2 - 1 / 3)
    assert indexed[ce.official_key(PHENYLALANINE)]["loss_absent"] == 1
    assert indexed[ce.official_key(ETHOXY)]["loss_window"] == 1
    assert indexed[ce.official_key(GLUCOSE)]["loss_top25"] == 1
    generation, _ = ce.evaluate(
        predict,
        [("S2", "A")],
        tmp_path,
        tables,
        run_id="fixture-gen",
        track="gen",
    )
    assert all(
        generation[name].null_count() == 5
        for name in ["in_db", "in_window", "n_candidates", "n_same_formula"]
    )
    assert generation.filter(pl.col("rank").is_null())["loss_top25"].to_list() == [
        1.0,
        1.0,
        1.0,
    ]


def test_database_details_masks_before_deduplicating_ikey(
    ce: ModuleType, tmp_path: Path
) -> None:
    """Retain an external row when a nearer train-only variant has the same ikey."""
    tables = runtime_tables(ce, [BENZOIC])
    db_dir = tmp_path / "db"
    write_runtime_db(ce, db_dir, [BENZOIC])
    path = next((db_dir / "structures").glob("*.parquet"))
    external = pl.read_parquet(path)
    train_only = external.with_columns(pl.lit(1, dtype=pl.UInt8).alias("sources"))
    # Artificial masses isolate mask ordering from chemical mass differences.
    external = external.with_columns((pl.col("mass") + 0.0002).alias("mass"))
    pl.concat([train_only, external]).write_parquet(path)
    mass = tables.key_map["mass"].item()
    details = ce._runtime_database_details(
        db_dir, "S2", tables, ce.official_key(BENZOIC), "C7H6O2", mass, None
    )
    assert details["in_db"] is True
    assert details["in_window"] is True
    assert details["n_candidates"] == 1
    assert details["n_same_formula"] == 1


def test_write_outputs_keeps_lock_out_of_report_and_logs(
    ce: ModuleType, tmp_path: Path
) -> None:
    """Persist lock records separately and expose only review molecules in reports."""
    tables = runtime_tables(ce, [BENZOIC, ASPIRIN], subsets=["review", "lock"])
    pseudo_test(ce, tables).write_parquet(tmp_path / "test_like_A.parquet")
    tables.truth.write_parquet(tmp_path / "truth.parquet")

    def predict(df_queries: pl.DataFrame, condition: str) -> pl.DataFrame:
        """Return perfect fixture predictions for both visibility subsets."""
        return tables.truth.select("molecule_id", "smiles")

    records, submissions = ce.evaluate(
        predict,
        [("S1", "A"), ("S2", "A")],
        tmp_path,
        tables,
        run_id="visibility",
        track="gen",
    )
    output_dir = tmp_path / "output/predictions"
    capture = io.StringIO()
    handler = logging.StreamHandler(capture)
    ce.LOGGER.addHandler(handler)
    previous_level = ce.LOGGER.level
    ce.LOGGER.setLevel(logging.INFO)
    try:
        ce.write_outputs(
            records, submissions, tmp_path, output_dir, run_id="visibility"
        )
    finally:
        ce.LOGGER.removeHandler(handler)
        ce.LOGGER.setLevel(previous_level)
    report = json.loads((output_dir / "report_visibility.json").read_text())
    assert report["subset"] == "review"
    assert len(report["molecules"]) == 1
    if any(
        row["metric_key"] != ce.official_key(BENZOIC) for row in report["molecules"]
    ):
        pytest.fail("Report contains a non-review molecule", pytrace=False)
    assert report["molecules"][0]["regimes"]["A"]["rank"] == 1
    assert report["molecules"][0]["regimes"]["B"]["rank"] == 1
    df_review = pl.read_parquet(output_dir / "records_review_visibility.parquet")
    assert df_review["subset"].unique().to_list() == ["review"]
    lock_count = pq.ParquetFile(
        output_dir / "records_lock_visibility.parquet"
    ).metadata.num_rows
    assert lock_count == 2
    log_text = capture.getvalue().lower()
    if "lock" in log_text or ce.official_key(ASPIRIN).lower() in log_text:
        pytest.fail(
            "Logging exposed information outside review aggregates", pytrace=False
        )
    assert "review" in log_text
    assert not list(output_dir.glob("*submission*"))


def test_compare_runs_returns_only_paired_aggregates(ce: ModuleType) -> None:
    """Compute paired bootstrap intervals and reject unmatched molecule sets."""
    base = pl.DataFrame(
        {
            "condition": ["S2"] * 4,
            "panel": ["A"] * 4,
            "subset": ["review", "review", "lock", "lock"],
            "key": ["fixture-one", "fixture-two", "fixture-three", "fixture-four"],
            "rr": [0.0, 0.25, 0.0, 0.25],
        }
    )
    new = base.with_columns((pl.col("rr") + 0.5).alias("rr"))
    result = ce.compare_runs(base, new)
    assert result.columns == [
        "condition",
        "panel",
        "subset",
        "n",
        "diff",
        "low",
        "high",
    ]
    assert result.height == 2
    assert result["n"].to_list() == [2, 2]
    assert np.allclose(result["diff"].to_numpy(), 0.5)
    assert bool(
        result.select(((pl.col("low") <= 0.5) & (pl.col("high") >= 0.5)).all()).item()
    )
    with pytest.raises(ValueError):
        ce.compare_runs(base, new.head(3))


@pytest.fixture
def small_train(tmp_path: Path) -> Path:
    """Write small source and spectral edge cases for end-to-end construction."""
    rows = [
        train_row(BENZOIC, "enveda-np-examples"),
        train_row(ASPIRIN, "enveda-np-examples"),
        train_row(BENZOIC, "public-one"),
        train_row(ASPIRIN, "public-one"),
        train_row(PHENYLALANINE, "enveda-180"),
        train_row(PHENYLALANINE, "public-two"),
        train_row(GLUCOSE, "public-three"),
        train_row(ETHOXY, "public-four", instrument_type="Orbitrap"),
    ]
    path = tmp_path / "train.parquet"
    pl.DataFrame(rows).write_parquet(path)
    return path


def test_small_build_is_deterministic_and_preserves_splits(
    ce: ModuleType, tmp_path: Path, small_train: Path
) -> None:
    """Build all tables twice and verify stable panel memberships and roles."""
    loaded = []
    for index in range(2):
        directory = tmp_path / f"eval-{index}"
        ce.main(
            ce.Config(
                train_path=small_train,
                out_dir=directory,
                n_workers=1,
                check_expected=False,
            )
        )

        manifest = json.loads((directory / "manifest.json").read_text())
        assert manifest["status"] == "complete"
        assert (
            manifest["script_sha256"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
        )
        assert (directory / "casmi_eval.py").read_bytes() == SCRIPT.read_bytes()
        tables = ce.load_tables(directory)
        assert tables.key_map.height == 5
        assert tables.structures.height == 5
        assert tables.key_map["key"].null_count() == 0
        assert "WRONGPROVIDEDK" not in tables.key_map["key"].to_list()
        for panel in ["A", "B", "T", "S"]:
            test = ce.load_test_like(directory, panel)
            assert test.columns == ce.TEST_COLUMNS
            assert test.schema == pl.Schema(TEST_SCHEMA)
        loaded.append(tables)
    assert (
        hashlib.sha256((tmp_path / "eval-0/panels.parquet").read_bytes()).digest()
        == hashlib.sha256((tmp_path / "eval-1/panels.parquet").read_bytes()).digest()
    )
    assert loaded[0].panels.equals(loaded[1].panels)
    assert loaded[0].splits.equals(loaded[1].splits)
    assert loaded[0].splits["key"].n_unique() == loaded[0].structures.height
    with pytest.raises((ValueError, FileExistsError)):
        ce.main(
            ce.Config(
                train_path=small_train,
                out_dir=tmp_path / "eval-0",
                n_workers=1,
                check_expected=False,
            )
        )


def test_mark_rows_applies_each_query_quality_rule(
    ce: ModuleType, tmp_path: Path
) -> None:
    """Apply B and public-query quality checks without adding a public BP cutoff."""
    rows = [
        train_row(PHENYLALANINE, "enveda-180"),
        train_row(PHENYLALANINE, "enveda-180", adduct="[M+2H]2+"),
        train_row(PHENYLALANINE, "enveda-180", base_peak_intensity=999.0),
        train_row(PHENYLALANINE, "enveda-180", precursor_error_ppm=None),
        train_row(PHENYLALANINE, "enveda-180", precursor_error_ppm=10.1),
        train_row(PHENYLALANINE, "enveda-180", ms2_mzs=[2000.0]),
        train_row(PHENYLALANINE, "enveda-np-examples", base_peak_intensity=1.0),
        train_row(PHENYLALANINE, "public-one", base_peak_intensity=None),
        train_row(PHENYLALANINE, "public-one", instrument_type="Orbitrap"),
        train_row(PHENYLALANINE, "public-one", instrument_type="ESI-TOF"),
    ]
    path = tmp_path / "marked_train.parquet"
    pl.DataFrame(rows).write_parquet(path)
    df_map = ce.build_key_map(
        path,
        ce.Config(
            train_path=path,
            out_dir=tmp_path / "unused",
            n_workers=1,
            check_expected=False,
        ),
    )
    marked = ce.mark_rows(path, df_map).sort("row_idx")
    assert marked["query_b"].to_list() == [
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    assert marked["query_a"].to_list() == [False] * 6 + [True] + [False] * 3
    assert marked["query_ts"].to_list() == [False] * 7 + [True, False, True]


@pytest.mark.parametrize(
    ("rank", "formula_rank", "in_db", "in_window", "use_db"),
    [
        (1, 1, True, True, True),
        (3, 1, True, True, True),
        (3, 2, True, True, True),
        (2, None, True, True, True),
        (None, None, False, False, True),
        (None, None, True, False, True),
        (None, None, True, True, True),
        (None, None, None, None, False),
    ],
)
def test_every_loss_branch_sums_to_one_minus_rr(
    ce: ModuleType,
    rank: int | None,
    formula_rank: int | None,
    in_db: bool | None,
    in_window: bool | None,
    use_db: bool,
) -> None:
    """Conserve reciprocal-rank loss, including charge-related formula mismatch."""
    result = ce._runtime_loss_components(rank, formula_rank, in_db, in_window, use_db)
    rr = 1 / rank if rank is not None else 0.0
    assert sum(result.values()) == pytest.approx(1 - rr, abs=1e-9)
    assert all(value >= 0 for value in result.values())


@pytest.fixture(scope="module")
def full_eval(ce: ModuleType) -> tuple[Path, object, dict]:
    """Reuse one complete full build and expose only aggregate assertions.

    Args:
        ce: Imported standalone evaluation module.

    Returns:
        The completed build directory, loaded tables, and its manifest.
    """
    train_path = ROOT / "data/train.parquet"
    if os.environ.get("CASMI_EVAL_FULL_TEST") != "1" or not train_path.exists():
        pytest.skip("Full train verification is opt-in and requires local train data")
    directory = ROOT / "data/work/eval_v1_local_check"
    manifest_path = directory / "manifest.json"
    expected_hash = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    if not manifest_path.exists():
        if directory.exists() and any(directory.iterdir()):
            pytest.fail(
                "Full build directory is incomplete; use a fresh build", pytrace=False
            )
        ce.main(
            ce.Config(train_path=train_path, out_dir=directory, check_expected=True)
        )
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("status") != "complete"
        or manifest.get("script_sha256") != expected_hash
        or manifest.get("input", {}).get("sha256") != ce.sha256_file(train_path)
    ):
        pytest.fail(
            "A complete full build from the current script and train is required",
            pytrace=False,
        )
    return directory, ce.load_tables(directory), manifest


def test_full_train_aggregate_counts_and_baselines(
    ce: ModuleType, full_eval: tuple[Path, object, dict]
) -> None:
    """Match every documented full-data aggregate without printing lock identities."""
    directory, tables, manifest = full_eval
    assert tables.key_map.height == 277_566
    assert tables.structures.height == 274_195
    assert tables.key_map["key"].null_count() == 0
    structures = tables.structures
    assert structures.filter(pl.col("public_libs") > 0).height == 93_543
    assert structures.filter(pl.col("np_score") > 0).height == 40_990
    assert (
        structures.filter((pl.col("public_libs") > 0) & (pl.col("np_score") > 0)).height
        == 39_090
    )
    assert tables.panels["key"].n_unique() == 5_125
    panel_sizes = {"A": 250, "B": 1875, "T": 2000, "S": 1000}
    review_sizes = {"A": 125, "B": 400, "T": 400, "S": 200}
    query_sizes = {"A": 1183, "B": 8318, "T": 7079, "S": 6390}
    for panel, size in panel_sizes.items():
        panel_rows = tables.panels.filter(pl.col("panel") == panel)
        assert panel_rows.height == size
        assert (
            panel_rows.filter(pl.col("subset") == "review").height
            == review_sizes[panel]
        )
        assert (
            panel_rows.filter(pl.col("subset") == "lock").height
            == size - review_sizes[panel]
        )
        queries = ce.load_test_like(directory, panel)
        assert queries.height == query_sizes[panel]
        assert queries.schema == pl.Schema(TEST_SCHEMA)
        assert queries.group_by("molecule_id").len()["len"].max() <= 16
        assert queries["molecule_id"].n_unique() == size
        max_intensities = queries["ms2_normalized_intensities"].list.max()
        assert int((max_intensities != 1.0).sum()) == 0
        assert (
            queries.select(
                (pl.col("ms2_mzs").list.max() > pl.col("precursor_mz") + 2).sum()
            ).item()
            == 0
        )
    for role, count in {
        "fit": 265866,
        "val": 2686,
        "held_out": 518,
        "eval": 5125,
    }.items():
        assert tables.splits.filter(pl.col("role") == role).height == count
    assert tables.s1_refs.height == 3433
    assert tables.s1_refs["key"].n_unique() == 250
    assert tables.s1_refs.group_by("key").len()["len"].min() >= 1
    diagnostics = manifest["diagnostics"]
    expected_diagnostics = {
        "T_candidates": 11314,
        "T_dissimilar": 3844,
        "S_candidates": 7797,
        "S_candidate_scaffolds": 4362,
        "S_selected_scaffolds": 574,
    }
    for name, count in expected_diagnostics.items():
        assert diagnostics[name] == count
    assert diagnostics["renormalized_rows"] == {"A": 0, "B": 0, "T": 420, "S": 210}
    assert diagnostics["cpu_rank_reproducible"] is True
    expected_checks = {
        "mass_A": 0.3977,
        "mass_B": 0.1182,
        "mass_T": 0.4714,
        "mass_S": 0.5132,
        "reference_A_submit": 0.9390,
        "reference_A_S1": 0.7008,
    }
    for name, expected in expected_checks.items():
        assert manifest["checks"][name] == pytest.approx(expected, abs=0.001)


def test_full_train_s2_removes_every_truth_variant_from_train_only_db(
    ce: ModuleType, full_eval: tuple[Path, object, dict]
) -> None:
    """Verify all A/B/T truth identities vanish from the reduced train-only DB."""
    _, tables, _ = full_eval
    # This identity projection uses the same (ikey, formula) reduction as build_db;
    # fingerprints and popularity columns cannot affect the masking result.
    train_only = (
        tables.key_map.sort("normalized_smiles")
        .unique(["ikey", "formula"], keep="first", maintain_order=True)
        .select("ikey", "formula", "mass")
        .with_columns(pl.lit(1, dtype=pl.UInt8).alias("sources"))
    )
    masked = ce.mask_candidates(train_only, "S2", tables)
    truth_keys = tables.panels.filter(pl.col("panel").is_in(["A", "B", "T"])).select(
        "key"
    )
    surviving_truths = (
        masked.join(tables.key_map.select("ikey", "key").unique(), on="ikey")
        .join(truth_keys, on="key", how="semi")
        .height
    )
    if surviving_truths:
        pytest.fail(
            "S2 retained at least one train-only evaluation truth identity",
            pytrace=False,
        )

"""Verify the DB v2 input builder on small fake copies of the official files.

The fake PubChem, COCONUT, LOTUS, NPAtlas and train files follow the real column
layouts checked on 2026-12-07. The last test feeds the built inputs to build_db.py
(Map, then Reduce) with the single PubChem tier of DB v2.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import pytest
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
PHE_DL = "C1=CC=C(C=C1)CC(C(=O)O)N"
PHE_L = "C1=CC=C(C=C1)C[C@@H](C(=O)O)N"
PHE_D = "C1=CC=C(C=C1)C[C@H](C(=O)O)N"
TYR_L = "C1=CC(=CC=C1C[C@@H](C(=O)O)N)O"
TYR_D = "C1=CC(=CC=C1C[C@H](C(=O)O)N)O"
NITRO = "C1=CC(=CC=C1C(=O)O)[N+](=O)[O-]"
DECANOIC = "CCCCCCCCCC(=O)O"
CHLORO = "ClC1=CC=C(C=C1)C(=O)O"
TRIDECANOIC = "CCCCCCCCCCCCC(=O)O"
TRAIN_PHE = "N[C@@H](Cc1ccccc1)C(=O)O"
TRAIN_DICHLORO = "O=C(O)c1ccc(Cl)cc1Cl"
COCONUT_TYR = "N[C@@H](Cc1ccc(O)cc1)C(=O)O"
PALMITIC = "CCCCCCCCCCCCCCCC(=O)O"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
NPATLAS_NITRO = "O=C(O)c1ccc([N+](=O)[O-])cc1"

# CID, SMILES, formula, monoisotopic mass, whether CID-InChI-Key lists it.
COMPOUNDS = [
    (2, "CC(=O)OC(CC(=O)O)C[N+](C)(C)C", "C9H18NO4+", 204.12358306, True),
    (994, PHE_DL, "C9H11NO2", 165.07897859, True),
    (6057, TYR_L, "C9H11NO3", 181.07389321, True),
    (6108, NITRO, "C7H5NO4", 167.02185764, True),
    (6140, PHE_L, "C9H11NO2", 165.07897859, True),
    (24813, "O=P(Cl)(Cl)Cl", "Cl3OP", 151.87523, True),
    (71098, TYR_D, "C9H11NO3", 181.07389321, True),
    (71567, PHE_D, "C9H11NO2", 165.07897859, True),
    (90001, "C1=CC=C(C=C1)CC(C(=O)[O-])N.[Na+]", "C9H10NNaO2", 187.0609, False),
    (90002, "C1=CC=C(C=C1)CC(C(=O)O)N.Cl", "C9H12ClNO2", 201.0557, False),
    (90003, "C[Si](C)(C)OC1=CC=C(C=C1)C(=O)O", "C10H14O3Si", 210.0712, False),
    (90004, "[13CH3]OC1=CC=C(C=C1)C(=O)O", "C8H8O3", 153.0507, False),
    (90005, DECANOIC, "C10H20O2", 150.0, True),
    (90006, "CCCCCCCCCCC(=O)O", "C11H22O2", 149.9999, False),
    (90007, "CCCCCCCCCCCC(=O)O", "C12H24O2", 1250.0, False),
    (90008, TRIDECANOIC, "C13H26O2", 1249.99, False),
    (90009, CHLORO, "C7H5ClO2", 155.9978, False),
]
EXCLUDED = {2, 24813, 90001, 90002, 90003, 90004, 90006, 90007}
# Out of order, with one pair repeated far apart and one repeated with a new type.
SID_ROWS = [
    (994, 11, 1),
    (994, 12, 1),
    (6140, 21, 1),
    (6140, 22, 1),
    (6140, 22, 2),
    (6057, 41, 1),
    (6057, 42, 1),
    (6140, 23, 1),
    (6140, 24, 1),
    (6140, 25, 1),
    (6140, 26, 1),
    (6140, 27, 1),
    (71567, 31, 1),
    (71567, 32, 1),
    (71567, 33, 1),
    (6140, 21, 1),
    (71098, 51, 1),
    (71098, 52, 1),
    (6108, 61, 1),
    (2, 1, 1),
]
PMID_ROWS = [
    (6140, 100, 1),
    (994, 100, 1),
    (6140, 101, 1),
    (6057, 200, 1),
    (6140, 100, 2),
]
PATENT_ROWS = [
    (6140, "US-1-A"),
    (6140, "US-2-A"),
    (994, "EP-1-A1"),
    (6140, "US-3-B2"),
    (6140, "US-1-A"),
]


def first_block(smiles: str) -> str:
    """Return the RDKit InChIKey first block of a SMILES."""
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]


def flat(smiles: str) -> str:
    """Return the RDKit SMILES without stereochemistry."""
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False)


def import_script(name: str, path: Path) -> ModuleType:
    """Import a script by path under a test-only module name."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def inputs_module() -> ModuleType:
    """Import build_inputs.py."""
    return import_script(
        "build_inputs_test_module", ROOT / "pipeline/1_build_db/build_inputs.py"
    )


@pytest.fixture(scope="module")
def builder() -> ModuleType:
    """Import build_db.py without its executable dependency bootstrap."""
    module = import_script(
        "build_db_v2_inputs_test_module", ROOT / "pipeline/1_build_db/build_db.py"
    )
    module.init_worker()
    return module


def write_gzip_tsv(path: Path, rows: list[tuple]) -> None:
    """Write rows as a headerless gzip TSV, like the PubChem Extras files."""
    with gzip.open(path, "wt") as handle:
        for row in rows:
            handle.write("\t".join(str(value) for value in row) + "\n")


def write_sources(root: Path) -> dict[str, Path]:
    """Write fake official files and return the build_inputs Config paths."""
    pubchem = root / "pubchem"
    for directory in ("pubchem", "coconut", "lotus", "npatlas", "competition"):
        (root / directory).mkdir(parents=True)
    write_gzip_tsv(pubchem / "CID-SMILES.gz", [row[:2] for row in COMPOUNDS])
    key_rows = []
    for cid, smiles, *_, listed in COMPOUNDS:
        if listed:
            molecule = Chem.MolFromSmiles(smiles)
            key_rows.append(
                (cid, Chem.MolToInchi(molecule), Chem.MolToInchiKey(molecule))
            )
    write_gzip_tsv(pubchem / "CID-InChI-Key.gz", key_rows)
    write_gzip_tsv(
        pubchem / "CID-Mass.gz",
        [(cid, formula, mono, mono) for cid, _, formula, mono, _ in COMPOUNDS],
    )
    write_gzip_tsv(pubchem / "CID-SID.gz", SID_ROWS)
    write_gzip_tsv(pubchem / "CID-PMID.gz", PMID_ROWS)
    write_gzip_tsv(pubchem / "CID-Patent.gz", PATENT_ROWS)
    coconut_zip = root / "coconut/coconut_csv_lite-11-2026.zip"
    df_coconut = pl.DataFrame(
        {
            "identifier": ["CNP1", "CNP2", "CNP3", "CNP4"],
            "canonical_smiles": [TRAIN_PHE, COCONUT_TYR, PALMITIC, COCONUT_TYR],
            "standard_inchi": [None, None, None, None],
            "standard_inchi_key": [
                Chem.MolToInchiKey(Chem.MolFromSmiles(TRAIN_PHE)),
                Chem.MolToInchiKey(Chem.MolFromSmiles(COCONUT_TYR)),
                None,
                Chem.MolToInchiKey(Chem.MolFromSmiles(COCONUT_TYR)),
            ],
            "name": ["phe", "tyr", "palmitic", "tyr again"],
        },
        schema_overrides={"standard_inchi": pl.String},
    )
    with zipfile.ZipFile(coconut_zip, "w") as archive:
        archive.writestr("coconut_csv_lite-11-2026.csv", df_coconut.write_csv())
    tyr_l = Chem.MolToInchiKey(Chem.MolFromSmiles(TYR_L))
    tyr_d = Chem.MolToInchiKey(Chem.MolFromSmiles(TYR_D))
    nitro = Chem.MolToInchiKey(Chem.MolFromSmiles(NITRO))
    decanoic = Chem.MolToInchiKey(Chem.MolFromSmiles(DECANOIC))
    tyr_flat = "NC(Cc1ccc(O)cc1)C(=O)O"
    df_lotus = pl.DataFrame(
        {
            "structure_wikidata": ["Q1", "Q1", "Q1", "Q1", "Q2", "Q3", "Q4", "Q5"],
            "structure_inchikey": [
                tyr_l,
                tyr_l,
                tyr_l,
                tyr_l,
                tyr_d,
                nitro,
                "SHORT",
                decanoic,
            ],
            "structure_smiles_2D": [tyr_flat] * 5 + [None, "C", None],
            "reference_doi": [
                "10.1/a",
                "10.1/a",
                "10.1/b",
                None,
                "10.1/c",
                "10.1/d",
                "10.1/e",
                "10.1/g",
            ],
            "organism_name": ["A", "B", "C", "D", "E", "F", "G", "H"],
        }
    )
    with gzip.open(root / "lotus/260413_frozen_metadata.csv.gz", "wt") as handle:
        handle.write(df_lotus.write_csv())
    npatlas_rows = [
        (
            "npaid",
            "compound_id",
            "compound_name",
            "compound_inchikey",
            "compound_smiles",
        ),
        ("NPA1", "1", '4-nitro "benzoic" acid', nitro, NPATLAS_NITRO),
        ("NPA2", "2", "caffeine", first_block(CAFFEINE) + "-UHFFFAOYSA-N", CAFFEINE),
    ]
    (root / "npatlas/NPAtlas_download.tsv").write_text(
        "".join("\t".join(row) + "\n" for row in npatlas_rows)
    )
    pl.DataFrame(
        {"normalized_smiles": [TRAIN_PHE, TRAIN_PHE, TRAIN_DICHLORO]}
    ).write_parquet(root / "competition/train.parquet")
    mass = 165.07897859
    pl.DataFrame(
        {
            "molecule_id": ["fixture-one"],
            "precursor_mz": [mass + 1.007276],
            "adduct": ["[M+H]+"],
        }
    ).write_parquet(root / "competition/test.parquet")
    return {
        "pubchem_dir": pubchem,
        "coconut_zip": coconut_zip,
        "lotus_csv": root / "lotus/260413_frozen_metadata.csv.gz",
        "npatlas_tsv": root / "npatlas/NPAtlas_download.tsv",
        "train_parquet": root / "competition/train.parquet",
    }


def run_build(module: ModuleType, root: Path, sources: dict, name: str) -> Path:
    """Run build_inputs.main into ``root/name`` and return the output directory."""
    output_dir = root / name
    config = module.Config(
        **sources,
        work_dir=root / "work",
        output_dir=output_dir,
        mass_buckets=3,
        n_workers=1,
    )
    module.main(config)
    return output_dir


@pytest.fixture(scope="module")
def built(
    inputs_module: ModuleType, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, dict, Path]:
    """Build the inputs once from the fake sources."""
    root = tmp_path_factory.mktemp("build_inputs")
    sources = write_sources(root)
    output_dir = run_build(inputs_module, root, sources, "inputs")
    manifest = json.loads((output_dir / "build_inputs_manifest.json").read_text())
    return output_dir, manifest, root


def load_tier(output_dir: Path) -> dict[str, np.ndarray]:
    """Load every tier array."""
    names = ("mass", "off", "smiles", "ik14", "cid", "lsid", "lpmid", "lpatent")
    return {
        name: np.load(output_dir / f"pc_{name}.npy", allow_pickle=False)
        for name in (*names, "np", "lotus_refs")
    }


def test_strip_stereo_follows_the_v1_rule(inputs_module: ModuleType) -> None:
    """Remove stereo marks, then the brackets of plain atoms, and nothing else."""
    df = pl.DataFrame(
        {
            "smiles": [
                PHE_L,
                "C/C=C\\C",
                "C[C@]1(O)CCCC1",
                "C[S@@](=O)c1ccccc1",
                "[NH3+]CC(=O)[O-]",
                "c1cc[nH]c1",
                "[Cl]C",
                "[CH2]C",
            ]
        }
    )
    stripped = df.select(inputs_module.strip_stereo(pl.col("smiles")))["smiles"]
    assert stripped.to_list() == [
        PHE_DL,
        "CC=CC",
        "CC1(O)CCCC1",
        "CS(=O)c1ccccc1",
        "[NH3+]CC(=O)[O-]",
        "c1cc[nH]c1",
        "ClC",
        "CC",
    ]


def test_fixed14_respects_sliced_arrays(inputs_module: ModuleType) -> None:
    """Read the right bytes when the Arrow array starts at an offset."""
    keys = pl.Series(["A" * 14, "B" * 14, "C" * 14]).slice(1, 2)
    assert inputs_module.fixed14(keys).tolist() == [b"B" * 14, b"C" * 14]
    with pytest.raises(ValueError, match="14 bytes"):
        inputs_module.fixed14(pl.Series(["SHORT"]))


def test_distinct_counts_reject_values_wider_than_32_bits(
    inputs_module: ModuleType, tmp_path: Path
) -> None:
    """Refuse pairs that cannot be packed into one 64-bit key."""
    path = tmp_path / "pairs.tsv"
    path.write_text(f"1\t{1 << 32}\n")
    with pytest.raises(ValueError, match="32 bits"):
        inputs_module.distinct_values_by_cid(path, "sid")


def test_tier_keeps_neutral_organic_single_components(
    built: tuple[Path, dict, Path],
) -> None:
    """Apply the v1 tier filter and sort the rows by mass."""
    output_dir, manifest, _ = built
    tier = load_tier(output_dir)
    assert tier["cid"].tolist() == [90005, 90009, 6140, 6108, 6057, 90008]
    assert not EXCLUDED & set(tier["cid"].tolist())
    assert np.all(np.diff(tier["mass"]) >= 0)
    assert tier["mass"][0] == 150.0 and tier["mass"][-1] == 1249.99
    smiles = [
        tier["smiles"][start:stop].tobytes().decode()
        for start, stop in zip(tier["off"][:-1], tier["off"][1:], strict=True)
    ]
    assert smiles == [
        DECANOIC,
        CHLORO,
        PHE_DL,
        NITRO,
        "C1=CC(=CC=C1CC(C(=O)O)N)O",
        TRIDECANOIC,
    ]
    assert manifest["counts"]["tier_rows"] == 6
    assert manifest["counts"]["tier_cids"] == 9


def test_tier_sums_counts_over_stereoisomers(built: tuple[Path, dict, Path]) -> None:
    """Pick the CID with most substances (then the lowest CID) and sum the counts."""
    output_dir, manifest, _ = built
    tier = load_tier(output_dir)
    phe, nitro, tyr = 2, 3, 4
    # Phenylalanine: 994 (2 SIDs), 6140 (7 distinct SIDs) and 71567 (3 SIDs).
    assert tier["cid"][phe] == 6140
    assert tier["lsid"][phe] == np.float16(np.log1p(12))
    assert tier["lpmid"][phe] == np.float16(np.log1p(3))
    assert tier["lpatent"][phe] == np.float16(np.log1p(5))
    # Tyrosine: 6057 and 71098 have two SIDs each, so the lower CID wins.
    assert tier["cid"][tyr] == 6057
    assert tier["lsid"][tyr] == np.float16(np.log1p(4))
    assert tier["lpatent"][tyr] == 0
    assert tier["lsid"][nitro] == np.float16(np.log1p(1))
    assert tier["ik14"][phe] == first_block(PHE_L).encode()
    assert tier["ik14"][-1] == b""
    counts = manifest["counts"]
    assert counts["sid_rows"] == 20 and counts["sid_distinct_pairs"] == 18
    assert counts["pmid_rows"] == 5 and counts["pmid_distinct_pairs"] == 4
    assert counts["tier_rows_with_ik14"] == 4


def test_tier_natural_product_bits_and_references(
    built: tuple[Path, dict, Path],
) -> None:
    """Set COCONUT 1, LOTUS 2 and NPAtlas 4, and count distinct LOTUS DOIs."""
    tier = load_tier(built[0])
    assert tier["np"].tolist() == [2, 0, 1, 6, 3, 0]
    # Decanoic acid has a LOTUS reference but no SMILES in LOTUS or NPAtlas.
    assert tier["lotus_refs"].tolist() == [1, 0, 0, 1, 3, 0]
    assert tier["lotus_refs"].dtype == np.uint16


def test_natural_product_table(built: tuple[Path, dict, Path]) -> None:
    """Join LOTUS and NPAtlas by key and keep rows with a SMILES."""
    df_np = pl.read_parquet(built[0] / "natural_products.parquet")
    assert df_np.columns == ["ik14", "smiles", "in_lotus", "in_npatlas", "n_references"]
    rows = {row["ik14"]: row for row in df_np.iter_rows(named=True)}
    assert set(rows) == {
        first_block(NITRO),
        first_block(TYR_L),
        first_block(CAFFEINE),
    }
    nitro = rows[first_block(NITRO)]
    assert nitro["smiles"] == flat(NPATLAS_NITRO)
    assert nitro["in_lotus"] and nitro["in_npatlas"] and nitro["n_references"] == 1
    tyr = rows[first_block(TYR_L)]
    assert tyr["in_lotus"] and not tyr["in_npatlas"] and tyr["n_references"] == 3
    caffeine = rows[first_block(CAFFEINE)]
    assert not caffeine["in_lotus"] and caffeine["n_references"] is None


def test_pool_rows_for_train_and_coconut(built: tuple[Path, dict, Path]) -> None:
    """Sum counts over CIDs sharing a key; keep COCONUT rows not in train."""
    df_pool = pl.read_csv(built[0] / "pool_popularity.csv")
    assert df_pool["smiles"].to_list() == [
        TRAIN_PHE,
        TRAIN_DICHLORO,
        COCONUT_TYR,
        PALMITIC,
    ]
    rows = {row["smiles"]: row for row in df_pool.iter_rows(named=True)}
    phe = rows[TRAIN_PHE]
    assert phe["pubchem_cid"] == 6140
    assert phe["log1p_substances"] == pytest.approx(np.log1p(12))
    assert phe["log1p_pubmed"] == pytest.approx(np.log1p(3))
    assert phe["log1p_patents"] == pytest.approx(np.log1p(5))
    assert (phe["np_coconut"], phe["np_lotus"], phe["np_npatlas"]) == (1, 0, 0)
    dichloro = rows[TRAIN_DICHLORO]
    assert dichloro["pubchem_cid"] == 0 and dichloro["log1p_substances"] == 0
    assert dichloro["np_coconut"] == 0
    tyr = rows[COCONUT_TYR]
    assert tyr["pubchem_cid"] == 6057
    assert tyr["log1p_substances"] == pytest.approx(np.log1p(4))
    assert (tyr["np_coconut"], tyr["np_lotus"], tyr["np_npatlas"]) == (1, 1, 0)
    palmitic = rows[PALMITIC]
    assert palmitic["pubchem_cid"] == 0 and palmitic["np_coconut"] == 1


def test_rebuild_from_cached_extracts_is_identical(
    inputs_module: ModuleType, built: tuple[Path, dict, Path]
) -> None:
    """A second run reuses the column extracts and writes the same bytes."""
    _, manifest, root = built
    sources = {
        "pubchem_dir": root / "pubchem",
        "coconut_zip": root / "coconut/coconut_csv_lite-11-2026.zip",
        "lotus_csv": root / "lotus/260413_frozen_metadata.csv.gz",
        "npatlas_tsv": root / "npatlas/NPAtlas_download.tsv",
        "train_parquet": root / "competition/train.parquet",
    }
    second = run_build(inputs_module, root, sources, "inputs_again")
    again = json.loads((second / "build_inputs_manifest.json").read_text())
    assert again["outputs"] == manifest["outputs"]
    assert again["counts"] == manifest["counts"]


def test_build_db_rejects_tier_lists_without_main(
    builder: ModuleType, tmp_path: Path
) -> None:
    """Keep the main tier mandatory and the tier names known."""
    base = {
        "work_dir": tmp_path / "work",
        "map_dir": tmp_path / "map",
        "db_dir": tmp_path / "db",
        "input_root": tmp_path / "attached",
    }
    for names in (("delta",), ("main", "main"), ("main", "extra")):
        with pytest.raises(ValueError, match="tier_names"):
            builder.validate_config(builder.Config(**base, tier_names=names))


def test_build_db_map_and_reduce_read_v2_inputs(
    builder: ModuleType, built: tuple[Path, dict, Path], tmp_path: Path
) -> None:
    """Build DB v2 from the single tier and check the merged prior fields."""
    output_dir, _, root = built
    common = {
        "db_version": "db_v2",
        "shard_index": 0,
        "shard_count": 1,
        "competition_dir": root / "competition",
        "prior_dir": output_dir,
        "knowledge_dir": output_dir,
        "coconut_zip": root / "coconut/coconut_csv_lite-11-2026.zip",
        "work_dir": tmp_path / "work",
        "map_dir": tmp_path / "map",
        "db_dir": tmp_path / "db",
        "batch_size": 2,
        "n_workers": 1,
        "tier_names": ("main",),
        "prior_url": "local:build_inputs.py",
        "knowledge_url": "local:build_inputs.py",
    }
    attached = tmp_path / "attached"
    attached.mkdir()
    builder.main(builder.Config(**common, mode="map", input_root=attached))
    map_manifest = json.loads((tmp_path / "map/map_manifest.json").read_text())
    assert map_manifest["status"] == "complete"
    assert set(map_manifest["tiers"]) == {"main"}
    assert map_manifest["inputs"]["pool"]["url"] == "local:build_inputs.py"
    (attached / "db_v2_map").symlink_to(tmp_path / "map")
    builder.main(builder.Config(**common, mode="reduce", input_root=attached))
    manifest = json.loads((tmp_path / "db/manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["db_version"] == "db_v2"
    df = pl.read_parquet(sorted((tmp_path / "db/structures").glob("*.parquet")))
    rows = {row["ikey"]: row for row in df.iter_rows(named=True)}
    phe = rows[first_block(PHE_L)]
    assert phe["sources"] == 1 | 2 | 8
    assert phe["pubchem_cid"] == 6140
    assert phe["lsid"] == pytest.approx(np.log1p(12), abs=2e-3)
    assert phe["lpatent"] == pytest.approx(np.log1p(5), abs=2e-3)
    assert phe["np_member"] == 1
    tyr = rows[first_block(TYR_L)]
    assert tyr["sources"] == 2 | 4 | 8
    assert tyr["np_member"] == 3 and tyr["lotus_refs"] == 3
    nitro = rows[first_block(NITRO)]
    assert nitro["sources"] == 4 | 8 and nitro["np_member"] == 6
    assert rows[first_block(CAFFEINE)]["sources"] == 4
    assert rows[first_block(TRAIN_DICHLORO)]["sources"] == 1
    assert rows[first_block(PALMITIC)]["sources"] == 2
    for smiles in (DECANOIC, CHLORO, TRIDECANOIC):
        assert rows[first_block(smiles)]["sources"] == 8

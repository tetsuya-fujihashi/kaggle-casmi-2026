"""Build the candidate structure database with one Map and one Reduce step.

Read train, the popularity pool, COCONUT, and the natural-product table;
normalize structures in spawned workers, then merge mass partitions. Settings
live in Config. The final database (DB v2) is built by build_db_v2.py, which
imports this file and runs both steps on one computer; see pipeline/README.md.
Run as a script, this file installs its packages and uses the Kaggle paths of
Config, as it did for the first database (DB v1).
"""

from __future__ import annotations

import subprocess
import sys


def ensure_dependencies() -> None:
    """Install the pinned chemistry and table packages before importing them."""
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "rdkit==2026.3.3",
            "polars==1.44.2",
            "pyarrow==25.0.1",
        ]
    )


if __name__ == "__main__":
    ensure_dependencies()

import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import multiprocessing  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from collections import Counter  # noqa: E402
from collections.abc import Iterable, Iterator  # noqa: E402
from concurrent.futures import (  # noqa: E402
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    wait,
)
from dataclasses import asdict, dataclass  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

# Spawned workers inherit these limits before importing numerical libraries.
for _thread_variable in (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "POLARS_MAX_THREADS",
):
    os.environ[_thread_variable] = "1"

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import rdkit  # noqa: E402
from rdkit import Chem, RDConfig, RDLogger  # noqa: E402
from rdkit.Chem import (  # noqa: E402
    Descriptors,
    rdFingerprintGenerator,
    rdMolDescriptors,
)
from rdkit.Chem.inchi import MolToInchiKey  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

MASS_MIN, MASS_MAX, BIN_WIDTH = 100.0, 1300.0, 5
TRAIN, COCONUT, NP_TABLE, PUBCHEM = 0, 1, 2, 3
SOURCE_NAMES = ("train", "coconut", "np_table", "pubchem")
ISOTOPE = re.compile(r"\[\d+[A-Z]")
STEREO = re.compile(r"[@/\\]")  # Retain already stereo-free PubChem strings.
KEY14 = re.compile(r"[A-Z]{14}")  # Only complete ASCII first blocks are reusable.
# Main tier of DB v1. DB v2 has 90,433,104 rows; a difference only logs a warning.
EXPECTED_TIER_ROWS = 105_875_489
KNOWN_TEST_HASH = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
ROW_GROUP_SIZE = 65_536
DOC_DEFAULTS = {
    "pubchem_cid": None,
    "lsid": None,
    "lpmid": None,
    "lpatent": None,
    "np_member": 0,
    "lotus_refs": None,
}
ADDUCT_SHIFT = {
    "[M+H]+": 1.007276,
    "[M+NH4]+": 18.033826,
    "[M-H2O+H]+": 1.007276 - 18.010565,
    "[M-2H2O+H]+": 1.007276 - 2 * 18.010565,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H]-": -1.007276,
    "[M-H2O-H]-": -1.007276 - 18.010565,
    "[M+CH2O2-H]-": 44.998203,
    "[M+Cl]-": 34.969402,
}
PART_SCHEMA = pa.schema(
    [
        ("bin", pa.int16()),
        ("source", pa.int8()),
        ("source_bit", pa.uint8()),
        ("ikey", pa.string()),
        ("smiles", pa.string()),
        ("mass", pa.float64()),
        ("formula", pa.string()),
        ("charge", pa.int8()),
        ("np", pa.float32()),
        ("morgan_on_bits", pa.list_(pa.uint16())),
        ("pubchem_cid", pa.int64()),
        ("lsid", pa.float32()),
        ("lpmid", pa.float32()),
        ("lpatent", pa.float32()),
        ("np_member", pa.uint8()),
        ("lotus_refs", pa.int32()),
    ]
)
OUTPUT_COLUMNS = [
    "ikey",
    "smiles",
    "mass",
    "formula",
    "charge",
    "np",
    "morgan_on_bits",
    "sources",
    "pubchem_cid",
    "lsid",
    "lpmid",
    "lpatent",
    "np_member",
    "lotus_refs",
]
LOGGER = logging.getLogger("build_db")
_MORGAN: Any = None
_NP: Any = None
_NPSCORER: Any = None
_ENUMERATOR: Any = None
_TIER_CACHE: dict[str, dict[str, np.ndarray]] = {}


@dataclass
class Config:
    """All build settings; edit these values before running a Kaggle script."""

    db_version: str = "db_v1"
    mode: str = "map"
    shard_index: int = 0
    shard_count: int = 2
    input_root: Path = Path("/kaggle/input")
    map_dir: Path = Path("/kaggle/working/db_v1_map")
    map_time_limit_s: int = 36_000
    key_check_every: int = 1_000
    competition_dir: Path = Path(
        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra"
    )
    prior_dir: Path = Path("/kaggle/input/db-v2-inputs")
    knowledge_dir: Path = Path("/kaggle/input/db-v2-inputs")
    coconut_url: str = (
        "https://coconut.s3.uni-jena.de/prod/downloads/2026-11/"
        "coconut_csv_lite-11-2026.zip"
    )
    coconut_zip: Path | None = None
    work_dir: Path = Path("/kaggle/temp/db_v1")
    db_dir: Path = Path("/kaggle/working/db_v1")
    batch_size: int = 1_000_000
    n_workers: int = 4
    batch_timeout_s: int = 3600
    max_tier_rows: int | None = None
    tier_names: tuple[str, ...] = ("main",)  # DB v1 also had "delta" and "growth".
    # Recorded in the manifest as the sources of the tier, pool and knowledge table.
    prior_url: str = "local:build_inputs.py"
    knowledge_url: str = "local:build_inputs.py"


@dataclass
class TierSpec:
    """A single independently aligned PubChem tier and its validated paths."""

    name: str
    paths: dict[str, Path]
    n_rows: int


@dataclass
class BatchJob:
    """A map task containing either records or a range of one PubChem tier."""

    source: int
    number: int
    part_path: Path
    records: list[tuple[str, dict[str, Any]]] | None = None
    tier: TierSpec | None = None
    start: int = 0
    stop: int = 0


@dataclass
class MapInventory:
    """Track unique completed parts discovered in attached Map datasets."""

    manifests: list[tuple[Path, dict[str, Any]]]
    parts: dict[str, Path]
    entries: dict[str, dict[str, Any]]
    small_jobs_total: int | None


def utc_now() -> str:
    """Return an ISO timestamp with an explicit UTC timezone."""
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    """Hash a file without reading the whole file into memory.

    Args:
        path: File to hash.

    Returns:
        The hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Atomically save build state, including failed or partial builds.

    Args:
        path: Destination JSON path.
        manifest: Serializable run state; paths are converted to strings.
    """
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def init_worker() -> None:
    """Load the NP model and Morgan generator once per worker process."""
    global _MORGAN, _NP, _NPSCORER
    RDLogger.DisableLog("rdApp.*")
    if _MORGAN is None:
        sys.path.insert(0, str(Path(RDConfig.RDContribDir) / "NP_Score"))
        import npscorer

        _NPSCORER = npscorer
        _MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
        _NP = npscorer.readNPModel()


def process_record(
    smiles: str, source: int, docs: dict[str, Any]
) -> tuple[str, dict[str, Any] | None]:
    """Normalize one structure and compute its stored descriptors.

    Args:
        smiles: Input SMILES; stereo-free PubChem strings are preserved.
        source: Source number in priority order, from zero to three.
        docs: Popularity and membership values, plus PubChem's optional ikey.

    Returns:
        A status (kept, multi, isotope, parse, or mass) and an optional row.
    """
    if source not in range(4):
        raise ValueError(f"Unknown source: {source}")
    if not isinstance(smiles, str) or not smiles.strip():
        return "parse", None
    if "." in smiles:
        return "multi", None
    has_isotope = ISOTOPE.search(smiles) is not None
    if source != TRAIN and has_isotope:
        return "isotope", None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "parse", None
    # The tier already has no stereochemistry; avoid rewriting every string.
    if source == PUBCHEM and STEREO.search(smiles) is None:
        flat = smiles
    else:
        flat = Chem.MolToSmiles(mol, isomericSmiles=False)
    if has_isotope:
        # Train's labeled records are retained as the unlabeled structure.
        mol = Chem.MolFromSmiles(flat)
    mass = Descriptors.ExactMolWt(mol)
    if not MASS_MIN <= mass < MASS_MAX:
        return "mass", None
    # Other sources keep their existing chemistry-derived identities.
    ikey = docs.get("ikey") if source == PUBCHEM else None
    if not ikey:
        ikey = MolToInchiKey(mol)[:14]
    if not ikey:
        return "parse", None
    if _MORGAN is None:
        init_worker()
    metadata = DOC_DEFAULTS | {key: docs[key] for key in DOC_DEFAULTS if key in docs}
    return "kept", {
        "bin": int(mass // BIN_WIDTH * BIN_WIDTH),
        "source": source,
        "source_bit": 1 << source,
        "ikey": ikey,
        "smiles": flat,
        "mass": mass,
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "charge": Chem.GetFormalCharge(mol),
        "np": _NPSCORER.scoreMol(mol, _NP),
        "morgan_on_bits": list(_MORGAN.GetFingerprint(mol).GetOnBits()),
        **metadata,
    }


def process_batch(
    records: Iterable[tuple[str, dict[str, Any]]],
    source: int,
    part_path: Path,
    key_check_every: int = 1000,
) -> tuple[dict[str, int], dict[str, int]]:
    """Write bounded row groups and audit sampled PubChem array identities.

    Args:
        records: SMILES and metadata records from one source.
        source: Source number for every record.
        part_path: Final part path, published only after successful completion.
        key_check_every: Kept PubChem row interval for comparing array identities.

    Returns:
        Separate processing-status counts and checked/mismatch/computed counts.

    Raises:
        ValueError: The sampling interval is invalid or array identities are misaligned.
    """
    # Row counts and identity-audit counts have distinct denominators.
    if key_check_every <= 0:
        raise ValueError("key_check_every must be positive")
    counts: Counter[str] = Counter()
    key_checks = {"checked": 0, "mismatch": 0, "computed": 0}
    rows: list[dict[str, Any]] = []
    temporary = Path(f"{part_path}.tmp")
    with pq.ParquetWriter(temporary, PART_SCHEMA, compression="zstd") as writer:
        for smiles, docs in records:
            status, row = process_record(smiles, source, docs)
            counts[status] += 1
            if row is not None:
                if source == PUBCHEM:
                    provided_key = docs.get("ikey")
                    if not provided_key:
                        key_checks["computed"] += 1
                    elif counts["kept"] % key_check_every == 0:
                        mol = Chem.MolFromSmiles(row["smiles"])
                        computed_key = MolToInchiKey(mol)[:14]
                        key_checks["checked"] += 1
                        key_checks["mismatch"] += computed_key != provided_key
                rows.append(row)
            if len(rows) >= ROW_GROUP_SIZE:
                rows.sort(key=lambda item: item["bin"])
                writer.write_table(pa.Table.from_pylist(rows, schema=PART_SCHEMA))
                rows.clear()
        if rows:
            rows.sort(key=lambda item: item["bin"])
            writer.write_table(pa.Table.from_pylist(rows, schema=PART_SCHEMA))
    if (
        key_checks["checked"] >= 100
        and key_checks["mismatch"] / key_checks["checked"] > 0.1
    ):
        raise ValueError(
            "PubChem array identity mismatch exceeds 10% "
            f"after {key_checks['checked']} checks"
        )
    # A killed or failed batch leaves only its non-reusable .tmp file.
    temporary.replace(part_path)
    return dict(counts), key_checks


def find_file(root: Path, filename: str) -> Path:
    """Find an input by name, rejecting missing and ambiguous dataset layouts.

    Args:
        root: Explicitly configured dataset directory.
        filename: Required file basename.

    Returns:
        The single matching path.

    Raises:
        FileNotFoundError: No match exists.
        ValueError: Multiple matches exist.
    """
    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Missing {filename} under {root}")
    if len(matches) != 1:
        raise ValueError(f"Ambiguous input {filename}: {matches}")
    return matches[0]


def validate_tier(name: str, paths: dict[str, Path]) -> TierSpec:
    """Validate array types, lengths, ordering, and SMILES offsets before mapping.

    Args:
        name: Tier name: main, delta, or growth.
        paths: Paths keyed by mass, off, smiles, ik14, cid, lsid, lpmid, np,
            lotus_refs, and (for main) lpatent.

    Returns:
        The validated tier descriptor.

    Raises:
        ValueError: An array is incompatible or misaligned.
    """
    required = {  # Include the aligned reusable InChI first-block array.
        "mass",
        "off",
        "smiles",
        "ik14",
        "cid",
        "lsid",
        "lpmid",
        "np",
        "lotus_refs",
    }
    if name == "main":
        required.add("lpatent")
    if not required <= paths.keys():
        raise ValueError(f"{name}: missing arrays {sorted(required - paths.keys())}")
    arrays = {
        key: np.load(path, mmap_mode="r", allow_pickle=False)
        for key, path in paths.items()
    }
    expected_types = {
        "mass": np.dtype("float64"),
        "off": np.dtype("int64"),
        "smiles": np.dtype("uint8"),
        "ik14": np.dtype("S14"),  # Validate layout here; audit contents during Map.
        "cid": np.dtype("int32"),
        "lsid": np.dtype("float16"),
        "lpmid": np.dtype("float16"),
        "lpatent": np.dtype("float16"),
        "np": np.dtype("uint8"),
        "lotus_refs": np.dtype("uint16" if name == "main" else "uint32"),
    }
    n_rows = len(arrays["mass"])
    for key, array in arrays.items():
        if array.ndim != 1 or array.dtype != expected_types[key]:
            raise ValueError(
                f"{name}/{key}: expected 1-D {expected_types[key]}, "
                f"got {array.shape} {array.dtype}"
            )
        expected_length = n_rows + 1 if key == "off" else n_rows
        if key != "smiles" and len(array) != expected_length:
            raise ValueError(f"{name}/{key}: length {len(array)} != {expected_length}")
    offsets, mass = arrays["off"], arrays["mass"]
    if offsets[0] != 0 or offsets[-1] != len(arrays["smiles"]):
        raise ValueError(f"{name}: offsets do not cover the SMILES byte array")
    for start in range(0, n_rows, 1_000_000):
        stop = min(n_rows, start + 1_000_000)
        block = mass[max(0, start - 1) : stop]
        if not np.isfinite(block).all() or np.any(block[1:] < block[:-1]):
            raise ValueError(f"{name}: masses are not finite and sorted at {start}")
        if np.any(offsets[start + 1 : stop + 1] <= offsets[start:stop]):
            raise ValueError(
                f"{name}: SMILES offsets are not strictly increasing at {start}"
            )
        for key in ("lsid", "lpmid", "lpatent"):
            if key in arrays:
                values = arrays[key][start:stop]
                if not np.isfinite(values).all() or np.any(values < 0):
                    raise ValueError(f"{name}/{key}: invalid log counts at {start}")
        if np.any(arrays["np"][start:stop] > 7):
            raise ValueError(f"{name}: unknown natural-product membership bits")
        if np.any(arrays["lotus_refs"][start:stop] > np.iinfo(np.int32).max):
            raise ValueError(f"{name}: lotus_refs would overflow Int32")
    if name == "main" and n_rows != EXPECTED_TIER_ROWS:
        LOGGER.warning(
            "PubChem main has %s rows; design expected %s", n_rows, EXPECTED_TIER_ROWS
        )
    LOGGER.info("Validated tier %s: %s rows", name, n_rows)
    return TierSpec(name, paths, n_rows)


def tier_records(
    tier: TierSpec, start: int, stop: int
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield aligned SMILES and metadata directly from memory-mapped arrays.

    Args:
        tier: Validated tier descriptor.
        start: Inclusive row index.
        stop: Exclusive row index.

    Yields:
        SMILES, aligned document values, and an optional validated array ikey.
    """
    if not 0 <= start <= stop <= tier.n_rows:
        raise ValueError(f"Invalid {tier.name} row range: {start}:{stop}")
    cache_key = str(tier.paths["mass"])
    if cache_key not in _TIER_CACHE:
        _TIER_CACHE[cache_key] = {
            key: np.load(path, mmap_mode="r", allow_pickle=False)
            for key, path in tier.paths.items()
        }
    arrays = _TIER_CACHE[cache_key]
    for index in range(start, stop):
        left, right = arrays["off"][index : index + 2]
        smiles = arrays["smiles"][left:right].tobytes().decode("ascii")
        cid = int(arrays["cid"][index])
        # Missing or malformed array keys fall back to RDKit in process_record.
        try:
            raw_key = arrays["ik14"][index].decode("ascii")
        except UnicodeDecodeError:
            raw_key = ""
        ikey = raw_key if KEY14.fullmatch(raw_key) else None
        yield (
            smiles,
            {
                "ikey": ikey,
                "pubchem_cid": cid if cid > 0 else None,
                "lsid": float(arrays["lsid"][index]),
                "lpmid": float(arrays["lpmid"][index]),
                "lpatent": float(arrays["lpatent"][index])
                if "lpatent" in arrays
                else None,
                "np_member": int(arrays["np"][index]),
                "lotus_refs": int(arrays["lotus_refs"][index]),
            },
        )


def file_info(path: Path, rows: int | None = None) -> dict[str, Any]:
    """Describe an input without hashing multi-gigabyte arrays unnecessarily.

    Args:
        path: Input path.
        rows: Optional logical row count.

    Returns:
        Path, size in bytes, and the row count when supplied.
    """
    info: dict[str, Any] = {"path": str(path), "bytes": path.stat().st_size}
    if rows is not None:
        info["rows"] = rows
    return info


def inspect_inputs(config: Config) -> tuple[dict[str, Path], list[TierSpec]]:
    """Check required columns and all PubChem arrays before downloading COCONUT.

    Args:
        config: Input locations and runtime settings.

    Returns:
        Named small input files and the three validated PubChem tiers.
    """
    files = {
        "train": find_file(config.competition_dir, "train.parquet"),
        "test": find_file(config.competition_dir, "test.parquet"),
        "pool": find_file(config.prior_dir, "pool_popularity.csv"),
        "knowledge": find_file(config.knowledge_dir, "natural_products.parquet"),
    }
    expected_columns = {
        "train": {"normalized_smiles"},
        "test": {"molecule_id", "precursor_mz", "adduct"},
        "pool": {
            "smiles",
            "pubchem_cid",
            "log1p_substances",
            "log1p_pubmed",
            "log1p_patents",
            "np_coconut",
            "np_lotus",
            "np_npatlas",
        },
        "knowledge": {"smiles", "in_lotus", "in_npatlas", "n_references"},
    }
    for name, path in files.items():
        columns = (
            pl.scan_csv(path).collect_schema().names()
            if name == "pool"
            else pq.read_schema(path).names
        )
        missing = expected_columns[name] - set(columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
    tiers = []
    fields = (  # Each independently aligned tier now also supplies ik14.
        "mass",
        "off",
        "smiles",
        "ik14",
        "cid",
        "lsid",
        "lpmid",
        "np",
        "lotus_refs",
    )
    prefixes = {"main": "pc_", "delta": "delta_pc_", "growth": "growth_pc_"}
    for name in config.tier_names:  # DB v2 builds its single tier from PubChem.
        prefix = prefixes[name]
        tier_fields = (*fields, "lpatent") if name == "main" else fields
        paths = {
            key: find_file(config.prior_dir, f"{prefix}{key}.npy")
            for key in tier_fields
        }
        tiers.append(validate_tier(name, paths))
    return files, tiers


def prepare_coconut(config: Config) -> tuple[Path, str]:
    """Download the official archive, or use an explicitly configured local zip.

    Args:
        config: Archive URL and optional local file.

    Returns:
        Archive path and the unique lite CSV member name.
    """
    path = config.coconut_zip
    if path is None:
        path = config.work_dir / "coconut_csv_lite-11-2026.zip"
        temporary = path.with_suffix(".zip.download")
        LOGGER.info("Downloading COCONUT from %s", config.coconut_url)
        subprocess.run(
            [
                "curl",
                "-L",
                "--fail",
                "--retry",
                "5",
                "--connect-timeout",
                "60",
                "--max-time",
                "3600",
                "-o",
                str(temporary),
                config.coconut_url,
            ],
            check=True,
        )
        temporary.replace(path)
    if not path.is_file():
        raise FileNotFoundError(f"COCONUT archive not found: {path}")
    with zipfile.ZipFile(path) as archive:
        members = [
            name
            for name in archive.namelist()
            if Path(name).name == "coconut_csv_lite-11-2026.csv"
        ]
        if len(members) != 1:
            raise ValueError(
                f"Expected one COCONUT lite CSV in {path}; found {members}"
            )
        with archive.open(members[0]) as handle:
            schema = pl.read_csv(handle, n_rows=0).columns
        if "canonical_smiles" not in schema:
            raise ValueError("COCONUT CSV has no canonical_smiles column")
    return path, members[0]


def small_records(
    files: dict[str, Path], coconut_zip: Path, coconut_member: str
) -> Iterator[tuple[int, str, dict[str, Any]]]:
    """Read only approved structure and popularity columns from small sources.

    Args:
        files: Named train, test, pool, and knowledge files.
        coconut_zip: Official COCONUT archive.
        coconut_member: Lite CSV member name.

    Yields:
        Source, SMILES, and document values in deterministic order.
    """
    df_train = pl.read_parquet(files["train"], columns=["normalized_smiles"])
    for smiles in df_train.get_column("normalized_smiles").unique().sort():
        yield TRAIN, smiles, DOC_DEFAULTS.copy()
    pool_columns = [
        "smiles",
        "pubchem_cid",
        "log1p_substances",
        "log1p_pubmed",
        "log1p_patents",
        "np_coconut",
        "np_lotus",
        "np_npatlas",
    ]
    df_pool = pl.read_csv(files["pool"], columns=pool_columns).select(pool_columns)
    for (
        smiles,
        cid,
        lsid,
        lpmid,
        lpatent,
        coconut,
        lotus,
        npatlas,
    ) in df_pool.iter_rows():
        member = int(coconut or 0) + 2 * int(lotus or 0) + 4 * int(npatlas or 0)
        valid_cid = cid is not None and cid > 0
        yield (
            COCONUT if coconut else TRAIN,
            smiles,
            {
                "pubchem_cid": int(cid) if valid_cid else None,
                "lsid": lsid if valid_cid else None,
                "lpmid": lpmid if valid_cid else None,
                "lpatent": lpatent if valid_cid else None,
                "np_member": member,
                "lotus_refs": None,
            },
        )
    with (
        zipfile.ZipFile(coconut_zip) as archive,
        archive.open(coconut_member) as handle,
    ):
        df_coconut = pl.read_csv(handle, columns=["canonical_smiles"])
    for smiles in df_coconut.get_column("canonical_smiles"):
        yield COCONUT, smiles, DOC_DEFAULTS | {"np_member": 1}
    knowledge_columns = ["smiles", "in_lotus", "in_npatlas", "n_references"]
    df_knowledge = pl.read_parquet(files["knowledge"], columns=knowledge_columns)
    for smiles, lotus, npatlas, references in df_knowledge.select(
        knowledge_columns
    ).iter_rows():
        yield (
            NP_TABLE,
            smiles,
            DOC_DEFAULTS
            | {
                "np_member": 2 * int(lotus or 0) + 4 * int(npatlas or 0),
                "lotus_refs": int(references) if references is not None else None,
            },
        )


def iter_tier_jobs(
    config: Config, tiers: list[TierSpec], done: set[str]
) -> Iterator[BatchJob]:
    """Yield unfinished interleaved PubChem batches assigned to this shard.

    Args:
        config: Range, shard, and output settings.
        tiers: The independently aligned PubChem tiers.
        done: Completed part basenames in attached inputs.

    Yields:
        Deterministically named range-only jobs.
    """
    index = 0
    for tier in tiers:
        stop = (
            min(tier.n_rows, config.max_tier_rows)
            if (tier.name == "main" and config.max_tier_rows is not None)
            else tier.n_rows
        )
        for start in range(0, stop, config.batch_size):
            name = f"part-{tier.name}-{start:09d}.parquet"
            if index % config.shard_count == config.shard_index and name not in done:
                yield BatchJob(
                    PUBCHEM,
                    index,
                    config.map_dir / name,
                    tier=tier,
                    start=start,
                    stop=min(start + config.batch_size, stop),
                )
            index += 1


def iter_jobs(
    config: Config,
    files: dict[str, Path],
    tiers: list[TierSpec],
    coconut_zip: Path | None = None,
    coconut_member: str | None = None,
    done: set[str] | None = None,
    manifest: dict[str, Any] | None = None,
) -> Iterator[BatchJob]:
    """Plan small-source parts once and append this shard's PubChem ranges.

    Args:
        config: Explicit build settings.
        files: Small input paths.
        tiers: Validated PubChem tiers.
        coconut_zip: Archive only when small sources require processing.
        coconut_member: CSV member of that archive.
        done: Attached completed part basenames.
        manifest: Current Map state, updated with the small-source job count.

    Yields:
        Unfinished jobs without copying completed input parts.
    """
    done = set() if done is None else done
    if config.shard_index == 0 and coconut_zip is not None:
        if coconut_member is None:
            raise ValueError("COCONUT member is required when planning small sources")
        number = 0
        buffers: dict[int, list[tuple[str, dict[str, Any]]]] = {i: [] for i in range(3)}
        for source, smiles, docs in small_records(files, coconut_zip, coconut_member):
            buffer = buffers[source]
            buffer.append((smiles, docs))
            if len(buffer) >= config.batch_size:
                name = f"part-small-{source}-{number:06d}.parquet"
                if name not in done:
                    yield BatchJob(
                        source, number, config.map_dir / name, records=buffer
                    )
                number += 1
                buffers[source] = []
        for source, buffer in buffers.items():
            if buffer:
                name = f"part-small-{source}-{number:06d}.parquet"
                if name not in done:
                    yield BatchJob(
                        source, number, config.map_dir / name, records=buffer
                    )
                number += 1
        if manifest is not None:
            manifest["small_jobs_total"] = number
    yield from iter_tier_jobs(config, tiers, done)


def find_map_manifests(input_root: Path) -> list[Path]:
    """Find each attached Map manifest, including symlinked dataset mounts.

    Args:
        input_root: Root under which datasets or kernel outputs are attached.

    Returns:
        Unique resolved manifest paths in path order.
    """
    hits = glob.glob(str(input_root / "**" / "map_manifest.json"), recursive=True)
    return sorted({Path(hit).resolve() for hit in hits})


def read_map_inputs(
    config: Config,
    tiers: list[TierSpec],
    for_reduce: bool = False,
) -> MapInventory:
    """Discover reusable parts and reject incompatible attached runs.

    Args:
        config: Current version, batching, and mounted input settings.
        tiers: Current tier row counts used to reject a changed input dataset.
        for_reduce: Also require valid Parquet row counts and complete ranges.

    Returns:
        Unique part files, their metadata, and the originating manifests.
    """
    manifests: list[tuple[Path, dict[str, Any]]] = []
    parts: dict[str, Path] = {}
    entries: dict[str, dict[str, Any]] = {}
    small_total: int | None = None
    coconut_hashes: set[str] = set()
    expected_rows = {tier.name: tier.n_rows for tier in tiers}
    versions = {
        "rdkit": rdkit.__version__,
        "polars": pl.__version__,
        "pyarrow": pa.__version__,
    }
    for path in find_map_manifests(config.input_root):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("kind") != "map":
            raise ValueError(f"Not a Map manifest: {path}")
        settings = data.get("settings", {})
        for name, expected in (
            ("db_version", config.db_version),
            ("batch_size", config.batch_size),
            ("max_tier_rows", config.max_tier_rows),
        ):
            observed = data.get(name) if name == "db_version" else settings.get(name)
            if observed != expected:
                raise ValueError(
                    f"Incompatible {name} in {path}: {observed} != {expected}"
                )
        recorded_tiers = {
            name: info["rows"] for name, info in data.get("tiers", {}).items()
        }
        if recorded_tiers and recorded_tiers != expected_rows:
            raise ValueError(f"Incompatible tier row counts in {path}")
        if data.get("parts") and not recorded_tiers:
            raise ValueError(f"Missing tier metadata for completed parts in {path}")
        if for_reduce and any(
            data.get("versions", {}).get(k) != v for k, v in versions.items()
        ):
            raise ValueError(f"Incompatible package versions in {path}")
        value = data.get("small_jobs_total")
        if value is not None:
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"Invalid small_jobs_total in {path}")
            if small_total is not None and small_total != value:
                raise ValueError("Map manifests disagree on small_jobs_total")
            small_total = value
        coconut = data.get("inputs", {}).get("coconut", {})
        if coconut.get("sha256"):
            coconut_hashes.add(coconut["sha256"])
        manifests.append((path, data))
        for name, entry in sorted(data.get("parts", {}).items()):
            if (
                Path(name).name != name
                or not name.startswith("part-")
                or not name.endswith(".parquet")
            ):
                raise ValueError(f"Invalid part filename in {path}")
            part = path.parent / name
            if not part.is_file():
                if for_reduce:
                    raise FileNotFoundError(
                        f"Missing {name}; check Dataset upload omissions "
                        "or CSV conversion"
                    )
                continue
            if for_reduce:
                kept = entry.get("counts", {}).get("kept", 0)
                if pq.ParquetFile(part).metadata.num_rows != kept:
                    raise ValueError(
                        f"Parquet row count disagrees with kept count: {name}"
                    )
            if name in parts:
                LOGGER.warning(
                    "Duplicate part %s; using first path %s", name, parts[name]
                )
                continue
            parts[name], entries[name] = part, entry
    if len(coconut_hashes) > 1:
        raise ValueError("Map manifests disagree on the COCONUT sha256")
    inventory = MapInventory(manifests, parts, entries, small_total)
    if for_reduce:
        if not manifests:
            log_input_listing()
            raise FileNotFoundError(
                f"No map_manifest.json found under {config.input_root}"
            )
        expected_names: set[str] = set()
        for tier in tiers:
            stop = (
                min(tier.n_rows, config.max_tier_rows)
                if (tier.name == "main" and config.max_tier_rows is not None)
                else tier.n_rows
            )
            for start in range(0, stop, config.batch_size):
                name = f"part-{tier.name}-{start:09d}.parquet"
                expected_names.add(name)
                if name in entries:
                    entry = entries[name]
                    if (
                        entry.get("source"),
                        entry.get("tier"),
                        entry.get("start"),
                        entry.get("stop"),
                    ) != (
                        PUBCHEM,
                        tier.name,
                        start,
                        min(start + config.batch_size, stop),
                    ):
                        raise ValueError(f"Part range metadata is inconsistent: {name}")
        missing = sorted(expected_names - parts.keys())
        if missing:
            raise ValueError(
                "Missing Map parts; attach every Map Dataset or run map-rest: "
                + ", ".join(missing)
            )
        extras = set(parts) - expected_names
        if any(not name.startswith("part-small-") for name in extras):
            raise ValueError("Attached runs contain unexpected PubChem part ranges")
        if small_total is None or len(extras) != small_total:
            raise ValueError("Missing small-source parts or small_jobs_total")
        numbers = []
        for name in extras:
            match = re.fullmatch(r"part-small-([0-2])-(\d{6,})\.parquet", name)
            if match is None or entries[name].get("source") != int(match[1]):
                raise ValueError(f"Invalid small-source part metadata: {name}")
            numbers.append(int(match[2]))
        if sorted(numbers) != list(range(small_total)):
            raise ValueError("Small-source part sequence is incomplete")
    return inventory


def run_job(
    job: BatchJob, key_check_every: int = 1000
) -> tuple[dict[str, int], dict[str, int], float]:
    """Execute one worker job without returning its large descriptor table.

    Args:
        job: Map batch description.
        key_check_every: Interval between sampled retained PubChem identity checks.

    Returns:
        Status counts, separate identity-audit counts, and worker elapsed seconds.
    """
    started = time.monotonic()
    records = (
        tier_records(job.tier, job.start, job.stop)
        if job.tier is not None
        else job.records
    )
    if records is None:
        raise ValueError("Map job has neither records nor a PubChem range")
    # Keep audit counters out of the processing-status row totals.
    counts, key_checks = process_batch(
        records, job.source, job.part_path, key_check_every=key_check_every
    )
    return counts, key_checks, time.monotonic() - started


def terminate_executor(executor: ProcessPoolExecutor) -> None:
    """Stop owned workers on failure without waiting indefinitely in shutdown.

    Args:
        executor: This build's process pool.
    """
    # Python 3.11 lacks the public terminate_workers method added in 3.14.
    processes = list((getattr(executor, "_processes", None) or {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
    executor.shutdown(wait=False, cancel_futures=True)


def map_inputs(
    jobs: Iterable[BatchJob],
    config: Config,
    manifest: dict[str, Any] | None = None,
    started: float | None = None,
) -> bool:
    """Schedule at most n_workers jobs and checkpoint every successful part.

    Args:
        jobs: Unfinished jobs belonging to this run.
        config: Worker, output, timeout, and soft-deadline settings.
        manifest: Mutable Map state persisted after each completed job.
        started: Main's monotonic start, including input validation time.

    Returns:
        Whether the soft deadline prevented any new work from being submitted.
    """
    started = time.monotonic() if started is None else started
    state: dict[str, Any] = {"parts": {}} if manifest is None else manifest
    state.setdefault("parts", {})
    config.map_dir.mkdir(parents=True, exist_ok=True)
    planned = completed = 0
    stopped = False

    def record_result(
        job: BatchJob, result: tuple[dict[str, int], dict[str, int], float]
    ) -> None:
        """Persist a completed task's counts after its atomic part publication.

        Args:
            job: Completed batch.
            result: Status counts, key audit, and duration from the worker.
        """
        nonlocal completed
        counts, checks, elapsed = result
        state["parts"][job.part_path.name] = {
            "source": job.source,
            "tier": job.tier.name if job.tier else None,
            "start": job.start if job.tier else None,
            "stop": job.stop if job.tier else None,
            "counts": counts,
            "key_checks": checks,
            "elapsed_s": elapsed,
        }
        completed += 1
        write_manifest(config.map_dir / "map_manifest.json", state)
        LOGGER.info(
            "Map part=%s rows=%s counts=%s key_checks=%s elapsed_s=%.2f",
            job.part_path.name,
            sum(counts.values()),
            counts,
            checks,
            elapsed,
        )

    if config.n_workers == 1:
        init_worker()
        for job in jobs:
            planned += 1
            if time.monotonic() - started >= config.map_time_limit_s:
                stopped = True
                continue
            record_result(job, run_job(job, config.key_check_every))
    else:
        executor = ProcessPoolExecutor(
            max_workers=config.n_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
        )
        pending: dict[Future[Any], BatchJob] = {}

        def drain() -> None:
            """Wait for worker progress and propagate errors without hanging."""
            done, _ = wait(
                pending, timeout=config.batch_timeout_s, return_when=FIRST_COMPLETED
            )
            if not done:
                raise TimeoutError(f"No map progress in {config.batch_timeout_s}s")
            for future in done:
                record_result(pending.pop(future), future.result())

        try:
            for job in jobs:
                planned += 1
                if time.monotonic() - started >= config.map_time_limit_s:
                    stopped = True
                    continue
                pending[executor.submit(run_job, job, config.key_check_every)] = job
                if len(pending) >= config.n_workers:
                    drain()
            while pending:
                drain()
        except BaseException:
            terminate_executor(executor)
            raise
        else:
            executor.shutdown(wait=True)
    state["remaining_parts"] = planned - completed
    return stopped


def reduce_bin(parts_glob: str | list[Path], bin_value: int, out_path: Path) -> int:
    """Merge one mass bin by non-tautomeric key and molecular formula.

    Args:
        parts_glob: Map part file pattern.
        bin_value: Lower edge of the five-Dalton mass partition.
        out_path: Final partition path.

    Returns:
        Number of unique rows written, or zero for an empty partition.
    """
    df_parts = (
        pl.scan_parquet(parts_glob)
        .filter(pl.col("bin") == bin_value)
        .collect()
        .sort(["source", "smiles"])
    )
    if df_parts.is_empty():
        return 0
    df_out = (
        df_parts.group_by(["ikey", "formula"], maintain_order=True)
        .agg(
            pl.col("smiles", "mass", "charge", "np", "morgan_on_bits").first(),
            pl.col("source_bit").bitwise_or().alias("sources"),
            pl.col("pubchem_cid").min().cast(pl.UInt32),
            pl.col("lsid", "lpmid", "lpatent", "lotus_refs").max(),
            pl.col("np_member").bitwise_or(),
        )
        .sort(["mass", "ikey", "formula"])
        .select(OUTPUT_COLUMNS)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.write_parquet(
        out_path,
        compression="zstd",
        compression_level=3,
        row_group_size=ROW_GROUP_SIZE,
        statistics=True,
    )
    return df_out.height


def load_window(
    db_dir: Path,
    neutral_mass: float,
    ppm: float = 10.0,
    min_delta: float = 0.0,
    columns: list[str] | None = None,
) -> pl.DataFrame:
    """Read every intersecting mass bin and keep the nearest row per ikey.

    Args:
        db_dir: Completed database directory.
        neutral_mass: Query neutral mass in Daltons.
        ppm: Symmetric relative mass tolerance.
        min_delta: Optional absolute minimum tolerance, for B0 diagnostics.
        columns: Optional output projection; deduplication still uses mass and key.

    Returns:
        Rows in error order, with at most one row per non-tautomeric ikey.
    """
    if not math.isfinite(neutral_mass) or neutral_mass <= 0:
        raise ValueError("neutral_mass must be finite and positive")
    if (
        not math.isfinite(ppm)
        or not math.isfinite(min_delta)
        or min(ppm, min_delta) < 0
    ):
        raise ValueError("Mass tolerances must be finite and nonnegative")
    delta = max(neutral_mass * ppm * 1e-6, min_delta)
    low, high = neutral_mass - delta, neutral_mass + delta
    first = max(int(MASS_MIN), math.floor(low / BIN_WIDTH) * BIN_WIDTH)
    last = min(int(MASS_MAX) - BIN_WIDTH, math.floor(high / BIN_WIDTH) * BIN_WIDTH)
    paths = [
        db_dir / "structures" / f"mass_{value:04d}.parquet"
        for value in range(first, last + BIN_WIDTH, BIN_WIDTH)
    ]
    paths = [path for path in paths if path.is_file()]
    if not paths:
        df_empty = pl.from_arrow(pa.Table.from_pylist([], schema=PART_SCHEMA))
        assert isinstance(df_empty, pl.DataFrame)
        part_schema = df_empty.schema
        schema = {
            name: part_schema[name] for name in OUTPUT_COLUMNS if name in part_schema
        }
        schema["sources"] = pl.UInt8()
        schema["pubchem_cid"] = pl.UInt32()
        df_empty = pl.DataFrame(schema=schema).select(OUTPUT_COLUMNS)
        return df_empty.select(columns) if columns is not None else df_empty
    query = pl.scan_parquet(paths).filter(pl.col("mass").is_between(low, high))
    if columns is not None:
        query = query.select(list(dict.fromkeys([*columns, "mass", "ikey", "formula"])))
    df_window = (
        query.collect()
        .with_columns((pl.col("mass") - neutral_mass).abs().alias("_error"))
        .sort(["_error", "ikey", "formula"])
        .unique("ikey", keep="first", maintain_order=True)
        .drop("_error")
    )
    return df_window.select(columns) if columns is not None else df_window


def official_key(smiles: str) -> str | None:
    """Compute the competition's official key only for shortlisted SMILES.

    Args:
        smiles: Candidate structure.

    Returns:
        First InChIKey block after tautomer canonicalization, or None if invalid.
    """
    global _ENUMERATOR
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    if _ENUMERATOR is None:
        _ENUMERATOR = rdMolStandardize.TautomerEnumerator()
    key = MolToInchiKey(_ENUMERATOR.Canonicalize(mol))
    return key[:14] if key else None


def dedupe_by_official_key(smiles_ranked: list[str], limit: int = 25) -> list[str]:
    """Keep the first valid SMILES per official key, stopping at the limit.

    Args:
        smiles_ranked: Candidates already ordered by a downstream ranker.
        limit: Maximum number to retain, between zero and 25.

    Returns:
        The original, best-ranked SMILES for each retained official key.
    """
    if not 0 <= limit <= 25:
        raise ValueError("limit must be between 0 and 25")
    if limit == 0:
        return []
    seen: set[str] = set()
    result = []
    for smiles in smiles_ranked:
        key = official_key(smiles)
        if key is not None and key not in seen:
            seen.add(key)
            result.append(smiles)
            if len(result) >= limit:
                break
    return result


def reduce_all(config: Config, parts: list[Path]) -> tuple[int, dict[str, Any]]:
    """Reduce partitions and count fingerprint frequencies and source overlap.

    Args:
        config: Intermediate and final paths.
        parts: Validated unique Map files from attached datasets.

    Returns:
        Total output rows and aggregate structural statistics.
    """
    bit_counts = {name: np.zeros(4096, dtype=np.int64) for name in SOURCE_NAMES}
    source_rows: Counter[str] = Counter()
    combinations: dict[int, dict[str, int]] = {}
    total_rows = charged = unusual_elements = 0
    allowed = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"}
    if not parts:
        raise ValueError("No map parts were produced")
    for bin_value in range(int(MASS_MIN), int(MASS_MAX), BIN_WIDTH):
        started = time.monotonic()
        path = config.db_dir / "structures" / f"mass_{bin_value:04d}.parquet"
        rows = reduce_bin(parts, bin_value, path)
        if not rows:
            continue
        df_bin = pl.read_parquet(
            path,
            columns=[
                "sources",
                "charge",
                "formula",
                "lsid",
                "morgan_on_bits",
            ],
        )
        total_rows += rows
        charged += df_bin.filter(pl.col("charge") != 0).height
        # Count distinct formulae once per bin, rather than reparsing all SMILES.
        formula_counts = df_bin.group_by("formula").len()
        unusual_elements += sum(
            count
            for formula, count in formula_counts.iter_rows()
            if set(re.findall(r"[A-Z][a-z]?", formula)) - allowed
        )
        df_combinations = df_bin.group_by("sources").agg(
            pl.len().alias("rows"),
            pl.col("lsid").is_not_null().sum().alias("with_lsid"),
        )
        for mask, count, with_lsid in df_combinations.iter_rows():
            combination = combinations.setdefault(mask, {"rows": 0, "with_lsid": 0})
            combination["rows"] += count
            combination["with_lsid"] += with_lsid
        for source, name in enumerate(SOURCE_NAMES):
            df_source = df_bin.filter((pl.col("sources") & (1 << source)) != 0)
            source_rows[name] += df_source.height
            values = (
                df_source.get_column("morgan_on_bits")
                .explode(empty_as_null=True)
                .drop_nulls()
                .to_numpy()
            )
            if len(values):
                bit_counts[name] += np.bincount(values.astype(np.int64), minlength=4096)
        LOGGER.info(
            "Reduce mass_%04d rows=%s elapsed_s=%.2f",
            bin_value,
            rows,
            time.monotonic() - started,
        )
    if total_rows == 0:
        raise ValueError(
            "No structures survived; refusing to mark an empty DB complete"
        )
    count_arrays: dict[str, Any] = {
        **bit_counts,
        **{
            f"{name}_rows": np.array(source_rows[name], dtype=np.int64)
            for name in SOURCE_NAMES
        },
    }
    np.savez_compressed(config.db_dir / "bit_counts.npz", **count_arrays)
    summary = {
        "rows": total_rows,
        "charged_rows": charged,
        "non_chnops_halogen_rows": unusual_elements,
        "source_rows": dict(source_rows),
        "source_combinations": {
            str(mask): {**values, "lsid_fraction": values["with_lsid"] / values["rows"]}
            for mask, values in sorted(combinations.items())
        },
    }
    LOGGER.info("Structures: %s", summary)
    return total_rows, summary


def test_neutral_masses(path: Path) -> list[float]:
    """Read query masses without reading labels or molecular structures.

    Args:
        path: Competition test parquet.

    Returns:
        Median neutral mass per molecule.
    """
    df_test = pl.read_parquet(path, columns=["molecule_id", "precursor_mz", "adduct"])
    unknown = set(df_test.get_column("adduct").unique()) - ADDUCT_SHIFT.keys()
    if unknown:
        raise ValueError(f"Unsupported test adducts: {unknown}")
    if df_test.null_count().sum_horizontal().item() != 0:
        raise ValueError("Test query metadata contains null values")
    df_masses = (
        df_test.with_columns(
            (
                pl.col("precursor_mz") - pl.col("adduct").replace_strict(ADDUCT_SHIFT)
            ).alias("neutral_mass")
        )
        .group_by("molecule_id")
        .agg(pl.col("neutral_mass").median())
        .sort("molecule_id")
    )
    masses = df_masses.get_column("neutral_mass").to_list()
    if not masses or any(not math.isfinite(mass) or mass <= 0 for mass in masses):
        raise ValueError("Test has no valid query masses")
    return masses


def report_windows(config: Config, test_path: Path, main_tier: TierSpec) -> None:
    """Log candidate-count aggregates and the known raw tier loading check.

    Args:
        config: Completed output path.
        test_path: Unlabeled test metadata location.
        main_tier: Full main array used for an input-alignment audit.
    """
    masses = test_neutral_masses(test_path)
    counts: dict[str, list[int]] = {
        name: []
        for name in (
            "train",
            "train+coconut",
            "train+coconut+np_table",
            "all",
        )
    }
    # Compute each source union before ikey deduplication: a nearby charge state
    # from another source must not hide the union's only matching row.
    for index, mass in enumerate(masses):
        delta = mass * 10e-6
        low, high = mass - delta, mass + delta
        files = [
            config.db_dir / "structures" / f"mass_{value:04d}.parquet"
            for value in range(
                math.floor(low / BIN_WIDTH) * BIN_WIDTH,
                math.floor(high / BIN_WIDTH) * BIN_WIDTH + BIN_WIDTH,
                BIN_WIDTH,
            )
        ]
        files = [path for path in files if path.is_file()]
        df_window = (
            (
                pl.scan_parquet(files)
                .filter(pl.col("mass").is_between(low, high))
                .select("ikey", "sources")
                .collect()
            )
            if files
            else None
        )
        for (label, values), mask in zip(counts.items(), (1, 3, 7, 15), strict=True):
            count = (
                (
                    df_window.filter((pl.col("sources") & mask) != 0)
                    .get_column("ikey")
                    .n_unique()
                )
                if df_window is not None
                else 0
            )
            values.append(count)
        if (index + 1) % 50 == 0:
            LOGGER.info("Candidate count report: %s/%s queries", index + 1, len(masses))
    for label, values in counts.items():
        LOGGER.info(
            "Candidate windows %s: molecules=%s median=%.1f p90=%.1f max=%s",
            label,
            len(values),
            float(np.median(values)),
            float(np.quantile(values, 0.9)),
            max(values),
        )
    if sha256_file(test_path) == KNOWN_TEST_HASH:
        raw_mass = np.load(main_tier.paths["mass"], mmap_mode="r", allow_pickle=False)
        sizes = [
            int(
                np.searchsorted(raw_mass, mass * (1 + 10e-6), side="right")
                - np.searchsorted(raw_mass, mass * (1 - 10e-6), side="left")
            )
            for mass in masses
        ]
        total, median = sum(sizes), float(np.median(sizes))
        LOGGER.info(
            "Raw PubChem audit: molecules=%s total=%s median=%.1f",
            len(masses),
            total,
            median,
        )
        # The two reference counts are those of DB v1; a difference is only logged.
        if (
            len(masses) != 400
            or abs(total / 5_517_627 - 1) > 0.01
            or abs(median / 12_801.5 - 1) > 0.01
        ):
            LOGGER.warning(
                "Raw PubChem window counts differ from the design by over 1%%"
            )


def validate_config(config: Config) -> None:
    """Reject incompatible modes, unsafe paths, and accidental output overwrites.

    Args:
        config: Requested build configuration.
    """
    if config.mode not in {"map", "reduce"}:
        raise ValueError("mode must be map or reduce")
    if not 0 <= config.shard_index < config.shard_count:
        raise ValueError("Require 0 <= shard_index < shard_count")
    if (
        min(
            config.batch_size,
            config.n_workers,
            config.batch_timeout_s,
            config.key_check_every,
        )
        <= 0
    ):
        raise ValueError(
            "Batch, worker, timeout, and key-check settings must be positive"
        )
    if config.map_time_limit_s < 0:
        raise ValueError("map_time_limit_s must be nonnegative")
    if config.max_tier_rows is not None and config.max_tier_rows <= 0:
        raise ValueError("max_tier_rows must be positive or None")
    tier_names = tuple(config.tier_names)  # The main tier is always required.
    if (
        "main" not in tier_names
        or len(set(tier_names)) != len(tier_names)
        or not set(tier_names) <= {"main", "delta", "growth"}
    ):
        raise ValueError("tier_names must hold 'main' and only delta or growth")
    roots = [
        config.work_dir.resolve(),
        config.map_dir.resolve(),
        config.db_dir.resolve(),
    ]
    input_root = config.input_root.resolve()
    for index, root in enumerate(roots):
        if root == input_root or input_root in root.parents:
            raise ValueError("Build directories must not be under input_root")
        if any(
            root == other or root in other.parents or other in root.parents
            for other in roots[index + 1 :]
        ):
            raise ValueError(
                "work_dir, map_dir, and db_dir must be separate, non-nested directories"
            )
        for path in (config.competition_dir, config.prior_dir, config.knowledge_dir):
            resolved = path.resolve()
            if resolved == root or resolved in root.parents or root in resolved.parents:
                raise ValueError(
                    f"Input and build directories must not overlap: {path}"
                )
    outputs = (
        (config.work_dir, config.map_dir) if config.mode == "map" else (config.db_dir,)
    )
    for path in outputs:
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(
                f"Build directory is not empty: {path}. Use a fresh path."
            )


def log_input_listing() -> None:
    """Show the mounted dataset layout when an input check fails."""
    root = Path("/kaggle/input")
    if root.exists():
        entries = sorted(str(path) for path in root.glob("*"))
        for parent in sorted(root.glob("*")):
            if parent.is_dir():
                entries.extend(str(path) for path in sorted(parent.glob("*"))[:30])
                for child in sorted(parent.glob("*"))[:10]:
                    if child.is_dir():
                        entries.extend(
                            str(path) for path in sorted(child.glob("*"))[:30]
                        )
        LOGGER.error("Mounted inputs (limited listing): %s", entries)
    else:
        LOGGER.error("/kaggle/input does not exist; check the explicit Config paths")


def input_manifest(
    files: dict[str, Path],
    tiers: list[TierSpec],
    config: Config,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Describe the original sources without copying their large input arrays.

    Args:
        files: Named small-source paths.
        tiers: Validated PubChem tiers.
        config: Source URLs recorded for the prior and knowledge inputs.

    Returns:
        Input file metadata and independently aligned tier metadata.
    """
    urls = {
        "train": "https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra",
        "test": "https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra",
        "pool": config.prior_url,
        "knowledge": config.knowledge_url,
    }
    inputs = {
        name: {
            **file_info(
                path,
                pq.ParquetFile(path).metadata.num_rows
                if path.suffix == ".parquet"
                else None,
            ),
            "url": urls[name],
        }
        for name, path in files.items()
    }
    inputs["pool"]["rows"] = (
        pl.scan_csv(files["pool"]).select(pl.len()).collect().item()
    )
    tier_info = {
        tier.name: {
            "rows": tier.n_rows,
            "url": urls["pool"],
            "arrays": {
                key: file_info(
                    path, len(np.load(path, mmap_mode="r", allow_pickle=False))
                )
                for key, path in tier.paths.items()
            },
        }
        for tier in tiers
    }
    return inputs, tier_info


def aggregate_parts(
    entries: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Sum every unique completed part exactly once.

    Args:
        entries: Part metadata selected after resolving duplicate input paths.

    Returns:
        Per-source row counts and the independent PubChem key-audit totals.
    """
    totals: dict[str, Counter[str]] = {name: Counter() for name in SOURCE_NAMES}
    checks = {"checked": 0, "mismatch": 0, "computed": 0}
    for entry in entries.values():
        source = entry.get("source")
        if not isinstance(source, int) or source not in range(4):
            raise ValueError("Map part has an invalid source")
        totals[SOURCE_NAMES[source]].update(entry["counts"])
        for name in checks:
            checks[name] += entry.get("key_checks", {}).get(name, 0)
    return (
        {
            name: {"read": sum(counts.values()), **dict(counts)}
            for name, counts in totals.items()
        },
        checks,
    )


def main(config: Config) -> None:
    """Run one resumable Map shard or validate and reduce all attached parts.

    Args:
        config: Explicit input, output, shard, and execution settings.
    """
    started = time.monotonic()
    validate_config(config)
    output = config.map_dir if config.mode == "map" else config.db_dir
    output.mkdir(parents=True, exist_ok=True)
    log_dir = output / "logs"
    log_dir.mkdir()
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    LOGGER.setLevel(logging.INFO)
    for handler in LOGGER.handlers[:]:
        handler.close()
        LOGGER.removeHandler(handler)
    LOGGER.propagate = False
    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_dir / f"{timestamp}.log", encoding="utf-8"),
    ):
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOGGER.addHandler(handler)
    manifest: dict[str, Any] = {
        "kind": config.mode,
        "db_version": config.db_version,
        "status": "running",
        "started_at": utc_now(),
        "config": asdict(config),
        "versions": {
            "python": sys.version,
            "rdkit": rdkit.__version__,
            "polars": pl.__version__,
            "pyarrow": pa.__version__,
            "numpy": np.__version__,
        },
        "script_sha256": sha256_file(Path(__file__)),
        "source_bits": {name: 1 << source for source, name in enumerate(SOURCE_NAMES)},
    }
    if config.mode == "map":
        manifest.update(
            settings={
                name: getattr(config, name)
                for name in (
                    "batch_size",
                    "max_tier_rows",
                    "shard_index",
                    "shard_count",
                    "map_time_limit_s",
                )
            },
            parts={},
            small_jobs_total=None,
            remaining_parts=None,
        )
    manifest_path = output / (
        "map_manifest.json" if config.mode == "map" else "manifest.json"
    )
    write_manifest(manifest_path, manifest)
    try:
        if rdkit.__version__ != "2026.03.3" or pl.__version__ != "1.44.2":
            raise RuntimeError("RDKit 2026.03.3 and polars 1.44.2 are required")
        LOGGER.info("Build settings: %s", asdict(config))
        try:
            files, tiers = inspect_inputs(config)
            test_neutral_masses(files["test"])
            manifest["inputs"], manifest["tiers"] = input_manifest(files, tiers, config)
            inventory = read_map_inputs(
                config, tiers, for_reduce=config.mode == "reduce"
            )
        except (FileNotFoundError, ValueError):
            log_input_listing()
            raise
        main_tier = next(tier for tier in tiers if tier.name == "main")
        if config.mode == "map":
            config.work_dir.mkdir(parents=True, exist_ok=True)
            done = set(inventory.parts)
            small_done = sum(name.startswith("part-small-") for name in done)
            need_small = config.shard_index == 0 and (
                inventory.small_jobs_total is None
                or small_done < inventory.small_jobs_total
            )
            coconut_zip = coconut_member = None
            if need_small:
                coconut_zip, coconut_member = prepare_coconut(config)
                coconut_sha = sha256_file(coconut_zip)
                for _, previous in inventory.manifests:
                    old_sha = (
                        previous.get("inputs", {}).get("coconut", {}).get("sha256")
                    )
                    if old_sha is not None and old_sha != coconut_sha:
                        raise ValueError(
                            "COCONUT sha256 differs from attached Map inputs"
                        )
                manifest["inputs"]["coconut"] = {
                    **file_info(coconut_zip),
                    "url": config.coconut_url,
                    "sha256": coconut_sha,
                    "csv_member": coconut_member,
                    "acquired_at": utc_now(),
                    "local_archive": config.coconut_zip is not None,
                }
            write_manifest(manifest_path, manifest)
            stopped = map_inputs(
                iter_jobs(
                    config, files, tiers, coconut_zip, coconut_member, done, manifest
                ),
                config,
                manifest,
                started,
            )
            manifest["map_counts"], manifest["key_checks"] = aggregate_parts(
                manifest["parts"]
            )
            manifest["status"] = "partial" if stopped else "complete"
            owned_tier_names = {
                job.part_path.name for job in iter_tier_jobs(config, tiers, set())
            }
            skipped = len(owned_tier_names & done) + (
                small_done if config.shard_index == 0 else 0
            )
            LOGGER.info(
                "Map finished: status=%s done=%s skipped=%s remaining=%s",
                manifest["status"],
                len(manifest["parts"]),
                skipped,
                manifest["remaining_parts"],
            )
        else:
            for _, previous in inventory.manifests:
                coconut = previous.get("inputs", {}).get("coconut")
                if coconut is not None:
                    manifest["inputs"]["coconut"] = coconut
                    break
            manifest["map_counts"], manifest["key_checks"] = aggregate_parts(
                inventory.entries
            )
            manifest["is_partial"] = (
                config.max_tier_rows is not None
                and config.max_tier_rows < main_tier.n_rows
            )
            manifest["map_runs"] = [
                {
                    "path": str(path),
                    "status": previous.get("status"),
                    "shard_index": previous["settings"]["shard_index"],
                    "shard_count": previous["settings"]["shard_count"],
                    "script_sha256": previous.get("script_sha256"),
                    "elapsed_s": previous.get("elapsed_s"),
                    "parts": len(previous.get("parts", {})),
                }
                for path, previous in inventory.manifests
            ]
            checks = manifest["key_checks"]
            LOGGER.info("PubChem key_checks: %s", checks)
            if checks["checked"] and checks["mismatch"] / checks["checked"] > 0.001:
                LOGGER.warning("PubChem key mismatch rate exceeds 0.1%%")
            write_manifest(manifest_path, manifest)
            parts = [inventory.parts[name] for name in sorted(inventory.parts)]
            _, manifest["structures"] = reduce_all(config, parts)
            report_windows(config, files["test"], main_tier)
            manifest["output_files"] = [
                file_info(path, pq.ParquetFile(path).metadata.num_rows)
                for path in sorted((config.db_dir / "structures").glob("*.parquet"))
            ]
            manifest["status"] = "complete"
            LOGGER.info(
                "Build complete: partial=%s rows=%s elapsed_s=%.2f",
                manifest["is_partial"],
                manifest["structures"]["rows"],
                time.monotonic() - started,
            )
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        LOGGER.exception("DB build failed; completed Map parts remain reusable")
        raise
    finally:
        manifest["finished_at"] = utc_now()
        manifest["elapsed_s"] = time.monotonic() - started
        write_manifest(manifest_path, manifest)


if __name__ == "__main__":
    main(Config())

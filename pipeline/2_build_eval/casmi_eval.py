"""Build and reuse the CASMI evaluation foundation.

Run this standalone file on Kaggle to prepare deterministic evaluation tables
from train.parquet. Import it from experiments to mask unavailable information,
score predictions, and write review-only reports. Importing does not install
packages, change environment variables, configure logging, or create files.
See docs/evaluation.md for the design and pipeline/README.md for instructions.
"""

from __future__ import annotations

# ruff: noqa: E402
import subprocess
import sys


def ensure_dependencies() -> None:
    """Install the versions shared by the competition and the DB builder."""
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

import contextlib
import hashlib
import io
import json
import logging
import math
import multiprocessing
import shutil
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import rdkit
from rdkit import Chem, DataStructs, RDConfig, RDLogger, rdBase
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

LOGGER = logging.getLogger("casmi_eval")
_ENUMERATOR: Any = None
TEST_COLUMNS = [
    "molecule_id",
    "spectrum_id",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "base_peak_intensity",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "collision_energy_orig",
    "collision_energy_ev",
    "collision_energy_orig_units",
]
QTOF_PATTERN = r"q-?tof|^tof|esi-tof"
MASS_RANGE = (157.0, 1159.0)
MASS_MIN, MASS_MAX, BIN_WIDTH = 100.0, 1300.0, 5
REVIEW_SIZE = {"A": 125, "B": 400, "T": 400, "S": 200}
EXPECTED = {
    "key_map_rows": 277_566,
    "structures_rows": 274_195,
    "public_keys": 93_543,
    "np_positive_keys": 40_990,
    "T_candidates": 11_314,
    "T_dissimilar": 3_844,
    "S_candidates": 7_797,
    "S_candidate_scaffolds": 4_362,
    "S_selected_scaffolds": 574,
    "s1_refs_rows": 3_433,
    "panels": {"A": 250, "B": 1875, "T": 2000, "S": 1000},
    "query_rows": {"A": 1183, "B": 8318, "T": 7079, "S": 6390},
    "renormalized_rows": {"A": 0, "B": 0, "T": 420, "S": 210},
    "roles": {"fit": 265866, "val": 2686, "held_out": 518, "eval": 5125},
    "checks": {
        "mass_A": 0.3977,
        "mass_B": 0.1182,
        "mass_T": 0.4714,
        "mass_S": 0.5132,
        "reference_A_submit": 0.9390,
        "reference_A_S1": 0.7008,
    },
}


@dataclass
class Config:
    """All settings; edit these values before running a Kaggle script."""

    version: str = "eval_v1"
    train_path: Path = Path(
        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet"
    )
    out_dir: Path = Path("/kaggle/working/eval_v1")
    n_workers: int = 4
    batch_timeout_s: int = 3600
    check_expected: bool = True


def salted_hash(salt: str, value: object) -> str:
    """Return the fixed selection hash.

    Args:
        salt: Selection purpose, a fixed name for each random choice.
        value: Official key, row index, or scaffold to order.

    Returns:
        The hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(f"casmi-eval-v1:{salt}:{value}".encode()).hexdigest()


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


@lru_cache(maxsize=262_144)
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


BUILD_DIAGNOSTICS: dict[str, Any] = {}

_NP_MODEL: Any = None

_NP_SCORER: Any = None


def init_worker() -> None:
    """Initialize chemistry resources inside the process doing the work."""
    global _NP_MODEL, _NP_SCORER
    RDLogger.DisableLog("rdApp.*")
    if _NP_MODEL is None:
        model_dir = str(Path(RDConfig.RDContribDir) / "NP_Score")
        if model_dir not in sys.path:
            sys.path.insert(0, model_dir)
        import npscorer

        _NP_SCORER = npscorer
        # The bundled loader writes progress directly to stderr in each worker.
        with contextlib.redirect_stderr(io.StringIO()):
            _NP_MODEL = npscorer.readNPModel()


def _key_map_batch(smiles_batch: list[str]) -> list[dict[str, Any]]:
    """Compute identities and descriptors for one batch of unique SMILES.

    Args:
        smiles_batch: Unique input structures in their deterministic order.

    Returns:
        One descriptor dictionary per input structure.

    Raises:
        ValueError: A structure cannot be parsed or assigned an InChI key.
    """
    if _NP_MODEL is None:
        init_worker()
    rows = []
    for smiles in smiles_batch:
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            raise ValueError("A train SMILES could not be parsed")
        key = official_key(smiles)
        ikey = MolToInchiKey(mol)
        if not key or not ikey:
            raise ValueError("A train SMILES has no usable identity key")
        rows.append(
            {
                "normalized_smiles": smiles,
                "key": key,
                "ikey": ikey[:14],
                "mass": Descriptors.ExactMolWt(mol),
                "formula": rdMolDescriptors.CalcMolFormula(mol),
                "np_score": _NP_SCORER.scoreMol(mol, _NP_MODEL),
                "scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
            }
        )
    return rows


def _stop_key_workers(executor: ProcessPoolExecutor) -> None:
    """Terminate only this executor's workers after a failure or timeout.

    Args:
        executor: The owned executor whose work must stop.
    """
    processes = list((getattr(executor, "_processes", None) or {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
    executor.shutdown(wait=False, cancel_futures=True)


def build_key_map(train_path: Path, config: Config) -> pl.DataFrame:
    """Compute the official-key mapping in bounded chemistry batches.

    Args:
        train_path: Competition training parquet.
        config: Worker count and batch timeout.

    Returns:
        Unique SMILES and descriptors sorted by normalized_smiles.
    """
    smiles_values = (
        pl.scan_parquet(train_path)
        .select("normalized_smiles")
        .unique()
        .sort("normalized_smiles")
        .collect()
        .get_column("normalized_smiles")
        .to_list()
    )
    batches = [
        smiles_values[start : start + 2000]
        for start in range(0, len(smiles_values), 2000)
    ]
    rows: list[dict[str, Any]] = []
    started = time.monotonic()
    if config.n_workers == 1:
        init_worker()
        for batch in batches:
            rows.extend(_key_map_batch(batch))
    else:
        executor = ProcessPoolExecutor(
            max_workers=config.n_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
        )
        try:
            futures = [executor.submit(_key_map_batch, batch) for batch in batches]
            for completed, future in enumerate(
                as_completed(futures, timeout=config.batch_timeout_s), start=1
            ):
                rows.extend(future.result())
                if completed % 10 == 0 or completed == len(futures):
                    LOGGER.info(
                        "Identity batches complete: %s/%s", completed, len(futures)
                    )
        except BaseException:
            _stop_key_workers(executor)
            raise
        else:
            executor.shutdown(wait=True)
    schema = {
        "normalized_smiles": pl.String,
        "key": pl.String,
        "ikey": pl.String,
        "mass": pl.Float64,
        "formula": pl.String,
        "np_score": pl.Float64,
        "scaffold": pl.String,
    }
    df_key_map = pl.DataFrame(rows, schema=schema).sort("normalized_smiles")
    LOGGER.info(
        "Identity mapping complete: rows=%s elapsed_s=%.2f",
        df_key_map.height,
        time.monotonic() - started,
    )
    return df_key_map


def mark_rows(train_path: Path, key_map: pl.DataFrame) -> pl.DataFrame:
    """Read training metadata and mark eligible queries without loading peaks.

    Args:
        train_path: Training parquet in its original row order.
        key_map: Unique SMILES-to-official-key table.

    Returns:
        Metadata with row_idx, key, the peak minimum, and eligibility flags.
    """
    query = pl.scan_parquet(train_path).with_row_index("row_idx")
    columns = [
        name
        for name in query.collect_schema().names()
        if name not in {"ms2_mzs", "ms2_normalized_intensities"}
    ]
    df_rows = (
        query.select(*columns, pl.col("ms2_mzs").list.min().alias("min_peak_mz"))
        .with_columns(
            (~pl.col("ingest_lib").str.starts_with("enveda-"))
            .fill_null(False)
            .alias("is_public"),
            pl.col("adduct").is_in(list(ADDUCT_SHIFT)).fill_null(False).alias("is_a10"),
            (pl.col("precursor_error_ppm").abs() <= 10)
            .fill_null(False)
            .alias("ppm_ok"),
            pl.col("instrument_type")
            .str.to_lowercase()
            .str.contains(QTOF_PATTERN)
            .fill_null(False)
            .alias("is_qtof"),
            (pl.col("base_peak_intensity") >= 1000).fill_null(False).alias("bp_ok"),
            (pl.col("min_peak_mz") <= pl.col("precursor_mz") + 2)
            .fill_null(False)
            .alias("has_peak"),
        )
        .with_columns(
            (pl.col("ingest_lib") == "enveda-np-examples")
            .fill_null(False)
            .alias("query_a"),
            (
                (pl.col("ingest_lib") == "enveda-180")
                & pl.col("is_a10")
                & pl.col("bp_ok")
                & pl.col("ppm_ok")
                & pl.col("has_peak")
            )
            .fill_null(False)
            .alias("query_b"),
            (
                pl.col("is_public")
                & pl.col("is_qtof")
                & pl.col("is_a10")
                & pl.col("ppm_ok")
                & pl.col("has_peak")
            ).alias("query_ts"),
        )
        .join(
            key_map.lazy().select("normalized_smiles", "key"),
            on="normalized_smiles",
            how="left",
            validate="m:1",
        )
        .sort("row_idx")
        .collect()
    )
    if df_rows.get_column("key").null_count():
        raise ValueError("Training metadata has rows missing from key_map")
    return df_rows


def build_structures(df_rows: pl.DataFrame, key_map: pl.DataFrame) -> pl.DataFrame:
    """Aggregate official identities and choose their lexical representatives.

    Args:
        df_rows: Marked training metadata.
        key_map: Per-SMILES chemistry descriptors.

    Returns:
        One key-sorted row per official identity; nn_public is initially null.
    """
    df_representatives = (
        key_map.sort("normalized_smiles")
        .unique("key", keep="first", maintain_order=True)
        .select(
            "key",
            pl.col("normalized_smiles").alias("smiles"),
            "mass",
            "formula",
            "np_score",
            "scaffold",
        )
    )
    df_counts = df_rows.group_by("key").agg(
        pl.col("ingest_lib")
        .filter(pl.col("is_public"))
        .n_unique()
        .alias("public_libs"),
        (pl.col("is_public") & pl.col("is_a10")).sum().alias("public_refs"),
        (pl.col("ingest_lib") == "enveda-180").any().alias("in_enveda180"),
        (pl.col("ingest_lib") == "enveda-np-examples").any().alias("in_np250"),
        pl.col("query_b").any().alias("has_query_b"),
        pl.col("query_ts").any().alias("has_query_ts"),
    )
    return (
        df_representatives.join(df_counts, on="key", how="left", validate="1:1")
        .with_columns(pl.lit(None, dtype=pl.Float64).alias("nn_public"))
        .sort("key")
    )


def _fill_nn_public(
    df_structures: pl.DataFrame,
    keys: list[str],
    cache: dict[str, float],
    public_keys: list[str],
    public_fingerprints: list[Any],
    generator: Any,
) -> None:
    """Compute nearest public similarity, excluding the query's own identity.

    Args:
        df_structures: Key-sorted structures and representative SMILES.
        keys: Requested official identities.
        cache: Mutable identity-to-similarity result mapping.
        public_keys: Public identities aligned with public_fingerprints.
        public_fingerprints: Precomputed Morgan radius-two 2048-bit vectors.
        generator: Shared Morgan fingerprint generator.
    """
    public_indices = {key: index for index, key in enumerate(public_keys)}
    missing = sorted(set(keys) - cache.keys())
    df_queries = df_structures.filter(pl.col("key").is_in(missing)).select(
        "key", "smiles"
    )
    for number, (key, smiles) in enumerate(df_queries.iter_rows(), start=1):
        own_index = public_indices.get(key)
        fingerprint = (
            public_fingerprints[own_index]
            if own_index is not None
            else generator.GetFingerprint(Chem.MolFromSmiles(smiles))
        )
        similarities = DataStructs.BulkTanimotoSimilarity(
            fingerprint, public_fingerprints
        )
        if own_index is not None:
            similarities[own_index] = 0.0
        cache[key] = max(similarities, default=0.0)
        if number % 1000 == 0 or number == df_queries.height:
            LOGGER.info(
                "Nearest-public similarities complete: %s/%s", number, df_queries.height
            )


def select_panels(df_structures: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Select disjoint A, B, T, and scaffold-held-out S panels by fixed hashes.

    Args:
        df_structures: Official-key structures with query-eligibility flags.

    Returns:
        Structures with required nearest-public values, and key-sorted panels.
    """
    BUILD_DIAGNOSTICS.clear()
    selected: dict[str, list[str]] = {}
    selected["A"] = df_structures.filter(pl.col("in_np250")).get_column("key").to_list()
    selected["B"] = (
        df_structures.filter(
            pl.col("has_query_b") & (pl.col("np_score") > 0) & ~pl.col("in_np250")
        )
        .get_column("key")
        .to_list()
    )
    used = set(selected["A"]) | set(selected["B"])
    within_mass = pl.col("mass").is_between(*MASS_RANGE)
    df_t = df_structures.filter(
        (pl.col("public_libs") == 1)
        & (pl.col("np_score") > 0)
        & ~pl.col("in_enveda180")
        & ~pl.col("in_np250")
        & pl.col("has_query_ts")
        & within_mass
    )
    BUILD_DIAGNOSTICS["T_candidates"] = df_t.height
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    df_public = df_structures.filter(pl.col("public_libs") > 0).sort("key")
    public_keys = df_public.get_column("key").to_list()
    public_fingerprints = [
        generator.GetFingerprint(Chem.MolFromSmiles(smiles))
        for smiles in df_public.get_column("smiles")
    ]
    nn_cache: dict[str, float] = {}
    _fill_nn_public(
        df_structures,
        df_t.get_column("key").to_list(),
        nn_cache,
        public_keys,
        public_fingerprints,
        generator,
    )
    t_eligible = [key for key in df_t.get_column("key") if nn_cache[key] < 0.85]
    BUILD_DIAGNOSTICS["T_dissimilar"] = len(t_eligible)
    selected["T"] = sorted(t_eligible, key=lambda key: salted_hash("T", key))[:2000]
    used.update(selected["T"])
    df_scaffold_sizes = (
        df_structures.group_by("scaffold").len().rename({"len": "scaffold_size"})
    )
    df_s = (
        df_structures.filter(
            (pl.col("np_score") > 0)
            & pl.col("has_query_ts")
            & (pl.col("scaffold") != "")
            & within_mass
            & ~pl.col("key").is_in(list(used))
        )
        .join(df_scaffold_sizes, on="scaffold", how="left", validate="m:1")
        .filter(pl.col("scaffold_size") <= 50)
    )
    BUILD_DIAGNOSTICS["S_candidates"] = df_s.height
    BUILD_DIAGNOSTICS["S_candidate_scaffolds"] = df_s.get_column("scaffold").n_unique()
    candidates_by_scaffold = {
        scaffold: group.get_column("key").to_list()
        for (scaffold,), group in df_s.partition_by("scaffold", as_dict=True).items()
    }
    selected["S"] = []
    n_scaffolds = 0
    for scaffold in sorted(
        candidates_by_scaffold, key=lambda value: salted_hash("S", value)
    ):
        selected["S"].extend(candidates_by_scaffold[scaffold])
        n_scaffolds += 1
        if len(selected["S"]) >= 1000:
            break
    BUILD_DIAGNOSTICS["S_selected_scaffolds"] = n_scaffolds
    remaining_nn = selected["A"] + selected["B"] + selected["S"]
    _fill_nn_public(
        df_structures,
        remaining_nn,
        nn_cache,
        public_keys,
        public_fingerprints,
        generator,
    )
    df_structures = df_structures.with_columns(
        pl.col("key")
        .replace_strict(nn_cache, default=None, return_dtype=pl.Float64)
        .alias("nn_public")
    ).sort("key")
    rows: list[dict[str, Any]] = []
    for panel, keys in selected.items():
        review = set(
            sorted(keys, key=lambda key: salted_hash(f"review_{panel}", key))[
                : REVIEW_SIZE[panel]
            ]
        )
        rows.extend(
            {
                "key": key,
                "panel": panel,
                "subset": "review" if key in review else "lock",
                "scaffold_in_fit": False,
            }
            for key in keys
        )
    df_panels = pl.DataFrame(
        rows,
        schema={
            "key": pl.String,
            "panel": pl.String,
            "subset": pl.String,
            "scaffold_in_fit": pl.Boolean,
        },
    ).sort("key")
    if df_panels.get_column("key").n_unique() != df_panels.height:
        raise ValueError("Panel identities overlap")
    BUILD_DIAGNOSTICS["public_keys"] = df_public.height
    BUILD_DIAGNOSTICS["public_np_positive_keys"] = df_public.filter(
        pl.col("np_score") > 0
    ).height
    BUILD_DIAGNOSTICS["global_np_positive_keys"] = df_structures.filter(
        pl.col("np_score") > 0
    ).height
    return df_structures, df_panels


def build_splits(structures: pl.DataFrame, panels: pl.DataFrame) -> pl.DataFrame:
    """Assign eval, held_out, val, then fit roles without using outcomes.

    Args:
        structures: All official identities and their scaffolds.
        panels: Selected disjoint evaluation identities.

    Returns:
        All official identities with exactly one role, sorted by key.
    """
    eval_keys = set(panels.get_column("key"))
    s_keys = panels.filter(pl.col("panel") == "S").get_column("key")
    s_scaffolds = set(
        structures.filter(pl.col("key").is_in(s_keys.implode())).get_column("scaffold")
    )
    held_keys = set(
        structures.filter(
            ~pl.col("key").is_in(list(eval_keys))
            & pl.col("scaffold").is_in(list(s_scaffolds))
        ).get_column("key")
    )
    remaining = set(structures.get_column("key")) - eval_keys - held_keys
    val_count = round(len(remaining) * 0.01)
    val_keys = set(
        sorted(remaining, key=lambda key: salted_hash("val", key))[:val_count]
    )
    rows = [
        {
            "key": key,
            "role": (
                "eval"
                if key in eval_keys
                else "held_out"
                if key in held_keys
                else "val"
                if key in val_keys
                else "fit"
            ),
        }
        for key in structures.get_column("key")
    ]
    return pl.DataFrame(rows, schema={"key": pl.String, "role": pl.String}).sort("key")


def attach_scaffold_in_fit(
    structures: pl.DataFrame,
    panels: pl.DataFrame,
    splits: pl.DataFrame,
) -> pl.DataFrame:
    """Attach whether each panel's nonempty scaffold occurs in fit.

    Args:
        structures: All identity-to-scaffold assignments.
        panels: Panel metadata awaiting the scaffold flag.
        splits: Final learning roles.

    Returns:
        Key-sorted panels with their scaffold_in_fit flag updated.
    """
    fit_scaffolds = (
        structures.join(
            splits.filter(pl.col("role") == "fit").select("key"), on="key", how="semi"
        )
        .filter(pl.col("scaffold") != "")
        .get_column("scaffold")
        .unique()
    )
    return (
        panels.drop("scaffold_in_fit")
        .join(
            structures.select("key", "scaffold"), on="key", how="left", validate="1:1"
        )
        .with_columns(
            pl.col("scaffold").is_in(fit_scaffolds.implode()).alias("scaffold_in_fit")
        )
        .drop("scaffold")
        .sort("key")
    )


def make_test_like(
    df_rows: pl.DataFrame,
    panel: str,
    df_panel: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Anonymize selected query spectra, trim peaks, and return separate truth.

    Args:
        df_rows: Eligible query rows with row_idx, key, and actual peak arrays.
        panel: One of A, B, T, or S.
        df_panel: Selected keys and subset, smiles, mass, and formula metadata.

    Returns:
        Anonymous spectra in TEST_COLUMNS order and molecule-sorted truth.

    Raises:
        ValueError: A selected spectrum has malformed or empty usable peaks.
    """
    if panel not in REVIEW_SIZE:
        raise ValueError("Unknown evaluation panel")
    df_selected = (
        df_rows.join(df_panel.select("key"), on="key", how="semi")
        .with_columns(
            pl.col("row_idx")
            .map_elements(
                lambda value: salted_hash("spec", value), return_dtype=pl.String
            )
            .alias("_spec_hash")
        )
        .sort(["key", "_spec_hash", "row_idx"])
        .group_by("key", maintain_order=True)
        .head(16)
        .drop("_spec_hash")
    )
    mz_values: list[list[float]] = []
    intensity_values: list[list[float]] = []
    renormalized = 0
    for precursor, mzs, intensities in df_selected.select(
        "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"
    ).iter_rows():
        if mzs is None or intensities is None or len(mzs) != len(intensities):
            raise ValueError("Selected query has malformed peak arrays")
        kept = [
            (mz, intensity)
            for mz, intensity in zip(mzs, intensities, strict=True)
            if mz <= precursor + 2
        ]
        if not kept:
            raise ValueError("Selected query has no peak below the precursor cutoff")
        max_intensity = max(intensity for _, intensity in kept)
        if not np.isfinite(max_intensity) or max_intensity <= 0:
            raise ValueError("Selected query has no positive finite peak maximum")
        renormalized += max_intensity != 1.0
        mz_values.append([mz for mz, _ in kept])
        intensity_values.append([intensity / max_intensity for _, intensity in kept])
    BUILD_DIAGNOSTICS.setdefault("renormalized_rows", {})[panel] = renormalized
    df_test_like = (
        df_selected.with_columns(
            pl.Series("ms2_mzs", mz_values, dtype=df_rows.schema["ms2_mzs"]),
            pl.Series(
                "ms2_normalized_intensities",
                intensity_values,
                dtype=df_rows.schema["ms2_normalized_intensities"],
            ),
            pl.col("key")
            .map_elements(
                lambda key: "m_" + salted_hash("mol", key)[:12], return_dtype=pl.String
            )
            .alias("molecule_id"),
            pl.col("row_idx")
            .map_elements(
                lambda row_idx: "s_" + salted_hash("sid", row_idx)[:16],
                return_dtype=pl.String,
            )
            .alias("spectrum_id"),
        )
        .select(TEST_COLUMNS)
        .sort("spectrum_id")
    )
    df_truth = (
        df_panel.select("key", "subset", "smiles", "mass", "formula")
        .with_columns(
            pl.col("key")
            .map_elements(
                lambda key: "m_" + salted_hash("mol", key)[:12], return_dtype=pl.String
            )
            .alias("molecule_id"),
            pl.lit(panel).alias("panel"),
        )
        .select("molecule_id", "panel", "subset", "key", "smiles", "mass", "formula")
        .sort("molecule_id")
    )
    if set(df_test_like.get_column("molecule_id")) != set(
        df_truth.get_column("molecule_id")
    ):
        raise ValueError("Some panel identities have no eligible query spectra")
    return df_test_like, df_truth


def thin_references(
    df_rows: pl.DataFrame,
    structures: pl.DataFrame,
    panels: pl.DataFrame,
) -> pl.DataFrame:
    """Thin A's references using the public reference-count distribution.

    Args:
        df_rows: All marked training metadata.
        structures: Official identities and their public reference counts.
        panels: Selected evaluation identities.

    Returns:
        Retained official key and original row_idx, sorted by row_idx.
    """
    pool = np.sort(
        structures.filter(pl.col("public_refs") >= 1)
        .get_column("public_refs")
        .to_numpy()
    )
    a_keys = panels.filter(pl.col("panel") == "A").get_column("key").to_list()
    if a_keys and len(pool) == 0:
        raise ValueError("Cannot thin A references without public reference counts")
    df_available = (
        df_rows.filter(
            pl.col("key").is_in(a_keys) & pl.col("is_a10") & ~pl.col("query_a")
        )
        .select("key", "row_idx")
        .with_columns(
            pl.col("row_idx")
            .map_elements(
                lambda row_idx: salted_hash("S1ref", row_idx), return_dtype=pl.String
            )
            .alias("_ref_hash")
        )
        .sort(["key", "_ref_hash", "row_idx"])
    )
    BUILD_DIAGNOSTICS["s1_available_rows"] = df_available.height
    BUILD_DIAGNOSTICS["public_reference_pool_keys"] = len(pool)
    groups = df_available.partition_by("key", as_dict=True)
    selected = []
    for key in sorted(a_keys):
        index = int(int(salted_hash("S1k", key), 16) / 2**256 * len(pool))
        k = int(pool[index])
        group = groups.get((key,))
        if group is not None:
            selected.extend(group.head(k).select("key", "row_idx").to_dicts())
    return pl.DataFrame(
        selected, schema={"key": pl.String, "row_idx": df_rows.schema["row_idx"]}
    ).sort("row_idx")


@dataclass(frozen=True)
class Tables:
    """Hold the immutable collection of evaluation tables shared by experiments."""

    key_map: pl.DataFrame
    structures: pl.DataFrame
    panels: pl.DataFrame
    splits: pl.DataFrame
    truth: pl.DataFrame
    s1_refs: pl.DataFrame


def load_tables(eval_dir: Path) -> Tables:
    """Load the six persisted evaluation tables.

    Args:
        eval_dir: Directory containing the completed evaluation artifacts.

    Returns:
        The tables used by prediction, masking, scoring, and reporting.
    """
    return Tables(
        **{
            name: pl.read_parquet(Path(eval_dir) / f"{name}.parquet")
            for name in (
                "key_map",
                "structures",
                "panels",
                "splits",
                "truth",
                "s1_refs",
            )
        }
    )


def load_test_like(eval_dir: Path, panel: str) -> pl.DataFrame:
    """Load one pseudo-test with precisely the public test columns.

    Args:
        eval_dir: Directory containing evaluation artifacts.
        panel: One of A, B, T, or S.

    Returns:
        The pseudo-test table without answers or library metadata.

    Raises:
        ValueError: If the panel or persisted columns are invalid.
    """
    if panel not in {"A", "B", "T", "S"}:
        raise ValueError("Unknown evaluation panel")
    df_test = pl.read_parquet(Path(eval_dir) / f"test_like_{panel}.parquet")
    if df_test.columns != TEST_COLUMNS:
        raise ValueError("Pseudo-test columns do not match TEST_COLUMNS")
    return df_test


def _runtime_validate_condition(condition: str) -> None:
    """Reject unsupported reference and candidate masking conditions."""
    if condition not in {"S1", "S2", "G", "submit"}:
        raise ValueError("Unknown evaluation condition")


def reference_rows(train_path: Path, condition: str, tables: Tables) -> pl.LazyFrame:
    """Return usable train references lazily, including row_idx and official key.

    Args:
        train_path: Original training Parquet file.
        condition: S1, S2, G, or submit.
        tables: Evaluation membership and identity tables.

    Returns:
        A lazy scan so callers can restrict candidate SMILES before reading peaks.
    """
    _runtime_validate_condition(condition)
    lf_rows = (
        pl.scan_parquet(train_path)
        .with_row_index("row_idx")
        .join(
            tables.key_map.select("normalized_smiles", "key").lazy(),
            on="normalized_smiles",
            how="left",
        )
    )
    if condition == "submit":
        return lf_rows
    if condition == "S1":
        a_keys = tables.panels.filter(pl.col("panel") == "A")["key"]
        allowed_rows = tables.s1_refs["row_idx"]
        return lf_rows.filter(
            (pl.col("ingest_lib") != "enveda-np-examples")
            & (
                ~pl.col("key").is_in(a_keys.implode())
                | pl.col("row_idx").is_in(allowed_rows.implode())
            )
        )
    roles = ["eval", "held_out"] if condition == "G" else ["eval"]
    excluded = tables.splits.filter(pl.col("role").is_in(roles))["key"]
    return lf_rows.filter(~pl.col("key").is_in(excluded.implode()))


def mask_candidates(
    df_window: pl.DataFrame, condition: str, tables: Tables
) -> pl.DataFrame:
    """Hide train-only database rows for evaluated identities under S2.

    Args:
        df_window: Candidate database rows containing ikey and sources.
        condition: S1, S2, G, or submit.
        tables: Official-key to database-key mappings and evaluation roles.

    Returns:
        The masked candidate rows with the input order preserved.

    Raises:
        ValueError: If G attempts database access or required columns are absent.
    """
    _runtime_validate_condition(condition)
    if condition == "G":
        raise ValueError("Condition G cannot use database candidates")
    if condition != "S2" or df_window.is_empty():
        return df_window
    if not {"ikey", "sources"}.issubset(df_window.columns):
        raise ValueError("Candidate masking requires ikey and sources")
    eval_keys = tables.splits.filter(pl.col("role") == "eval")["key"]
    hidden = tables.key_map.filter(pl.col("key").is_in(eval_keys.implode()))["ikey"]
    return df_window.filter(
        ~(pl.col("ikey").is_in(hidden.implode()) & ((pl.col("sources") & 14) == 0))
    )


def training_keys(tables: Tables, role: str = "fit") -> pl.Series:
    """Return official keys allowed for model fitting or validation.

    Args:
        tables: Saved evaluation tables.
        role: fit or val.

    Returns:
        Official keys in the selected role.

    Raises:
        ValueError: If a role reserved for evaluation is requested.
    """
    if role not in {"fit", "val"}:
        raise ValueError("Training role must be fit or val")
    return tables.splits.filter(pl.col("role") == role)["key"]


def validate_submission(df_sub: pl.DataFrame, molecule_ids: list[str]) -> None:
    """Validate competition rejection rules and exact molecule coverage.

    Args:
        df_sub: Prediction table containing molecule_id and smiles.
        molecule_ids: Every expected molecule identifier.

    Raises:
        ValueError: If columns, values, counts, or molecule coverage are invalid.
    """
    if not {"molecule_id", "smiles"}.issubset(df_sub.columns):
        raise ValueError("Submission requires molecule_id and smiles columns")
    if df_sub.is_empty():
        raise ValueError("Submission cannot be empty")
    if df_sub["molecule_id"].null_count() or df_sub["smiles"].null_count():
        raise ValueError("Submission values cannot be null")
    ids = df_sub["molecule_id"].to_list()
    if len(set(ids)) != len(ids):
        raise ValueError("Submission molecule IDs must be unique")
    if len(set(molecule_ids)) != len(molecule_ids):
        raise ValueError("Expected molecule IDs must be unique")
    if set(ids) != set(molecule_ids):
        raise ValueError("Submission molecule set differs from expected molecules")
    for smiles in df_sub["smiles"]:
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("Submission SMILES must be nonempty strings")
        if len(smiles.split(";")) > 25:
            raise ValueError("Submission cannot contain more than 25 candidates")


def score_submission(df_sub: pl.DataFrame, df_truth: pl.DataFrame) -> pl.DataFrame:
    """Score first official-key matches, preserving invalid candidate positions.

    Args:
        df_sub: Submitted candidates separated by semicolons.
        df_truth: molecule_id and official key for every expected molecule.

    Returns:
        molecule_id, nullable rank, and reciprocal rank for every truth molecule.
    """
    validate_submission(df_sub, df_truth["molecule_id"].to_list())
    submitted = dict(df_sub.select("molecule_id", "smiles").iter_rows())
    rows = []
    with rdBase.BlockLogs():
        for molecule_id, truth_key in df_truth.select("molecule_id", "key").iter_rows():
            rank = next(
                (
                    i
                    for i, smiles in enumerate(submitted[molecule_id].split(";"), 1)
                    if official_key(smiles) == truth_key
                ),
                None,
            )
            rows.append(
                {
                    "molecule_id": molecule_id,
                    "rank": rank,
                    "rr": 0.0 if rank is None else 1.0 / rank,
                }
            )
    return pl.DataFrame(
        rows,
        schema={
            "molecule_id": pl.String,
            "rank": pl.Int64,
            "rr": pl.Float64,
        },
    )


def neutral_masses(df_test: pl.DataFrame) -> pl.DataFrame:
    """Return median adduct-corrected precursor mass per molecule.

    Args:
        df_test: Test-shaped spectra containing molecule_id, precursor_mz, adduct.

    Returns:
        molecule_id and neutral_mass, ordered by molecule_id.

    Raises:
        ValueError: If an adduct or precursor cannot define a neutral mass.
    """
    if df_test.is_empty():
        return pl.DataFrame(
            schema={"molecule_id": pl.String, "neutral_mass": pl.Float64}
        )
    if not set(df_test["adduct"].drop_nulls().unique().to_list()) <= set(ADDUCT_SHIFT):
        raise ValueError("Neutral mass requires a supported adduct")
    if df_test["adduct"].null_count():
        raise ValueError("Neutral mass requires non-null adducts")
    df_masses = df_test.select(
        "molecule_id",
        (
            pl.col("precursor_mz")
            - pl.col("adduct").replace_strict(ADDUCT_SHIFT, return_dtype=pl.Float64)
        ).alias("neutral_mass"),
    )
    if df_masses.filter(
        pl.col("neutral_mass").is_null()
        | ~pl.col("neutral_mass").is_finite()
        | (pl.col("neutral_mass") <= 0)
    ).height:
        raise ValueError("Neutral masses must be finite and positive")
    return (
        df_masses.group_by("molecule_id")
        .agg(pl.col("neutral_mass").median())
        .sort("molecule_id")
    )


def _runtime_mass_index(df_key_map: pl.DataFrame) -> tuple[np.ndarray, list[dict]]:
    """Prepare sorted masses and identity rows for repeated narrow windows."""
    df_sorted = df_key_map.sort(["mass", "normalized_smiles"])
    return df_sorted["mass"].to_numpy(), df_sorted.to_dicts()


def _runtime_mass_candidates(
    mass: float, masses: np.ndarray, rows: list[dict]
) -> list[dict]:
    """Return one mass-nearest representative per official key, in mass rank order."""
    delta = mass * 10e-6
    start = int(np.searchsorted(masses, mass - delta, side="left"))
    end = int(np.searchsorted(masses, mass + delta, side="right"))
    representatives: dict[str, tuple[tuple[float, str], dict[str, Any]]] = {}
    for row in rows[start:end]:
        key = row["key"]
        ordering = (abs(row["mass"] - mass), row["normalized_smiles"])
        if key not in representatives or ordering < representatives[key][0]:
            representatives[key] = (ordering, row)
    return [
        value[1]
        for _, value in sorted(
            representatives.items(), key=lambda item: (item[1][0][0], item[0])
        )
    ]


def candidate_smiles(df_test: pl.DataFrame, df_key_map: pl.DataFrame) -> list[str]:
    """Return all training SMILES inside any strict ten-ppm test mass window.

    Args:
        df_test: Test-shaped spectra.
        df_key_map: Training SMILES and their exact masses.

    Returns:
        Sorted unique normalized SMILES, including every charge and tautomer form.
    """
    masses, rows = _runtime_mass_index(df_key_map)
    smiles: set[str] = set()
    for mass in neutral_masses(df_test)["neutral_mass"]:
        delta = mass * 10e-6
        start = int(np.searchsorted(masses, mass - delta, side="left"))
        end = int(np.searchsorted(masses, mass + delta, side="right"))
        smiles.update(row["normalized_smiles"] for row in rows[start:end])
    return sorted(smiles)


def predict_by_mass(df_test: pl.DataFrame, df_key_map: pl.DataFrame) -> pl.DataFrame:
    """Rank training identities by absolute exact-mass error.

    Args:
        df_test: Test-shaped spectra.
        df_key_map: Training identity mappings, including every charge state.

    Returns:
        Submission columns with up to 25 candidates; C fills empty windows.
    """
    masses, rows = _runtime_mass_index(df_key_map)
    results = []
    for molecule_id, mass in neutral_masses(df_test).iter_rows():
        candidates = _runtime_mass_candidates(mass, masses, rows)
        smiles = ";".join(row["normalized_smiles"] for row in candidates[:25]) or "C"
        results.append({"molecule_id": molecule_id, "smiles": smiles})
    return pl.DataFrame(results, schema={"molecule_id": pl.String, "smiles": pl.String})


def _runtime_prepare_peaks(
    mzs: list[float], intensities: list[float], precursor: float
) -> tuple[np.ndarray, np.ndarray]:
    """Clean peaks, preserve intensity ties, and normalize square-root intensities."""
    mz = np.asarray(mzs, dtype=np.float64)
    intensity = np.asarray(intensities, dtype=np.float64)
    if mz.shape != intensity.shape or mz.ndim != 1:
        raise ValueError("Peak arrays must be aligned one-dimensional sequences")
    valid = (
        np.isfinite(mz)
        & np.isfinite(intensity)
        & (mz > 0)
        & (intensity > 0)
        & (mz <= precursor + 2)
    )
    mz, intensity = mz[valid], intensity[valid]
    if not mz.size:
        return mz, intensity
    selected = intensity >= intensity.max() * 0.001
    mz, intensity = mz[selected], intensity[selected]
    order = np.argsort(-intensity, kind="stable")[:128]
    mz, intensity = mz[order], intensity[order]
    order = np.argsort(mz, kind="stable")
    mz, intensity = mz[order], np.sqrt(intensity[order])
    return mz, intensity / np.linalg.norm(intensity)


def _runtime_cosine(
    query: tuple[np.ndarray, np.ndarray], reference: tuple[np.ndarray, np.ndarray]
) -> float:
    """Greedily match peak products within 0.02 Da with deterministic ties."""
    q_mz, q_intensity = query
    r_mz, r_intensity = reference
    if not q_mz.size or not r_mz.size:
        return 0.0
    starts = np.searchsorted(r_mz, q_mz - 0.02, side="left")
    ends = np.searchsorted(r_mz, q_mz + 0.02, side="right")
    counts = ends - starts
    if not counts.any():
        return 0.0
    query_idx = np.repeat(np.arange(q_mz.size), counts)
    reference_idx = np.concatenate(
        [
            np.arange(start, end)
            for start, end in zip(starts, ends, strict=True)
            if end > start
        ]
    )
    products = q_intensity[query_idx] * r_intensity[reference_idx]
    order = np.lexsort((reference_idx, query_idx, -products))
    q_used, r_used = np.zeros(q_mz.size, dtype=bool), np.zeros(r_mz.size, dtype=bool)
    score = 0.0
    for pair in order:
        qi, ri = query_idx[pair], reference_idx[pair]
        if not q_used[qi] and not r_used[ri]:
            q_used[qi] = r_used[ri] = True
            score += float(products[pair])
    return score


def predict_by_reference(
    df_test: pl.DataFrame, df_key_map: pl.DataFrame, df_refs: pl.DataFrame
) -> pl.DataFrame:
    """Rank mass-window candidates by their best matching-reference cosine.

    Args:
        df_test: Test-shaped spectra, with potentially multiple queries per molecule.
        df_key_map: Training identities used for mass windows and representatives.
        df_refs: Candidate-filtered references with official keys and peak arrays.

    Returns:
        Submission columns ranked by mean best same-adduct cosine, then key.
    """
    masses, rows = _runtime_mass_index(df_key_map)
    references = defaultdict(list)
    for row in df_refs.iter_rows(named=True):
        peaks = _runtime_prepare_peaks(
            row["ms2_mzs"], row["ms2_normalized_intensities"], row["precursor_mz"]
        )
        if peaks[0].size:
            references[(row["key"], row["adduct"])].append(peaks)
    queries = defaultdict(list)
    for row in df_test.iter_rows(named=True):
        queries[row["molecule_id"]].append(
            (
                row["adduct"],
                _runtime_prepare_peaks(
                    row["ms2_mzs"],
                    row["ms2_normalized_intensities"],
                    row["precursor_mz"],
                ),
            )
        )
    results = []
    for molecule_id, mass in neutral_masses(df_test).iter_rows():
        candidates = _runtime_mass_candidates(mass, masses, rows)
        molecule_queries = queries[molecule_id]
        scored = []
        for row in candidates:
            total = 0.0
            for adduct, query in molecule_queries:
                total += max(
                    (
                        _runtime_cosine(query, reference)
                        for reference in references.get((row["key"], adduct), ())
                    ),
                    default=0.0,
                )
            scored.append((-total / len(molecule_queries), row["key"], row))
        scored.sort(key=lambda item: (item[0], item[1]))
        smiles = ";".join(item[2]["normalized_smiles"] for item in scored[:25]) or "C"
        results.append({"molecule_id": molecule_id, "smiles": smiles})
    return pl.DataFrame(results, schema={"molecule_id": pl.String, "smiles": pl.String})


def _runtime_loss_components(
    rank: int | None,
    formula_rank: int | None,
    in_db: bool | None,
    in_window: bool | None,
    use_db: bool,
) -> dict[str, float]:
    """Decompose reciprocal-rank loss without exposing molecule-level diagnostics."""
    losses = {
        f"loss_{name}": 0.0
        for name in ("absent", "window", "top25", "formula", "isomer")
    }
    if rank is not None:
        first_formula = min(rank, formula_rank) if formula_rank is not None else rank
        losses["loss_formula"] = 1.0 - 1.0 / first_formula
        losses["loss_isomer"] = 1.0 / first_formula - 1.0 / rank
    elif use_db and not in_db:
        losses["loss_absent"] = 1.0
    elif use_db and not in_window:
        losses["loss_window"] = 1.0
    else:
        losses["loss_top25"] = 1.0
    return losses


def _runtime_candidate_details(
    smiles_ranked: list[str], truth_smiles: str, truth_formula: str
) -> dict:
    """Calculate formula rank and official-key-safe structural similarities."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    with rdBase.BlockLogs():
        truth_mol = Chem.MolFromSmiles(truth_smiles)
        if truth_mol is None:
            raise ValueError("Evaluation truth contains invalid SMILES")
        truth_fp = generator.GetFingerprint(truth_mol)
        formula_rank, top1_tanimoto, best = None, None, None
        for position, smiles in enumerate(smiles_ranked, 1):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            if (
                formula_rank is None
                and rdMolDescriptors.CalcMolFormula(mol) == truth_formula
            ):
                formula_rank = position
            similarity = float(
                DataStructs.TanimotoSimilarity(truth_fp, generator.GetFingerprint(mol))
            )
            if position == 1:
                top1_tanimoto = similarity
            best = similarity if best is None else max(best, similarity)
        top1_key = official_key(smiles_ranked[0])
    return {
        "formula_rank": formula_rank,
        "top1_key": top1_key,
        "top1_tanimoto": top1_tanimoto,
        "best_tanimoto_top25": best,
    }


def _runtime_masked_window(
    db_dir: Path, neutral_mass: float, condition: str, tables: Tables
) -> pl.DataFrame:
    """Mask a strict mass window before selecting one representative per ikey.

    Args:
        db_dir: Completed candidate database directory.
        neutral_mass: Neutral mass defining a strict ten-ppm window.
        condition: The reference and candidate visibility condition.
        tables: Evaluation identities used to hide train-only rows.

    Returns:
        Visible ikey, mass, formula, and sources rows ordered by mass error.

    Raises:
        ValueError: If the mass is invalid or condition G requests database access.
    """
    if not math.isfinite(neutral_mass) or neutral_mass <= 0:
        raise ValueError("neutral_mass must be finite and positive")
    delta = neutral_mass * 10e-6
    low, high = neutral_mass - delta, neutral_mass + delta
    first = max(int(MASS_MIN), math.floor(low / BIN_WIDTH) * BIN_WIDTH)
    last = min(int(MASS_MAX) - BIN_WIDTH, math.floor(high / BIN_WIDTH) * BIN_WIDTH)
    paths = [
        Path(db_dir) / "structures" / f"mass_{value:04d}.parquet"
        for value in range(first, last + BIN_WIDTH, BIN_WIDTH)
    ]
    paths = [path for path in paths if path.is_file()]
    if paths:
        df_window = (
            pl.scan_parquet(paths)
            .filter(pl.col("mass").is_between(low, high))
            .select("ikey", "mass", "formula", "sources")
            .collect()
        )
    else:
        df_window = pl.DataFrame(
            schema={
                "ikey": pl.String,
                "mass": pl.Float64,
                "formula": pl.String,
                "sources": pl.UInt8,
            }
        )
    df_window = mask_candidates(df_window, condition, tables)
    return (
        df_window.with_columns((pl.col("mass") - neutral_mass).abs().alias("_error"))
        .sort(["_error", "ikey", "formula"])
        .unique("ikey", keep="first", maintain_order=True)
        .drop("_error")
    )


def _runtime_database_details(
    db_dir: Path,
    condition: str,
    tables: Tables,
    key: str,
    formula: str,
    neutral_mass: float,
    rank: int | None,
) -> dict:
    """Check truth-key database membership at true and measured exact masses."""
    df_truth_forms = tables.key_map.filter(pl.col("key") == key)
    ikeys = set(df_truth_forms["ikey"].to_list())
    df_window = _runtime_masked_window(db_dir, neutral_mass, condition, tables)
    in_window = rank is not None or (
        not df_window.is_empty()
        and bool(ikeys.intersection(df_window["ikey"].to_list()))
    )
    in_db = rank is not None
    if not in_db:
        for mass in df_truth_forms["mass"].unique():
            df_true_window = _runtime_masked_window(db_dir, mass, condition, tables)
            if not df_true_window.is_empty() and ikeys.intersection(
                df_true_window["ikey"].to_list()
            ):
                in_db = True
                break
    return {
        "in_db": bool(in_db),
        "in_window": bool(in_window),
        "n_candidates": df_window.height,
        "n_same_formula": (
            df_window.filter(pl.col("formula") == formula).height
            if not df_window.is_empty()
            else 0
        ),
    }


def evaluate(
    predict: Callable[[pl.DataFrame, str], pl.DataFrame],
    plan: list[tuple[str, str]],
    eval_dir: Path,
    tables: Tables,
    run_id: str,
    track: str,
    db_dir: Path | None = None,
    seed: int = 0,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Predict, validate, score, and collect records without logging lock results.

    Args:
        predict: The experiment's shared evaluation and submission prediction code.
        plan: Ordered condition and panel pairs.
        eval_dir: Directory holding pseudo-tests.
        tables: Persisted evaluation tables.
        run_id: Experiment identifier.
        track: db or gen.
        db_dir: Candidate database location, when evaluating the database track.
        seed: Experiment seed retained in records.

    Returns:
        Molecule records and condition/panel-tagged submissions, held in memory.

    Raises:
        ValueError: If the plan, track, or predictions violate the evaluation contract.
    """
    if track not in {"db", "gen"}:
        raise ValueError("Evaluation track must be db or gen")
    if len(set(plan)) != len(plan):
        raise ValueError("Evaluation plan contains duplicate condition/panel pairs")
    records, submissions = [], []
    allowed = {"S1": {"A"}, "S2": {"A", "B", "T"}, "G": {"S"}}
    for condition, panel in plan:
        if condition not in allowed or panel not in allowed[condition]:
            raise ValueError("Condition and panel are not an allowed evaluation pair")
        df_test = load_test_like(eval_dir, panel)
        df_truth = tables.truth.filter(pl.col("panel") == panel)
        df_sub = predict(df_test, condition)
        validate_submission(df_sub, df_truth["molecule_id"].to_list())
        df_scores = score_submission(df_sub, df_truth)
        submissions.extend(
            df_sub.select("molecule_id", "smiles")
            .with_columns(
                pl.lit(condition).alias("condition"), pl.lit(panel).alias("panel")
            )
            .select("condition", "panel", "molecule_id", "smiles")
            .to_dicts()
        )
        truth = {row["molecule_id"]: row for row in df_truth.iter_rows(named=True)}
        scores = {row["molecule_id"]: row for row in df_scores.iter_rows(named=True)}
        submitted = dict(df_sub.select("molecule_id", "smiles").iter_rows())
        masses = dict(neutral_masses(df_test).iter_rows())
        spectra = defaultdict(list)
        for row in df_test.select("molecule_id", "adduct", "ionization_mode").iter_rows(
            named=True
        ):
            spectra[row["molecule_id"]].append(row)
        structure_rows = {
            row["key"]: row for row in tables.structures.iter_rows(named=True)
        }
        panel_rows = {row["key"]: row for row in tables.panels.iter_rows(named=True)}
        ref_counts = dict(tables.s1_refs.group_by("key").len().iter_rows())
        use_db = track == "db" and db_dir is not None
        for molecule_id in sorted(truth):
            target = truth[molecule_id]
            key = target["key"]
            score = scores[molecule_id]
            candidates = submitted[molecule_id].split(";")
            details = _runtime_candidate_details(
                candidates, target["smiles"], target["formula"]
            )
            database = {
                name: None
                for name in ("in_db", "in_window", "n_candidates", "n_same_formula")
            }
            if use_db and db_dir is not None:
                database = _runtime_database_details(
                    db_dir,
                    condition,
                    tables,
                    key,
                    target["formula"],
                    masses[molecule_id],
                    score["rank"],
                )
            modes = {row["ionization_mode"] for row in spectra[molecule_id]}
            if not modes <= {"positive", "negative"}:
                raise ValueError(
                    "Evaluation spectra contain unsupported ionization modes"
                )
            structure = structure_rows[key]
            record = {
                "run_id": run_id,
                "track": track,
                "panel": panel,
                "subset": target["subset"],
                "condition": condition,
                "key": key,
                "molecule_id": molecule_id,
                "seed": seed,
                "rank": score["rank"],
                "rr": score["rr"],
                "n_output": len(candidates),
                **details,
                **database,
                **_runtime_loss_components(
                    score["rank"],
                    details["formula_rank"],
                    database["in_db"],
                    database["in_window"],
                    use_db,
                ),
                "mode": "both" if len(modes) == 2 else next(iter(modes)),
                "adducts": sorted({row["adduct"] for row in spectra[molecule_id]}),
                "n_spectra": len(spectra[molecule_id]),
                "mass": structure["mass"],
                "np_score": structure["np_score"],
                "nn_public": structure["nn_public"],
                "scaffold_in_train": panel_rows[key]["scaffold_in_fit"],
                "truth_refs": ref_counts.get(key, 0) if condition == "S1" else 0,
            }
            if not math.isclose(
                sum(
                    record[f"loss_{name}"]
                    for name in ("absent", "window", "top25", "formula", "isomer")
                ),
                1.0 - record["rr"],
                abs_tol=1e-9,
            ):
                raise AssertionError("Loss decomposition failed")
            records.append(record)
    schema_overrides = {
        "rank": pl.Int64,
        "formula_rank": pl.Int64,
        "top1_key": pl.String,
        "in_db": pl.Boolean,
        "in_window": pl.Boolean,
        "n_candidates": pl.Int64,
        "n_same_formula": pl.Int64,
        "top1_tanimoto": pl.Float64,
        "best_tanimoto_top25": pl.Float64,
        "nn_public": pl.Float64,
    }
    if not records:
        raise ValueError("Evaluation plan must not be empty")
    return (
        pl.DataFrame(records, schema_overrides=schema_overrides).sort(
            ["condition", "panel", "key"]
        ),
        pl.DataFrame(submissions).select("condition", "panel", "molecule_id", "smiles"),
    )


def _runtime_review_report(
    df_review: pl.DataFrame,
    df_submissions_review: pl.DataFrame,
    eval_dir: Path,
    run_id: str,
    base_run: str | None = None,
    df_base_review: pl.DataFrame | None = None,
) -> dict:
    """Build inspector JSON from review rows exclusively.

    Args:
        df_review: Review records for either S1/S2 or G, never a mixture with lock.
        df_submissions_review: Submitted candidates restricted to those review rows.
        eval_dir: Directory containing truth and pseudo-test tables.
        run_id: Experiment identifier.
        base_run: Optional preceding experiment identifier.
        df_base_review: Optional review records from the preceding experiment.

    Returns:
        The rank inspector's report dictionary.

    Raises:
        ValueError: If any non-review rows are supplied.
    """
    if df_review.filter(pl.col("subset") != "review").height:
        raise ValueError("Report accepts review records only")
    if (
        df_base_review is not None
        and df_base_review.filter(pl.col("subset") != "review").height
    ):
        raise ValueError("Report baseline accepts review records only")
    review_ids = set(df_review["molecule_id"].to_list())
    if not set(df_submissions_review["molecule_id"].to_list()) <= review_ids:
        raise ValueError("Report submissions must contain review molecules only")
    df_truth = pl.read_parquet(Path(eval_dir) / "truth.parquet").filter(
        (pl.col("subset") == "review") & pl.col("molecule_id").is_in(sorted(review_ids))
    )
    truth = {row["molecule_id"]: row for row in df_truth.iter_rows(named=True)}
    submitted = {
        (row["condition"], row["panel"], row["molecule_id"]): row["smiles"]
        for row in df_submissions_review.iter_rows(named=True)
    }
    baseline = (
        {}
        if df_base_review is None
        else {
            (row["condition"], row["panel"], row["key"]): row["rank"]
            for row in df_base_review.iter_rows(named=True)
        }
    )
    spectra = defaultdict(list)
    for panel in sorted(df_review["panel"].unique().to_list()):
        df_test = load_test_like(eval_dir, panel).filter(
            pl.col("molecule_id").is_in(sorted(review_ids))
        )
        for row in df_test.iter_rows(named=True):
            spectra[row["molecule_id"]].append(
                {
                    "precursor": row["precursor_mz"],
                    "adduct": row["adduct"],
                    "polarity": row["ionization_mode"],
                    "peaks": [
                        list(pair)
                        for pair in zip(
                            row["ms2_mzs"],
                            row["ms2_normalized_intensities"],
                            strict=True,
                        )
                    ],
                }
            )
    grouped: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in df_review.iter_rows(named=True):
        grouped[(row["panel"], row["key"], row["molecule_id"])][row["condition"]] = row
    molecules = []
    with rdBase.BlockLogs():
        for (panel, key, molecule_id), conditions in sorted(grouped.items()):
            row = conditions.get("S2") or conditions.get("G") or conditions["S1"]
            regimes: dict[str, dict[str, Any]] = {
                "A": {"rank": None, "top25": []},
                "B": {"rank": None, "top25": []},
            }
            base_ranks = {}
            for condition, result in sorted(conditions.items()):
                regime = "A" if condition == "S1" else "B"
                top25 = []
                for smiles in submitted[(condition, panel, molecule_id)].split(";"):
                    candidate_key = official_key(smiles)
                    top25.append(
                        {
                            "key": candidate_key,
                            "smiles": smiles,
                            "is_truth": candidate_key == key,
                        }
                    )
                regimes[regime] = {"rank": result["rank"], "top25": top25}
                base_key = (condition, panel, key)
                if base_key in baseline:
                    base_ranks[regime] = baseline[base_key]
            molecules.append(
                {
                    "metric_key": key,
                    "truth_smiles": truth[molecule_id]["smiles"],
                    "pool": row["n_candidates"],
                    "truth_in_window": row["in_window"],
                    "spectra": spectra[molecule_id],
                    "regimes": regimes,
                    "added": {
                        "loss": {
                            name: row[f"loss_{name}"]
                            for name in (
                                "absent",
                                "window",
                                "top25",
                                "formula",
                                "isomer",
                            )
                        },
                        "strata": {
                            "mass": row["mass"],
                            "family": "その他",
                            "adducts": row["adducts"],
                            "n_spectra": row["n_spectra"],
                            "np_score": row["np_score"],
                            "truth_refs": row["truth_refs"],
                        },
                        "evidence": {},
                        "base_rank": base_ranks,
                        "human_review": True,
                    },
                }
            )
    return {
        "run_id": run_id,
        "base_run": base_run,
        "subset": "review",
        "molecules": molecules,
    }


def write_outputs(
    df_records: pl.DataFrame,
    df_submissions: pl.DataFrame,
    eval_dir: Path,
    output_dir: Path,
    run_id: str,
    base_run: str | None = None,
    df_base_review: pl.DataFrame | None = None,
) -> None:
    """Persist separated records and review-only inspector reports.

    Args:
        df_records: Records returned by evaluate, including review and lock.
        df_submissions: In-memory condition/panel submissions returned by evaluate.
        eval_dir: Directory holding truth and pseudo-tests.
        output_dir: The experiment's output/predictions directory.
        run_id: Experiment identifier used in artifact filenames.
        base_run: Optional baseline experiment identifier.
        df_base_review: Optional baseline review records.

    Raises:
        FileExistsError: If this run's artifacts already exist.
        ValueError: If record subsets are invalid.
    """
    if not run_id or Path(run_id).name != run_id:
        raise ValueError("Run ID must be a nonempty filename component")
    if not set(df_records["subset"].to_list()) <= {"review", "lock"}:
        raise ValueError("Records contain an invalid subset")
    df_review = df_records.filter(pl.col("subset") == "review")
    df_lock = df_records.filter(pl.col("subset") == "lock")
    output_dir = Path(output_dir)
    paths = [
        output_dir / f"records_{subset}_{run_id}.parquet"
        for subset in ("review", "lock")
    ]
    report_paths = []
    if df_review.filter(pl.col("condition") != "G").height:
        report_paths.append(output_dir / f"report_{run_id}.json")
    if df_review.filter(pl.col("condition") == "G").height:
        report_paths.append(output_dir / f"report_{run_id}_G.json")
    if any(path.exists() for path in paths + report_paths):
        raise FileExistsError("Evaluation outputs already exist for this run")
    reports = []
    for is_g in (False, True):
        df_report = df_review.filter((pl.col("condition") == "G") == is_g)
        if df_report.is_empty():
            continue
        df_sub_review = df_submissions.join(
            df_report.select("condition", "panel", "molecule_id"),
            on=["condition", "panel", "molecule_id"],
            how="semi",
        )
        payload = _runtime_review_report(
            df_report, df_sub_review, eval_dir, run_id, base_run, df_base_review
        )
        suffix = "_G" if is_g else ""
        reports.append((output_dir / f"report_{run_id}{suffix}.json", payload))
    output_dir.mkdir(parents=True, exist_ok=True)
    df_review.write_parquet(paths[0], compression="zstd")
    df_lock.write_parquet(paths[1], compression="zstd")
    for path, payload in reports:
        path.write_text(
            json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
    for row in (
        df_review.group_by(["condition", "panel"])
        .agg(pl.col("rr").mean().alias("mean_rr"))
        .sort(["condition", "panel"])
        .iter_rows(named=True)
    ):
        LOGGER.info(
            "Review condition=%s panel=%s mean_rr=%.6f",
            row["condition"],
            row["panel"],
            row["mean_rr"],
        )


def compare_runs(df_base: pl.DataFrame, df_new: pl.DataFrame) -> pl.DataFrame:
    """Compare identical molecule sets using paired ten-thousand-fold bootstrap.

    Args:
        df_base: Baseline records, including any requested subsets.
        df_new: New records for exactly the same condition/panel/subset/key rows.

    Returns:
        Aggregate condition, panel, subset, n, mean difference, and 95% interval.

    Raises:
        ValueError: If either run duplicates or changes the evaluated molecule set.
    """
    group_columns = ["condition", "panel", "subset"]
    identity = group_columns + ["key"]
    for df_records in (df_base, df_new):
        if not set(identity + ["rr"]).issubset(df_records.columns):
            raise ValueError("Comparison records are missing required columns")
        if df_records.select(identity).unique().height != df_records.height:
            raise ValueError("Comparison records contain duplicate molecules")
    base_keys = set(df_base.select(identity).iter_rows())
    new_keys = set(df_new.select(identity).iter_rows())
    if base_keys != new_keys:
        raise ValueError("Runs contain different evaluated molecule sets")
    df_joined = (
        df_base.select(identity + ["rr"])
        .rename({"rr": "base_rr"})
        .join(
            df_new.select(identity + ["rr"]).rename({"rr": "new_rr"}),
            on=identity,
        )
        .with_columns((pl.col("new_rr") - pl.col("base_rr")).alias("difference"))
    )
    rng = np.random.default_rng(0)
    results = []
    groups = sorted(set(df_joined.select(group_columns).iter_rows()))
    for condition, panel, subset in groups:
        df_group = df_joined.filter(
            (pl.col("condition") == condition)
            & (pl.col("panel") == panel)
            & (pl.col("subset") == subset)
        ).sort("key")
        differences = df_group["difference"].to_numpy()
        if not np.isfinite(differences).all():
            raise ValueError("Comparison requires finite reciprocal ranks")
        n = len(differences)
        bootstrap = np.empty(10_000, dtype=np.float64)
        for start in range(0, 10_000, 200):
            stop = min(start + 200, 10_000)
            indices = rng.integers(0, n, size=(stop - start, n))
            bootstrap[start:stop] = differences[indices].mean(axis=1)
        low, high = np.quantile(bootstrap, [0.025, 0.975])
        results.append(
            {
                "condition": condition,
                "panel": panel,
                "subset": subset,
                "n": n,
                "diff": float(differences.mean()),
                "low": float(low),
                "high": float(high),
            }
        )
    return pl.DataFrame(
        results,
        schema={
            "condition": pl.String,
            "panel": pl.String,
            "subset": pl.String,
            "n": pl.Int64,
            "diff": pl.Float64,
            "low": pl.Float64,
            "high": pl.Float64,
        },
    )


def _query_inputs(
    train_path: Path, df_rows: pl.DataFrame, df_panels: pl.DataFrame
) -> dict[str, pl.DataFrame]:
    """Load peaks only for rows selected as evaluation queries.

    Args:
        train_path: Original training data.
        df_rows: Metadata and query flags, without peak lists.
        df_panels: Panel membership.

    Returns:
        Query rows with their original metadata and peaks, by panel.
    """
    memberships = []
    for panel in REVIEW_SIZE:
        flag = "query_a" if panel == "A" else "query_b" if panel == "B" else "query_ts"
        selected = (
            df_rows.filter(
                pl.col(flag)
                & pl.col("key").is_in(
                    df_panels.filter(pl.col("panel") == panel)["key"].implode()
                )
            )
            .select("row_idx", "key")
            .with_columns(pl.lit(panel).alias("panel"))
        )
        memberships.append(selected)
    df_selected = pl.concat(memberships)
    raw_columns = [
        name for name in TEST_COLUMNS if name not in {"molecule_id", "spectrum_id"}
    ]
    df_queries = (
        pl.scan_parquet(train_path)
        .with_row_index("row_idx")
        .join(df_selected.lazy(), on="row_idx", how="inner")
        .select("row_idx", "key", "panel", *raw_columns)
        .collect(engine="streaming")
    )
    return {
        panel: df_queries.filter(pl.col("panel") == panel).drop("panel")
        for panel in REVIEW_SIZE
    }


def _check_baselines(
    train_path: Path, out_dir: Path, tables: Tables
) -> dict[str, float | None]:
    """Compute the exact aggregate checks listed in docs/evaluation.md.

    Args:
        train_path: Original references.
        out_dir: Saved pseudo-tests.
        tables: Constructed evaluation tables.

    Returns:
        Mass and reference MRR values, with None for empty fixture panels.
    """
    checks: dict[str, float | None] = {}
    BUILD_DIAGNOSTICS["cpu_rank_reproducible"] = True
    for panel in REVIEW_SIZE:
        df_test = load_test_like(out_dir, panel)
        if df_test.is_empty():
            checks[f"mass_{panel}"] = None
            continue
        df_truth = tables.truth.filter(pl.col("panel") == panel)
        df_sub = predict_by_mass(df_test, tables.key_map)
        df_scores = score_submission(df_sub, df_truth)
        df_repeat = score_submission(predict_by_mass(df_test, tables.key_map), df_truth)
        if not df_scores.sort("molecule_id").equals(df_repeat.sort("molecule_id")):
            raise RuntimeError("Mass baseline CPU rank reproducibility failed")
        mean_rr: Any = df_scores["rr"].mean()
        checks[f"mass_{panel}"] = float(mean_rr) if mean_rr is not None else None
        LOGGER.info("Baseline mass_%s MRR@25=%.6f", panel, checks[f"mass_{panel}"])
    df_test_a = load_test_like(out_dir, "A")
    if df_test_a.is_empty():
        checks.update(reference_A_submit=None, reference_A_S1=None)
        return checks
    candidates = candidate_smiles(df_test_a, tables.key_map)
    columns = ["key", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    for condition in ("submit", "S1"):
        query = reference_rows(train_path, condition, tables).filter(
            pl.col("normalized_smiles").is_in(candidates)
            & pl.col("adduct").is_in(list(ADDUCT_SHIFT))
        )
        if condition == "submit":
            query = query.filter(pl.col("ingest_lib") != "enveda-np-examples")
        LOGGER.info("Loading candidate references for A/%s", condition)
        df_refs = query.select(columns).collect(engine="streaming")
        LOGGER.info(
            "Scoring reference baseline A/%s with %s references",
            condition,
            df_refs.height,
        )
        df_sub = predict_by_reference(df_test_a, tables.key_map, df_refs)
        score = score_submission(df_sub, tables.truth.filter(pl.col("panel") == "A"))
        repeat = score_submission(
            predict_by_reference(df_test_a, tables.key_map, df_refs),
            tables.truth.filter(pl.col("panel") == "A"),
        )
        if not score.sort("molecule_id").equals(repeat.sort("molecule_id")):
            raise RuntimeError("Reference baseline CPU rank reproducibility failed")
        mean_rr = score["rr"].mean()
        checks[f"reference_A_{condition}"] = (
            float(mean_rr) if mean_rr is not None else None
        )
        LOGGER.info(
            "Baseline reference_A_%s MRR@25=%.6f",
            condition,
            checks[f"reference_A_{condition}"],
        )
    return checks


def _expected_warnings(
    diagnostics: dict[str, Any], checks: dict[str, float | None]
) -> list[str]:
    """Compare aggregate counts and scores without exposing molecular results.

    Args:
        diagnostics: Observed counts.
        checks: Observed baseline scores.

    Returns:
        Generic aggregate mismatch messages, also written to the logger.
    """
    messages = []
    for field, expected in EXPECTED.items():
        observed = checks if field == "checks" else diagnostics.get(field)
        if isinstance(expected, dict):
            for name, value in expected.items():
                actual = observed.get(name) if isinstance(observed, dict) else None
                matches = (
                    actual is not None and abs(actual - value) <= 0.001
                    if field == "checks"
                    else actual == value
                )
                if not matches:
                    messages.append(
                        f"Expected {field}/{name}={value}; observed {actual}"
                    )
        elif observed != expected:
            messages.append(f"Expected {field}={expected}; observed {observed}")
    for message in messages:
        LOGGER.warning("%s", message)
    return messages


def _input_listing() -> list[str]:
    """Return a bounded input listing to explain mount path errors."""
    root = Path("/kaggle/input")
    return sorted(str(path) for path in root.glob("*/*/*"))[:100]


def main(config: Config) -> None:
    """Build the reusable tables and run the documented aggregate checks.

    Args:
        config: Input path, output path, and worker settings.
    """
    if config.n_workers < 1 or config.batch_timeout_s <= 0:
        raise ValueError("n_workers and batch_timeout_s must be positive")
    if config.out_dir.exists() and any(config.out_dir.iterdir()):
        raise FileExistsError("Output directory is not empty; choose a fresh directory")
    if not config.train_path.is_file():
        raise FileNotFoundError(
            f"Missing train input; mounted inputs: {_input_listing()}"
        )
    required = set(TEST_COLUMNS) - {"molecule_id", "spectrum_id"}
    required.update({"ingest_lib", "normalized_smiles", "precursor_error_ppm"})
    if required - set(pq.read_schema(config.train_path).names):
        raise ValueError("Train input is missing required evaluation columns")
    if config.out_dir.resolve() in config.train_path.resolve().parents:
        raise ValueError("Output directory must not contain the input file")
    config.out_dir.mkdir(parents=True, exist_ok=True)
    (config.out_dir / "logs").mkdir()
    for handler in LOGGER.handlers[:]:
        handler.close()
        LOGGER.removeHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            config.out_dir / "logs" / f"{timestamp}.log", encoding="utf-8"
        ),
    ):
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOGGER.addHandler(handler)
    started = time.monotonic()
    manifest: dict[str, Any] = {
        "version": config.version,
        "status": "running",
        "config": asdict(config),
        "started_at": datetime.now(UTC).isoformat(),
        "script_sha256": sha256_file(Path(__file__)),
        "versions": {
            "rdkit": rdkit.__version__,
            "polars": pl.__version__,
            "pyarrow": pa.__version__,
            "numpy": np.__version__,
        },
        "tables": {},
    }
    manifest_path = config.out_dir / "manifest.json"
    write_manifest(manifest_path, manifest)

    def save_table(name: str, frame: pl.DataFrame) -> None:
        """Save one deterministic table and record its integrity metadata.

        Args:
            name: Output basename without a suffix.
            frame: Table in its fixed row order.
        """
        path = config.out_dir / f"{name}.parquet"
        frame.write_parquet(
            path,
            compression="zstd",
            compression_level=3,
            row_group_size=65_536,
            statistics=True,
        )
        manifest["tables"][name] = {
            "rows": frame.height,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        LOGGER.info("Saved %s: %s rows", name, frame.height)
        write_manifest(manifest_path, manifest)

    try:
        if rdkit.__version__ != "2026.03.3" or pl.__version__ != "1.44.2":
            raise RuntimeError("RDKit 2026.03.3 and polars 1.44.2 are required")
        LOGGER.info("Validating train input and computing its SHA-256")
        manifest["input"] = {
            "path": str(config.train_path),
            "bytes": config.train_path.stat().st_size,
            "sha256": sha256_file(config.train_path),
            "rows": pq.ParquetFile(config.train_path).metadata.num_rows,
        }
        BUILD_DIAGNOSTICS.clear()
        LOGGER.info("Building SMILES-to-official-key map")
        df_key_map = build_key_map(config.train_path, config)
        save_table("key_map", df_key_map)
        LOGGER.info("Reading training metadata and query eligibility flags")
        df_rows = mark_rows(config.train_path, df_key_map)
        df_structures = build_structures(df_rows, df_key_map)
        LOGGER.info("Selecting fixed panels and calculating public nearest neighbors")
        df_structures, df_panels = select_panels(df_structures)
        df_splits = build_splits(df_structures, df_panels)
        df_panels = attach_scaffold_in_fit(df_structures, df_panels, df_splits)
        save_table("structures", df_structures)
        save_table("panels", df_panels)
        save_table("splits", df_splits)
        LOGGER.info("Reading query peaks and preparing anonymous pseudo-tests")
        query_inputs = _query_inputs(config.train_path, df_rows, df_panels)
        truths = []
        for panel in REVIEW_SIZE:
            df_panel = df_panels.filter(pl.col("panel") == panel).join(
                df_structures.select("key", "smiles", "mass", "formula"),
                on="key",
            )
            df_test, df_truth = make_test_like(query_inputs[panel], panel, df_panel)
            save_table(f"test_like_{panel}", df_test)
            truths.append(df_truth)
        df_truth = pl.concat(truths).sort("molecule_id")
        save_table("truth", df_truth)
        df_s1_refs = thin_references(df_rows, df_structures, df_panels)
        save_table("s1_refs", df_s1_refs)
        del df_rows, query_inputs
        tables = Tables(
            df_key_map, df_structures, df_panels, df_splits, df_truth, df_s1_refs
        )
        diagnostics = dict(BUILD_DIAGNOSTICS)
        diagnostics.update(
            key_map_rows=df_key_map.height,
            structures_rows=df_structures.height,
            public_keys=df_structures.filter(pl.col("public_libs") > 0).height,
            np_positive_keys=df_structures.filter(pl.col("np_score") > 0).height,
            panels={
                panel: df_panels.filter(pl.col("panel") == panel).height
                for panel in REVIEW_SIZE
            },
            query_rows={
                panel: manifest["tables"][f"test_like_{panel}"]["rows"]
                for panel in REVIEW_SIZE
            },
            roles=dict(df_splits.group_by("role").len().iter_rows()),
            s1_refs_rows=df_s1_refs.height,
        )
        manifest["diagnostics"] = diagnostics
        manifest["checks"] = _check_baselines(config.train_path, config.out_dir, tables)
        diagnostics["cpu_rank_reproducible"] = BUILD_DIAGNOSTICS[
            "cpu_rank_reproducible"
        ]
        manifest["expected_mismatches"] = (
            _expected_warnings(diagnostics, manifest["checks"])
            if config.check_expected
            else []
        )
        shutil.copy2(Path(__file__), config.out_dir / "casmi_eval.py")
        manifest["status"] = "complete"
        LOGGER.info(
            "Evaluation build complete: elapsed_s=%.2f", time.monotonic() - started
        )
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error_type"] = type(error).__name__
        LOGGER.exception("Evaluation build failed; incomplete outputs must not be used")
        raise
    finally:
        manifest["finished_at"] = datetime.now(UTC).isoformat()
        manifest["elapsed_s"] = time.monotonic() - started
        write_manifest(manifest_path, manifest)


if __name__ == "__main__":
    main(Config())

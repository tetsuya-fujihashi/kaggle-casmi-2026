"""Build DB v2's PubChem tier, popularity pool and natural-product table.

Overview:
    The first database (DB v1) read its PubChem tier and popularity pool from
    public Kaggle Datasets that have no generation code. This script rebuilds the
    same three inputs, with the same definitions, from the official downloads
    recorded by download_sources.py:

    1. Extract the needed columns of the PubChem Compound Extras files.
    2. Count substances (distinct SIDs), PubMed articles (distinct PMIDs) and patent
       rows per CID.
    3. Keep compounds with one component, no isotope label, net charge 0, only C, H,
       N, O, P, S, F, Cl, Br and I, and a monoisotopic mass of 150-1250 Da. Strip the
       stereo marks of their SMILES with the rule of the v1 popularity scripts and make
       one tier row per stripped string.
    4. Give each row its representative CID (most substances, then lowest CID), that
       CID's InChIKey first block, the counts summed over the CIDs of the string, the
       natural-product bits (COCONUT 1, LOTUS 2, NPAtlas 4) and the LOTUS reference
       count.
    5. Write popularity rows for train and COCONUT structures (counts summed over the
       CIDs that share the InChIKey first block) and the LOTUS + NPAtlas table.

Inputs:
    The official files named in Config (data/external/) and data/train.parquet.

Outputs:
    data/work/db_v2_inputs/: the tier arrays pc_*.npy, pool_popularity.csv,
    natural_products.parquet, build_inputs_manifest.json and logs/. Column
    extracts are cached in data/work/db_v2_tmp/ and reused by a rerun.

Usage:
    .venv/bin/python -I pipeline/1_build_db/build_inputs.py
"""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import rdkit
from rdkit import Chem, RDLogger

LOGGER = logging.getLogger("build_inputs")
# Only these elements, element counts and no charge sign or dot (one component).
ALLOWED_FORMULA = r"^(?:Cl|Br|C|H|N|O|P|S|F|I|[0-9])+$"
# Carbon is a "C" not followed by "l" (chlorine).
HAS_CARBON = r"C(?:[0-9]|[A-Z]|$)"
ISOTOPE_LABEL = r"\[[0-9]"
STEREO_MARKS = r"[@/\\]"
# The rule of the v1 popularity tables: "[C@@H]" -> "[CH]" -> "C".
BRACKETED_ATOM = r"\[(Cl|Br|B|C|N|O|P|S|F|I)(H[0-9]?)?\]"
MAX_UINT16 = np.iinfo(np.uint16).max


@dataclass
class Config:
    """Paths and settings of one build.

    Attributes:
        pubchem_dir: Directory with the six PubChem Compound Extras files.
        coconut_zip: Official COCONUT lite CSV archive.
        lotus_csv: LOTUS frozen metadata (gzip CSV).
        npatlas_tsv: NPAtlas full download (TSV).
        train_parquet: Competition train file.
        work_dir: Cache for column extracts.
        output_dir: Destination of the three inputs and the manifest.
        mass_min: Lowest monoisotopic mass kept in the tier (inclusive).
        mass_max: Highest monoisotopic mass kept in the tier (exclusive).
        mass_buckets: Number of mass ranges grouped one at a time.
        n_workers: RDKit processes.
        rdkit_chunk: SMILES per RDKit task.
    """

    pubchem_dir: Path = Path("data/external/pubchem_extras_20261207")
    coconut_zip: Path = Path(
        "data/external/coconut_2026-11/coconut_csv_lite-11-2026.zip"
    )
    lotus_csv: Path = Path("data/external/lotus_260413/260413_frozen_metadata.csv.gz")
    npatlas_tsv: Path = Path("data/external/npatlas_202409/NPAtlas_download.tsv")
    train_parquet: Path = Path("data/train.parquet")
    work_dir: Path = Path("data/work/db_v2_tmp")
    output_dir: Path = Path("data/work/db_v2_inputs")
    mass_min: float = 150.0
    mass_max: float = 1250.0
    mass_buckets: int = 16
    n_workers: int = 12
    rdkit_chunk: int = 2_000


def setup_logging(log_dir: Path) -> Path:
    """Log to the console and to a timestamped file.

    Args:
        log_dir: Directory for the log file.

    Returns:
        Path of the log file.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"build_inputs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    LOGGER.propagate = False
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(path)):
        handler.setFormatter(formatter)
        LOGGER.addHandler(handler)
    return path


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file.

    Args:
        path: File to hash.

    Returns:
        Hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def check_inputs(config: Config) -> dict[str, Path]:
    """Name every input file and stop early if one is missing.

    Args:
        config: Build settings.

    Returns:
        Input names mapped to paths.

    Raises:
        FileNotFoundError: If an input is missing.
    """
    names = ("SMILES", "InChI-Key", "Mass", "SID", "PMID", "Patent")
    files = {name: config.pubchem_dir / f"CID-{name}.gz" for name in names}
    files |= {
        "coconut": config.coconut_zip,
        "lotus": config.lotus_csv,
        "npatlas": config.npatlas_tsv,
        "train": config.train_parquet,
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing inputs: {missing}")
    return files


def run_pipeline(commands: list[list[str]], target: Path) -> None:
    """Run shell tools as a pipe and save the last one's output atomically.

    Args:
        commands: Commands from first to last; each reads the previous output.
        target: File that receives the final output.

    Raises:
        RuntimeError: If any command fails.
    """
    temporary = target.with_name(target.name + ".tmp")
    processes: list[subprocess.Popen] = []
    with temporary.open("wb") as handle:
        previous = None
        for index, command in enumerate(commands):
            last = index == len(commands) - 1
            process = subprocess.Popen(
                command,
                stdin=previous,
                stdout=handle if last else subprocess.PIPE,
            )
            if previous is not None:
                previous.close()  # Let the upstream process see a closed pipe.
            previous = process.stdout
            processes.append(process)
        codes = [process.wait() for process in processes]
    if any(codes):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"{target.name}: exit codes {codes} for {commands}")
    temporary.replace(target)


def extract_columns(files: dict[str, Path], work_dir: Path) -> dict[str, Path]:
    """Decompress the needed PubChem columns once; later runs reuse them.

    Patent rows are counted with ``uniq -c`` on the CID column; the counts of
    repeated runs are summed later, so the row order does not matter. CID-SID is
    not fully sorted (3.8 million order breaks on 2026-12-07), so its (CID, SID)
    pairs are kept whole and made unique in load_cid_tables.

    Args:
        files: Input paths from check_inputs.
        work_dir: Cache directory.

    Returns:
        Extract names mapped to TSV paths.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    count_tail = [["uniq", "-c"], ["awk", "-v", "OFS=\t", "{print $2, $1}"]]
    plans = {
        "smiles": (files["SMILES"], [["cut", "-f1,2"]]),
        "ikey": (files["InChI-Key"], [["cut", "-f1,3"]]),
        "mass": (files["Mass"], [["cut", "-f1,2,3"]]),
        "sid": (files["SID"], [["cut", "-f1,2"]]),
        "pmid": (files["PMID"], [["cut", "-f1,2"]]),
        "patent_runs": (files["Patent"], [["cut", "-f1"], *count_tail]),
    }
    targets = {name: work_dir / f"cid_{name}.tsv" for name in plans}

    def extract(name: str) -> str:
        source, tail = plans[name]
        if targets[name].exists():
            return f"{name}: cached"
        started = time.monotonic()
        run_pipeline([["gzip", "-cd", str(source)], *tail], targets[name])
        return f"{name}: {time.monotonic() - started:.0f} s"

    with ThreadPoolExecutor(max_workers=len(plans)) as pool:
        for message in pool.map(extract, plans):
            LOGGER.info("Extracted %s", message)
    return targets


def scan_tsv(path: Path, schema: dict[str, Any]) -> pl.LazyFrame:
    """Scan a headerless TSV without quoting.

    Args:
        path: TSV file.
        schema: Column names and types in file order.

    Returns:
        Lazy frame over the file.
    """
    return pl.scan_csv(
        path, separator="\t", has_header=False, schema=schema, quote_char=None
    )


def pad_counts(counts: np.ndarray, size: int) -> np.ndarray:
    """Store per-CID counts in a uint32 array of the common CID length.

    Args:
        counts: Counts indexed by CID, at most ``size`` long.
        size: Array length (largest CID + 1).

    Returns:
        uint32 counts by CID.

    Raises:
        ValueError: If a count does not fit in uint32.
    """
    if counts.max(initial=0) > np.iinfo(np.uint32).max:
        raise ValueError("A per-CID count overflows uint32")
    array = np.zeros(size, dtype=np.uint32)
    array[: len(counts)] = counts
    return array


def distinct_values_by_cid(path: Path, name: str) -> tuple[np.ndarray, dict[str, int]]:
    """Count the distinct values of each CID in a (CID, value) TSV.

    Rows may repeat far apart, so each pair is packed into one 64-bit number,
    sorted, and counted once. This needs a fixed amount of memory (about 32 bytes
    per row), unlike a hash table.

    Args:
        path: Headerless TSV with a CID column and a value column.
        name: Value name used in the returned counts.

    Returns:
        Counts indexed by CID (largest CID + 1 long) and the row and distinct pair
        totals.

    Raises:
        ValueError: If a field is empty or does not fit in 32 bits.
    """
    df_pairs = scan_tsv(path, {"cid": pl.Int64, name: pl.Int64}).collect()
    totals = {f"{name}_rows": df_pairs.height}
    if df_pairs.height == 0:
        return np.zeros(0, dtype=np.int64), totals | {f"{name}_distinct_pairs": 0}
    if sum(df_pairs.null_count().row(0)):
        raise ValueError(f"{path.name}: empty CID or {name} field")
    low, high = min(df_pairs.min().row(0)), max(df_pairs.max().row(0))
    if low < 0 or high >= 1 << 32:
        raise ValueError(f"{path.name}: CIDs and {name}s must fit in 32 bits")
    keys = df_pairs["cid"].to_numpy().astype(np.uint64)
    keys <<= np.uint64(32)
    keys |= df_pairs[name].to_numpy().astype(np.uint64)
    del df_pairs
    keys.sort()
    first = np.ones(len(keys), dtype=bool)
    first[1:] = keys[1:] != keys[:-1]
    counts = np.bincount((keys[first] >> np.uint64(32)).astype(np.int64))
    return counts, totals | {f"{name}_distinct_pairs": int(first.sum())}


def fixed14(series: pl.Series) -> np.ndarray:
    """Turn 14-character ASCII strings into an S14 array without a Python loop.

    Args:
        series: Strings of exactly 14 bytes, without nulls.

    Returns:
        The same keys as ``S14``.

    Raises:
        ValueError: If a key is not 14 bytes long.
    """
    if series.null_count() or (series.str.len_bytes() != 14).any():
        raise ValueError("Every key must be 14 bytes")
    array = series.rechunk().to_arrow(compat_level=pl.CompatLevel.oldest())
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    if array.type != pa.large_string():
        array = pc.cast(array, pa.large_string())
    offsets = np.frombuffer(array.buffers()[1], dtype=np.int64)
    offsets = offsets[array.offset : array.offset + len(array) + 1]
    data = np.frombuffer(array.buffers()[2], dtype=np.uint8)
    return data[offsets[0] : offsets[-1]].copy().view("S14")


def load_cid_tables(
    extracts: dict[str, Path],
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Read per-CID counts and InChIKey first blocks.

    Args:
        extracts: TSV paths from extract_columns.

    Returns:
        Arrays indexed by CID (``sid``, ``pmid``, ``patent``, ``ik14``) and counts.
    """
    df_keys = (
        scan_tsv(extracts["ikey"], {"cid": pl.Int64, "ikey": pl.String})
        .filter(pl.col("ikey").str.len_bytes() >= 14)
        .select("cid", pl.col("ikey").str.slice(0, 14).alias("ik14"))
        .collect()
    )
    pair_counts: dict[str, int] = {}
    distinct = {}
    for name in ("sid", "pmid"):
        distinct[name], totals = distinct_values_by_cid(extracts[name], name)
        pair_counts |= totals
        LOGGER.info("Counted %s: %s", name, totals)
    df_patent = scan_tsv(
        extracts["patent_runs"], {"cid": pl.Int64, "n": pl.Int64}
    ).collect()
    # Runs of one CID can recur in an unsorted file; the weights sum them.
    patent = np.bincount(
        df_patent["cid"].to_numpy(),
        weights=df_patent["n"].to_numpy().astype(np.float64),
    ).astype(np.int64)
    mass_max = (
        scan_tsv(
            extracts["mass"],
            {"cid": pl.Int64, "formula": pl.String, "mono": pl.Float64},
        )
        .select(pl.col("cid").max())
        .collect()
        .item()
    )
    size = max(
        int(df_keys["cid"].max()) + 1,
        len(distinct["sid"]),
        len(distinct["pmid"]),
        len(patent),
        int(mass_max) + 1,
    )
    ik14 = np.zeros(size, dtype="S14")
    ik14[df_keys["cid"].to_numpy()] = fixed14(df_keys["ik14"])
    tables = {
        "sid": pad_counts(distinct["sid"], size),
        "pmid": pad_counts(distinct["pmid"], size),
        "patent": pad_counts(patent, size),
        "ik14": ik14,
    }
    counts = {
        "cid_array_size": size,
        "cids_with_ikey": df_keys.height,
        **pair_counts,
        "cids_with_sid": int((tables["sid"] > 0).sum()),
        "cids_with_pmid": int((tables["pmid"] > 0).sum()),
        "cids_with_patent": int((tables["patent"] > 0).sum()),
    }
    LOGGER.info("Per-CID tables: %s", counts)
    return tables, counts


def strip_stereo(column: pl.Expr) -> pl.Expr:
    """Remove stereo marks exactly as the v1 popularity scripts did.

    Args:
        column: SMILES strings.

    Returns:
        Stereo-free strings; bare bracket atoms such as ``[CH]`` lose the brackets.
    """
    return column.str.replace_all(STEREO_MARKS, "").str.replace_all(
        BRACKETED_ATOM, "$1"
    )


def tier_candidates(
    extracts: dict[str, Path], config: Config
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Select tier compounds and strip their SMILES.

    Args:
        extracts: TSV paths from extract_columns.
        config: Mass range.

    Returns:
        Rows with ``cid``, ``mono`` and ``stripped``, and filter counts.
    """
    lf_mass = scan_tsv(
        extracts["mass"],
        {"cid": pl.Int64, "formula": pl.String, "mono": pl.Float64},
    )
    df_mass = (
        lf_mass.filter(
            pl.col("formula").str.contains(ALLOWED_FORMULA)
            & pl.col("formula").str.contains(HAS_CARBON)
            & (pl.col("mono") >= config.mass_min)
            & (pl.col("mono") < config.mass_max)
        )
        .select("cid", "mono")
        .collect()
    )
    df_smiles = (
        scan_tsv(extracts["smiles"], {"cid": pl.Int64, "smiles": pl.String})
        .join(df_mass.lazy(), on="cid", how="inner")
        .filter(
            ~pl.col("smiles").str.contains(".", literal=True)
            & ~pl.col("smiles").str.contains(ISOTOPE_LABEL)
        )
        .select("cid", "mono", strip_stereo(pl.col("smiles")).alias("stripped"))
        .filter(pl.col("stripped").str.len_bytes() > 0)
        .collect()
    )
    counts = {
        "cids_in_mass_file": lf_mass.select(pl.len()).collect().item(),
        "cids_formula_and_mass": df_mass.height,
        "cids_kept": df_smiles.height,
    }
    LOGGER.info("Tier filters: %s", counts)
    return df_smiles, counts


def group_tier(
    df_cids: pl.DataFrame, tables: dict[str, np.ndarray], config: Config
) -> pl.DataFrame:
    """Make one row per stripped string, one mass range at a time.

    Stereoisomers share a formula, so their monoisotopic masses are equal and all
    CIDs of a string fall in the same range; ranges are processed in mass order,
    so the result is sorted by mass and then SMILES.

    Args:
        df_cids: Output of tier_candidates.
        tables: Per-CID arrays from load_cid_tables.
        config: Number of mass ranges.

    Returns:
        Columns ``stripped``, ``mass``, ``cid``, ``sid``, ``pmid``, ``patent`` and
        ``n_cids``.
    """
    cids = df_cids["cid"].to_numpy()
    df_cids = df_cids.with_columns(
        pl.Series("n_sid", tables["sid"][cids].astype(np.int64)),
        pl.Series("n_pmid", tables["pmid"][cids].astype(np.int64)),
        pl.Series("n_patent", tables["patent"][cids].astype(np.int64)),
    )
    quantiles = np.quantile(
        df_cids["mono"].to_numpy(), np.linspace(0, 1, config.mass_buckets + 1)
    )
    edges = np.unique(np.concatenate([[config.mass_min], quantiles[1:-1], [np.inf]]))
    parts = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        df_part = df_cids.filter((pl.col("mono") >= low) & (pl.col("mono") < high))
        representative = pl.col("cid").sort_by(
            ["n_sid", "cid"], descending=[True, False]
        )
        parts.append(
            df_part.group_by("stripped")
            .agg(
                representative.first().alias("cid"),
                pl.col("mono")
                .sort_by(["n_sid", "cid"], descending=[True, False])
                .first()
                .alias("mass"),
                pl.col("n_sid").sum().alias("sid"),
                pl.col("n_pmid").sum().alias("pmid"),
                pl.col("n_patent").sum().alias("patent"),
                pl.len().alias("n_cids"),
            )
            .sort(["mass", "stripped"])
        )
    df_tier = pl.concat(parts, rechunk=True)
    LOGGER.info("Tier rows: %s from %s CIDs", df_tier.height, df_cids.height)
    return df_tier


def first_block_rdkit(smiles: list[str]) -> list[str | None]:
    """Return RDKit InChIKey first blocks; None when RDKit cannot read a SMILES.

    Args:
        smiles: SMILES strings.

    Returns:
        First blocks in input order.
    """
    RDLogger.DisableLog("rdApp.*")
    keys: list[str | None] = []
    for value in smiles:
        molecule = Chem.MolFromSmiles(value)
        key = Chem.MolToInchiKey(molecule) if molecule is not None else ""
        keys.append(key[:14] if len(key) >= 14 else None)
    return keys


def flat_smiles_rdkit(smiles: list[str]) -> list[str]:
    """Rewrite SMILES without stereochemistry, keeping unreadable ones as they are.

    Args:
        smiles: SMILES strings.

    Returns:
        RDKit non-isomeric SMILES, or the input when RDKit cannot read it.
    """
    RDLogger.DisableLog("rdApp.*")
    flat = []
    for value in smiles:
        molecule = Chem.MolFromSmiles(value)
        flat.append(
            Chem.MolToSmiles(molecule, isomericSmiles=False)
            if molecule is not None
            else value
        )
    return flat


def map_rdkit(function: Any, values: list[str], config: Config) -> list:
    """Run an RDKit function over chunks in spawned processes.

    Args:
        function: Module-level function taking and returning a list.
        values: Inputs.
        config: Worker count and chunk size.

    Returns:
        Outputs in input order.
    """
    if config.n_workers <= 1:  # Tests and debugging run in this process.
        return function(values)
    chunks = [
        values[start : start + config.rdkit_chunk]
        for start in range(0, len(values), config.rdkit_chunk)
    ]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=config.n_workers, mp_context=context) as pool:
        return [item for chunk in pool.map(function, chunks) for item in chunk]


def natural_product_tables(
    files: dict[str, Path], config: Config
) -> tuple[pl.DataFrame, dict[str, np.ndarray], pl.DataFrame, pl.DataFrame]:
    """Read LOTUS, NPAtlas and COCONUT keys, and build the natural-product table.

    Args:
        files: Input paths.
        config: RDKit settings.

    Returns:
        The natural-product table, sorted key sets by source, COCONUT rows
        (``smiles``, ``ik14``) and LOTUS reference counts (``ik14``,
        ``n_references``) sorted by key.
    """
    df_lotus = (
        pl.read_csv(
            files["lotus"],
            columns=["structure_inchikey", "structure_smiles_2D", "reference_doi"],
            infer_schema=False,
        )
        .filter(pl.col("structure_inchikey").str.len_bytes() >= 14)
        .with_columns(pl.col("structure_inchikey").str.slice(0, 14).alias("ik14"))
        .group_by("ik14", maintain_order=True)
        .agg(
            pl.col("structure_smiles_2D").drop_nulls().first().alias("lotus_smiles"),
            pl.col("reference_doi").drop_nulls().n_unique().alias("n_references"),
        )
    )
    df_npatlas = (
        pl.read_csv(
            files["npatlas"],
            separator="\t",
            columns=["compound_inchikey", "compound_smiles"],
            infer_schema=False,
            quote_char=None,
        )
        .filter(pl.col("compound_inchikey").str.len_bytes() >= 14)
        .with_columns(pl.col("compound_inchikey").str.slice(0, 14).alias("ik14"))
        .group_by("ik14", maintain_order=True)
        .agg(pl.col("compound_smiles").drop_nulls().first().alias("npatlas_smiles"))
    )
    with (
        zipfile.ZipFile(files["coconut"]) as archive,
        archive.open("coconut_csv_lite-11-2026.csv") as handle,
    ):
        df_coconut = pl.read_csv(
            handle.read(),
            columns=["canonical_smiles", "standard_inchi_key"],
            infer_schema=False,
        )
    df_coconut = df_coconut.select(
        pl.col("canonical_smiles").alias("smiles"),
        pl.when(pl.col("standard_inchi_key").str.len_bytes() >= 14)
        .then(pl.col("standard_inchi_key").str.slice(0, 14))
        .alias("ik14"),
    ).filter(pl.col("smiles").is_not_null())
    df_np = (
        df_lotus.join(df_npatlas, on="ik14", how="full", coalesce=True)
        .select(
            "ik14",
            pl.coalesce("lotus_smiles", "npatlas_smiles").alias("raw_smiles"),
            pl.col("ik14").is_in(df_lotus["ik14"].implode()).alias("in_lotus"),
            pl.col("ik14").is_in(df_npatlas["ik14"].implode()).alias("in_npatlas"),
            pl.col("n_references").cast(pl.Int32),
        )
        .filter(pl.col("raw_smiles").is_not_null())
        .sort("ik14")
    )
    flat = map_rdkit(flat_smiles_rdkit, df_np["raw_smiles"].to_list(), config)
    df_np = df_np.with_columns(pl.Series("smiles", flat)).select(
        "ik14", "smiles", "in_lotus", "in_npatlas", "n_references"
    )
    key_sets = {
        "coconut": np.unique(fixed14(df_coconut["ik14"].drop_nulls())),
        "lotus": np.unique(fixed14(df_lotus["ik14"])),
        "npatlas": np.unique(fixed14(df_npatlas["ik14"])),
    }
    LOGGER.info(
        "Natural-product table: %s rows; keys coconut=%s lotus=%s npatlas=%s",
        df_np.height,
        *(len(key_sets[name]) for name in ("coconut", "lotus", "npatlas")),
    )
    df_references = df_lotus.select("ik14", "n_references").sort("ik14")
    return df_np, key_sets, df_coconut, df_references


def in_sorted(keys: np.ndarray, sorted_keys: np.ndarray) -> np.ndarray:
    """Tell which keys occur in a sorted key array.

    Args:
        keys: Keys to look up (``S14``).
        sorted_keys: Sorted unique keys (``S14``).

    Returns:
        Boolean mask; empty keys never match.
    """
    if len(sorted_keys) == 0:
        return np.zeros(len(keys), dtype=bool)
    index = np.minimum(np.searchsorted(sorted_keys, keys), len(sorted_keys) - 1)
    return (sorted_keys[index] == keys) & (keys != b"")


def membership_bits(keys: np.ndarray, key_sets: dict[str, np.ndarray]) -> np.ndarray:
    """Combine COCONUT (1), LOTUS (2) and NPAtlas (4) membership.

    Args:
        keys: InChIKey first blocks (``S14``).
        key_sets: Sorted keys by source.

    Returns:
        uint8 bits.
    """
    bits = np.zeros(len(keys), dtype=np.uint8)
    for bit, name in ((1, "coconut"), (2, "lotus"), (4, "npatlas")):
        bits |= in_sorted(keys, key_sets[name]).astype(np.uint8) * np.uint8(bit)
    return bits


def lotus_reference_counts(keys: np.ndarray, df_references: pl.DataFrame) -> np.ndarray:
    """Look up LOTUS reference counts by InChIKey first block.

    Args:
        keys: InChIKey first blocks (``S14``).
        df_references: LOTUS ``ik14`` and ``n_references``, sorted by key.

    Returns:
        uint16 counts, 0 when absent, capped at 65,535.
    """
    lotus_keys = fixed14(df_references["ik14"])
    lotus_counts = df_references["n_references"].to_numpy().astype(np.int64)
    if len(lotus_keys) == 0:
        return np.zeros(len(keys), dtype=np.uint16)
    index = np.minimum(np.searchsorted(lotus_keys, keys), len(lotus_keys) - 1)
    hit = (lotus_keys[index] == keys) & (keys != b"")
    counts = np.where(hit, lotus_counts[index], 0)
    return np.minimum(counts, MAX_UINT16).astype(np.uint16)


def log_counts(values: np.ndarray) -> np.ndarray:
    """Return ln(1 + n) as float16, the v1 storage type.

    Args:
        values: Non-negative counts.

    Returns:
        float16 logs.
    """
    return np.log1p(values.astype(np.float64)).astype(np.float16)


def write_tier(
    df_tier: pl.DataFrame,
    tables: dict[str, np.ndarray],
    key_sets: dict[str, np.ndarray],
    df_references: pl.DataFrame,
    output_dir: Path,
) -> dict[str, int]:
    """Write the aligned tier arrays and check their layout.

    Args:
        df_tier: Output of group_tier.
        tables: Per-CID arrays.
        key_sets: Sorted keys by natural-product source.
        df_references: LOTUS reference counts sorted by key.
        output_dir: Destination.

    Returns:
        Row and annotation counts.

    Raises:
        ValueError: If the arrays break the layout of DB.md section 4.
    """
    array = df_tier["stripped"].to_arrow(compat_level=pl.CompatLevel.oldest())
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    if array.type != pa.large_string():
        array = pc.cast(array, pa.large_string())
    raw_offsets = np.frombuffer(array.buffers()[1], dtype=np.int64)
    raw_offsets = raw_offsets[array.offset : array.offset + len(array) + 1]
    smiles = np.frombuffer(array.buffers()[2], dtype=np.uint8)[
        raw_offsets[0] : raw_offsets[-1]
    ]
    offsets = raw_offsets - raw_offsets[0]
    cids = df_tier["cid"].to_numpy()
    ik14 = tables["ik14"][cids]
    arrays = {
        "mass": df_tier["mass"].to_numpy().astype(np.float64),
        "off": offsets.astype(np.int64),
        "smiles": smiles,
        "ik14": ik14,
        "cid": cids.astype(np.int32),
        "lsid": log_counts(df_tier["sid"].to_numpy()),
        "lpmid": log_counts(df_tier["pmid"].to_numpy()),
        "lpatent": log_counts(df_tier["patent"].to_numpy()),
        "np": membership_bits(ik14, key_sets),
        "lotus_refs": lotus_reference_counts(ik14, df_references),
    }
    if np.any(np.diff(arrays["mass"]) < 0) or np.any(np.diff(arrays["off"]) <= 0):
        raise ValueError("Tier masses must be sorted and SMILES non-empty")
    if smiles.size and smiles.max() >= 128:
        raise ValueError("Tier SMILES must be ASCII")
    if np.any(cids > np.iinfo(np.int32).max):
        raise ValueError("A CID overflows int32")
    for name, values in arrays.items():
        np.save(output_dir / f"pc_{name}.npy", values, allow_pickle=False)
    counts = {
        "tier_rows": len(cids),
        "tier_rows_with_ik14": int((ik14 != b"").sum()),
        "tier_rows_with_sid": int((df_tier["sid"] > 0).sum()),
        "tier_rows_with_pmid": int((df_tier["pmid"] > 0).sum()),
        "tier_rows_with_patent": int((df_tier["patent"] > 0).sum()),
        "tier_rows_np_any": int((arrays["np"] > 0).sum()),
        "tier_rows_lotus_refs": int((arrays["lotus_refs"] > 0).sum()),
        "tier_cids": int(df_tier["n_cids"].sum()),
    }
    LOGGER.info("Wrote tier arrays: %s", counts)
    return counts


def popularity_by_key(
    keys: np.ndarray, tables: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Sum counts over all CIDs that share each InChIKey first block.

    Args:
        keys: Sorted unique first blocks to annotate (``S14``).
        tables: Per-CID arrays.

    Returns:
        ``cid`` (most substances, then lowest CID; 0 if none) and the summed
        ``sid``, ``pmid`` and ``patent`` per key, in the order of ``keys``.
    """
    if len(keys) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return {name: empty for name in ("cid", "sid", "pmid", "patent")}
    all_keys = tables["ik14"]
    position = np.minimum(np.searchsorted(keys, all_keys), len(keys) - 1)
    hit = (keys[position] == all_keys) & (all_keys != b"")
    cids = np.flatnonzero(hit)
    slots = position[hit]
    result = {
        name: np.bincount(
            slots, weights=tables[name][cids].astype(np.float64), minlength=len(keys)
        ).astype(np.int64)
        for name in ("sid", "pmid", "patent")
    }
    # Representative: sort by slot, then most substances, then lowest CID.
    order = np.lexsort((cids, -tables["sid"][cids].astype(np.int64), slots))
    first = np.ones(len(order), dtype=bool)
    first[1:] = slots[order][1:] != slots[order][:-1]
    representative = np.zeros(len(keys), dtype=np.int64)
    representative[slots[order][first]] = cids[order][first]
    result["cid"] = representative
    return result


def write_pool(
    files: dict[str, Path],
    df_coconut: pl.DataFrame,
    tables: dict[str, np.ndarray],
    key_sets: dict[str, np.ndarray],
    config: Config,
) -> dict[str, int]:
    """Write popularity rows for train and COCONUT structures.

    Rows follow the columns of the v1 ``pool_popularity.csv``. A structure in
    COCONUT has ``np_coconut = 1`` and is read as a COCONUT row by build_db.py;
    every other row is a train structure.

    Args:
        files: Input paths.
        df_coconut: COCONUT ``smiles`` and ``ik14``.
        tables: Per-CID arrays.
        key_sets: Sorted keys by natural-product source.
        config: Output directory and RDKit settings.

    Returns:
        Row counts.
    """
    train_smiles = (
        pl.read_parquet(files["train"], columns=["normalized_smiles"])
        .get_column("normalized_smiles")
        .drop_nulls()
        .unique()
        .sort()
        .to_list()
    )
    train_keys = map_rdkit(first_block_rdkit, train_smiles, config)
    df_train = pl.DataFrame(
        {"smiles": train_smiles, "ik14": train_keys},
        schema={"smiles": pl.String, "ik14": pl.String},
    ).with_columns(pl.lit(True).alias("from_train"))
    df_extra = df_coconut.filter(
        pl.col("ik14").is_null() | ~pl.col("ik14").is_in(df_train["ik14"].implode())
    ).with_columns(pl.lit(False).alias("from_train"))
    df_pool = (
        pl.concat([df_train, df_extra.select(df_train.columns)])
        .unique(subset=["smiles"], keep="first", maintain_order=True)
        .with_row_index("row")
    )
    with_key = df_pool.filter(pl.col("ik14").is_not_null())
    keys = fixed14(with_key["ik14"])
    unique_keys = np.unique(keys)
    popularity = popularity_by_key(unique_keys, tables)
    slot = np.searchsorted(unique_keys, keys)
    bits = membership_bits(keys, key_sets)
    df_counts = pl.DataFrame(
        {
            "row": with_key["row"],
            "pubchem_cid": popularity["cid"][slot],
            "log1p_substances": np.log1p(popularity["sid"][slot].astype(np.float64)),
            "log1p_pubmed": np.log1p(popularity["pmid"][slot].astype(np.float64)),
            "log1p_patents": np.log1p(popularity["patent"][slot].astype(np.float64)),
            "np_coconut": (bits & 1 > 0).astype(np.int64),
            "np_lotus": (bits & 2 > 0).astype(np.int64),
            "np_npatlas": (bits & 4 > 0).astype(np.int64),
        }
    )
    df_out = (
        df_pool.join(df_counts, on="row", how="left")
        .with_columns(
            pl.col("pubchem_cid").fill_null(0),
            pl.col("log1p_substances", "log1p_pubmed", "log1p_patents").fill_null(0.0),
            pl.col("np_lotus", "np_npatlas").fill_null(0),
            # A COCONUT row stays a COCONUT row even without a readable key.
            pl.when(~pl.col("from_train"))
            .then(1)
            .otherwise(pl.col("np_coconut").fill_null(0))
            .alias("np_coconut"),
        )
        .select(
            "smiles",
            "pubchem_cid",
            "log1p_substances",
            "log1p_pubmed",
            "log1p_patents",
            "np_coconut",
            "np_lotus",
            "np_npatlas",
        )
    )
    df_out.write_csv(config.output_dir / "pool_popularity.csv")
    counts = {
        "pool_rows": df_out.height,
        "pool_train_rows": int(df_pool["from_train"].sum()),
        "pool_coconut_rows": int((df_out["np_coconut"] == 1).sum()),
        "pool_rows_with_cid": int((df_out["pubchem_cid"] > 0).sum()),
        "pool_train_without_key": int(
            df_pool.filter(pl.col("from_train") & pl.col("ik14").is_null()).height
        ),
    }
    LOGGER.info("Wrote pool_popularity.csv: %s", counts)
    return counts


def source_records(files: dict[str, Path]) -> dict[str, Any]:
    """Collect the download records of the inputs and hash train.

    Args:
        files: Input paths.

    Returns:
        Per-input path, size and checksums.
    """
    records: dict[str, Any] = {}
    for name, path in files.items():
        entry: dict[str, Any] = {"path": str(path), "bytes": path.stat().st_size}
        record_path = path.parent / "SOURCES.json"
        if record_path.exists():
            listed = json.loads(record_path.read_text())["files"].get(path.name, {})
            entry |= {
                key: listed.get(key)
                for key in ("url", "sha256", "md5", "last_modified", "retrieved_at")
            }
        else:
            entry["sha256"] = sha256_file(path)
        records[name] = entry
    return records


def main(config: Config) -> None:
    """Build the three DB v2 inputs and their manifest.

    Args:
        config: Build settings.
    """
    started = time.monotonic()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = setup_logging(config.output_dir / "logs")
    LOGGER.info("Settings: %s", asdict(config))
    LOGGER.info("Log file: %s", log_path)
    files = check_inputs(config)
    extracts = extract_columns(files, config.work_dir)
    tables, counts = load_cid_tables(extracts)
    df_np, key_sets, df_coconut, df_references = natural_product_tables(files, config)
    df_np.write_parquet(config.output_dir / "natural_products.parquet")
    counts["np_table_rows"] = df_np.height
    del df_np
    df_cids, filter_counts = tier_candidates(extracts, config)
    counts |= filter_counts
    df_tier = group_tier(df_cids, tables, config)
    del df_cids
    counts |= write_tier(df_tier, tables, key_sets, df_references, config.output_dir)
    del df_tier
    counts |= write_pool(files, df_coconut, tables, key_sets, config)
    manifest = {
        "kind": "db_v2_inputs",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {key: str(value) for key, value in asdict(config).items()},
        "inputs": source_records(files),
        "counts": counts,
        "versions": {
            "python": sys.version,
            "rdkit": rdkit.__version__,
            "polars": pl.__version__,
            "pyarrow": pa.__version__,
            "numpy": np.__version__,
        },
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_s": round(time.monotonic() - started, 1),
        "outputs": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in sorted(config.output_dir.iterdir())
            if path.is_file() and path.name != "build_inputs_manifest.json"
        },
    }
    (config.output_dir / "build_inputs_manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n"
    )
    LOGGER.info("Done in %.0f s: %s", manifest["elapsed_s"], counts)


if __name__ == "__main__":
    main(Config())

"""Merge one run's review outputs into a bundle for casmi_review.html.

Overview:
    casmi_eval.write_outputs (pipeline/2_build_eval) writes, for each run, a
    review-only report (report_<run>.json, plus report_<run>_G.json when the
    class 3 condition ran) and the review records (records_review_<run>.parquet).
    This script pairs the two and adds what the page shows: panel, formula rank and
    similarity facts from the records, candidate formulas and Tanimoto
    similarities to the answer computed with RDKit, and the base run's top 25
    when its outputs are given. Lock records are never read.

Inputs:
    The run's predictions folder and, optionally, the base run's folder.

Outputs:
    review_<run>.json.gz in the predictions folder, or the path given with --out.

Usage:
    .venv/bin/python -I tools/review/build_review.py RUN PREDICTIONS_DIR
        [--base-dir BASE_PREDICTIONS_DIR] [--out PATH]
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import polars as pl
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

LOGGER = logging.getLogger("build_review")
FORMAT = "casmi-review-v1"
REGIME_TO_CONDITION = {"A": "S1", "B": "S2"}
LOSS_NAMES = ("absent", "window", "top25", "formula", "isomer")
GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)


def regime_conditions(molecule: dict[str, Any], is_g: bool) -> list[tuple[str, dict]]:
    """List (condition, result) pairs of one report molecule.

    The class 3 report stores condition G in regime B and leaves regime A empty.

    Args:
        molecule: Report molecule with ``regimes``.
        is_g: Whether the report holds the class 3 condition.

    Returns:
        Pairs for the regimes that belong to the report's conditions.
    """
    regimes = molecule["regimes"]
    if is_g:
        return [("G", regimes["B"])] if "B" in regimes else []
    return [
        (REGIME_TO_CONDITION[regime], result)
        for regime, result in regimes.items()
        if regime in REGIME_TO_CONDITION
    ]


@lru_cache(maxsize=200_000)
def molecule_facts(smiles: str) -> tuple[str | None, Any]:
    """Return the RDKit formula and Morgan fingerprint of one SMILES.

    Args:
        smiles: Candidate or truth SMILES.

    Returns:
        The formula and the radius-2, 4096-bit fingerprint, or ``(None, None)``
        when RDKit cannot parse the SMILES.
    """
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    return rdMolDescriptors.CalcMolFormula(mol), GENERATOR.GetFingerprint(mol)


def candidate_rows(
    top25: list[dict[str, Any]],
    truth_key: str,
    truth_formula: str | None,
    truth_fp: Any,
) -> list[dict[str, Any]]:
    """Describe ranked candidates against the truth.

    Args:
        top25: Report candidates with ``key`` and ``smiles``.
        truth_key: Official key of the truth.
        truth_formula: RDKit formula of the truth.
        truth_fp: Morgan fingerprint of the truth.

    Returns:
        One dictionary per candidate with formula match and similarity.
    """
    rows = []
    for item in top25:
        formula, fingerprint = molecule_facts(item["smiles"])
        similarity = None
        if fingerprint is not None and truth_fp is not None:
            similarity = round(DataStructs.TanimotoSimilarity(truth_fp, fingerprint), 4)
        rows.append(
            {
                "key": item.get("key"),
                "smiles": item["smiles"],
                "truth": item.get("key") == truth_key,
                "formula": formula,
                "same_formula": formula is not None and formula == truth_formula,
                "tanimoto": similarity,
                **({"source": item["source"]} if "source" in item else {}),
            }
        )
    return rows


def compact_spectra(spectra: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round peak values to keep the bundle small.

    Args:
        spectra: Report spectra with precursor, adduct, polarity and peaks.

    Returns:
        The same spectra with rounded m/z and relative intensities.
    """
    return [
        {
            "precursor": round(float(spectrum["precursor"]), 4),
            "adduct": spectrum["adduct"],
            "polarity": spectrum["polarity"],
            "peaks": [
                [round(float(mz), 4), round(float(intensity), 5)]
                for mz, intensity in spectrum["peaks"]
            ],
        }
        for spectrum in spectra
    ]


def read_run(folder: Path, run_id: str) -> dict[str, Any]:
    """Read one run's reports and review records from its predictions folder.

    Args:
        folder: Folder holding the outputs of casmi_eval.write_outputs.
        run_id: Run identifier used in the file names.

    Returns:
        The main report, the class 3 report (or None) and the review records
        (or None).

    Raises:
        FileNotFoundError: If the main report is missing.
        ValueError: If the report or the records hold more than review rows.
    """
    path = folder / f"report_{run_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("subset", "review") != "review":
        raise ValueError(f"{path} is not a review report")
    g_path = folder / f"report_{run_id}_G.json"
    report_g = (
        json.loads(g_path.read_text(encoding="utf-8")) if g_path.is_file() else None
    )
    records_path = folder / f"records_review_{run_id}.parquet"
    records = pl.read_parquet(records_path) if records_path.is_file() else None
    if (
        records is not None
        and not records["subset"].eq("review").fill_null(False).all()
    ):
        raise ValueError(f"{records_path} holds rows outside the review subset")
    return {"report": report, "report_g": report_g, "records": records}


def align(report: dict[str, Any], records: pl.DataFrame | None, is_g: bool) -> list:
    """Pair report molecules with their (panel, key, molecule_id) identity.

    The report builder emits molecules sorted by (panel, key, molecule_id) over
    the same records, so sorting the records' identities restores the pairing.

    Args:
        report: Inspector report.
        records: Review records of the same run, or None.
        is_g: Whether the report holds the class 3 condition.

    Returns:
        A list of (identity, molecule) pairs; identity is None without records.

    Raises:
        ValueError: If the keys disagree after sorting.
    """
    molecules = report["molecules"]
    if records is None:
        return [(None, molecule) for molecule in molecules]
    frame = records.filter((pl.col("condition") == "G") == is_g)
    identities = sorted(
        set(frame.select("panel", "key", "molecule_id").iter_rows()),
    )
    if len(identities) != len(molecules):
        raise ValueError("Report and records disagree on the number of molecules")
    for (_, key, _), molecule in zip(identities, molecules, strict=True):
        if key != molecule["metric_key"]:
            raise ValueError("Report and records disagree on molecule order")
    return list(zip(identities, molecules, strict=True))


def base_tops(base: dict[str, Any] | None) -> dict[tuple[str, str, str], list]:
    """Index the base run's top 25 by (condition, panel, key).

    Args:
        base: Output of :func:`read_run` for the base run, or None.

    Returns:
        A mapping to the base run's candidate list.
    """
    if base is None or base["records"] is None:
        return {}
    index = {}
    for report, is_g in ((base["report"], False), (base["report_g"], True)):
        if report is None:
            continue
        for identity, molecule in align(report, base["records"], is_g):
            panel, key, _ = identity
            for condition, result in regime_conditions(molecule, is_g):
                if result.get("top25"):
                    index[(condition, panel, key)] = result["top25"]
    return index


def build_bundle(
    run: dict[str, Any],
    base: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge one run's reports, records and base candidates into a bundle.

    Args:
        run: Output of :func:`read_run` for the run.
        base: Output of :func:`read_run` for the base run, or None.

    Returns:
        The review bundle dictionary.
    """
    report = run["report"]
    records = run["records"]
    record_rows = {}
    if records is not None:
        for row in records.iter_rows(named=True):
            record_rows[(row["condition"], row["panel"], row["key"])] = row
    previous = base_tops(base)
    molecules: dict[tuple[str, str], dict[str, Any]] = {}
    for source, is_g in ((report, False), (run["report_g"], True)):
        if source is None:
            continue
        for identity, molecule in align(source, records, is_g):
            panel, key, molecule_id = identity or ("?", molecule["metric_key"], None)
            entry = molecules.get((panel, key))
            truth_smiles = molecule["truth_smiles"]
            truth_formula, truth_fp = molecule_facts(truth_smiles)
            if entry is None:
                strata = molecule.get("added", {}).get("strata", {})
                entry = {
                    "id": f"{panel}:{key}",
                    "key": key,
                    "molecule_id": molecule_id,
                    "panel": panel,
                    "truth": {"smiles": truth_smiles, "formula": truth_formula},
                    "facts": {
                        "mass": strata.get("mass"),
                        "adducts": strata.get("adducts"),
                        "n_spectra": strata.get("n_spectra"),
                        "np_score": strata.get("np_score"),
                        "truth_refs": strata.get("truth_refs"),
                    },
                    "spectra": compact_spectra(molecule.get("spectra", [])),
                    "results": {},
                }
                molecules[(panel, key)] = entry
            base_rank = molecule.get("added", {}).get("base_rank", {})
            for condition, result in regime_conditions(molecule, is_g):
                regime = "A" if condition == "S1" else "B"
                row = record_rows.get((condition, panel, key))
                if row is None and not result.get("top25"):
                    continue
                if row is not None:
                    entry["facts"].update(
                        {
                            "mode": row["mode"],
                            "nn_public": row["nn_public"],
                            "scaffold_in_train": row["scaffold_in_train"],
                        }
                    )
                base_top = previous.get((condition, panel, key))
                entry["results"][condition] = {
                    "rank": result.get("rank") or None,
                    **({"p3": result["p3"]} if "p3" in result else {}),
                    "base_rank": base_rank.get(regime),
                    "has_base": regime in base_rank,
                    "formula_rank": row["formula_rank"] if row else None,
                    "in_db": row["in_db"] if row else None,
                    "in_window": row["in_window"]
                    if row
                    else molecule.get("truth_in_window"),
                    "pool": row["n_candidates"] if row else molecule.get("pool"),
                    "n_same_formula": row["n_same_formula"] if row else None,
                    "top1_tanimoto": row["top1_tanimoto"] if row else None,
                    "best_tanimoto": row["best_tanimoto_top25"] if row else None,
                    "loss": (
                        {name: row[f"loss_{name}"] for name in LOSS_NAMES}
                        if row
                        else molecule.get("added", {}).get("loss")
                    ),
                    "top": candidate_rows(
                        result.get("top25", []), key, truth_formula, truth_fp
                    ),
                    "base_top": (
                        candidate_rows(base_top, key, truth_formula, truth_fp)
                        if base_top
                        else None
                    ),
                }
    ordered = sorted(molecules.values(), key=lambda m: (m["panel"], m["key"]))
    return {
        "format": FORMAT,
        "run_id": report["run_id"],
        "base_run": report.get("base_run"),
        "subset": report.get("subset", "review"),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "molecules": ordered,
    }


def write_bundle(bundle: dict[str, Any], path: Path) -> None:
    """Write a bundle as gzip JSON, replacing any earlier file atomically.

    Args:
        bundle: Review bundle.
        path: Destination path ending in ``.json.gz``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    payload = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=6) as handle:
        handle.write(payload)
    temporary.replace(path)


@dataclass
class Config:
    """Inputs and output of one bundle.

    Attributes:
        run_id: Run to bundle, as in its file names.
        predictions_dir: Folder with the run's report and review records.
        base_dir: Folder with the base run's outputs; None leaves out its top 25.
        out_path: Bundle to write; None writes review_<run>.json.gz into
            predictions_dir.
    """

    run_id: str
    predictions_dir: Path
    base_dir: Path | None = None
    out_path: Path | None = None


def parse_args(argv: list[str] | None = None) -> Config:
    """Read the command line.

    Args:
        argv: Arguments without the program name; None reads sys.argv.

    Returns:
        The bundle settings.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_id")
    parser.add_argument("predictions_dir", type=Path)
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--out", type=Path, dest="out_path")
    return Config(**vars(parser.parse_args(argv)))


def main(config: Config) -> Path:
    """Build and write one bundle.

    Args:
        config: Bundle settings.

    Returns:
        Path of the written bundle.

    Raises:
        ValueError: If a base folder is given but the report names no base run.
    """
    run = read_run(config.predictions_dir, config.run_id)
    base_run = run["report"].get("base_run")
    base = None
    if config.base_dir is not None:
        if not base_run:
            raise ValueError("The report names no base run")
        base = read_run(config.base_dir, base_run)
    bundle = build_bundle(run, base)
    path = config.out_path or (
        config.predictions_dir / f"review_{config.run_id}.json.gz"
    )
    write_bundle(bundle, path)
    LOGGER.info(
        "%s: %d molecules, base %s",
        path,
        len(bundle["molecules"]),
        base_run if base else "not given",
    )
    return path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main(parse_args())

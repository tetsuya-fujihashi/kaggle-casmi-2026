"""Write the invented demo bundle that casmi_review.html can open.

Overview:
    The demo shows the review page without any competition data. Six well-known
    plant compounds stand in for the answers, the candidates are isomers with the
    same formula, and each spectrum is calculated from the exact mass with a fixed
    list of neutral losses and fixed intensities. Ranks, panels, pool sizes and
    scores are invented. A made-up report and review records of two runs, "demo"
    and its base "demo_base", go through build_review.build_bundle, so the demo
    has the same format as a real bundle.

Inputs:
    None. casmi_eval.py (pipeline/2_build_eval) gives the official keys and the
    split of each lost point.

Outputs:
    tools/review/demo/review_demo.json

Usage:
    .venv/bin/python -I tools/review/make_demo.py
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import polars as pl
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOGGER = logging.getLogger("make_demo")
CREATED_AT = "2026-12-24T00:00:00+00:00"
NOTE = (
    "作り物の見本。有名な植物成分6種を正解に見立て、候補は同じ組成式の異性体、"
    "スペクトルは正確な質量から計算した。順位や点は決めた値で、競技のデータは含まない。"
)
COMPOUNDS = {
    # C15H10O7
    "quercetin": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "morin": "O=c1c(O)c(-c2ccc(O)cc2O)oc2cc(O)cc(O)c12",
    "robinetin": "O=c1c(O)c(-c2cc(O)c(O)c(O)c2)oc2cc(O)ccc12",
    # C15H10O6
    "luteolin": "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "kaempferol": "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "fisetin": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)ccc12",
    "scutellarein": "O=c1cc(-c2ccc(O)cc2)oc2cc(O)c(O)c(O)c12",
    # C15H10O5
    "apigenin": "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "genistein": "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12",
    "baicalein": "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12",
    "galangin": "O=c1c(O)c(-c2ccccc2)oc2cc(O)cc(O)c12",
    "emodin": "Cc1cc(O)c2c(c1)C(=O)c1cc(O)cc(O)c1C2=O",
    "aloe-emodin": "O=C1c2cccc(O)c2C(=O)c2c(O)cc(CO)cc21",
    # C10H10O4
    "ferulic acid": "COc1cc(/C=C/C(=O)O)ccc1O",
    "isoferulic acid": "COc1ccc(/C=C/C(=O)O)cc1O",
    "methyl caffeate": "COC(=O)/C=C/c1ccc(O)c(O)c1",
    # C10H8O4
    "scopoletin": "COc1cc2ccc(=O)oc2cc1O",
    "isoscopoletin": "COc1cc2oc(=O)ccc2cc1O",
    "4-methylesculetin": "Cc1cc(=O)oc2cc(O)c(O)cc12",
}
ADDUCT_SHIFT = {"[M+H]+": 1.007276, "[M-H]-": -1.007276}
# Neutral losses (H2O, CO, C2H2O, CO2, H2O + CO, 2 CO) and their fixed intensities.
LOSSES = (0.0, 18.010565, 27.994915, 42.010565, 43.989829, 46.005480, 55.989830)
INTENSITIES = (0.18, 0.42, 1.0, 0.27, 0.55, 0.36, 0.21)
LOSS_NAMES = ("absent", "window", "top25", "formula", "isomer")


@dataclass(frozen=True)
class DemoMolecule:
    """One invented query.

    Attributes:
        molecule_id: Identifier shown on the page.
        panel: Evaluation panel it pretends to belong to.
        answer: Name of the compound used as the answer.
        adducts: Adducts of its calculated spectra.
        lists: Condition mapped to the ranked names of the run and of its base.
        pool: Invented number of candidates in the mass window.
        np_score: Invented natural-product score.
        truth_refs: Invented number of reference spectra of the answer.
        nn_public: Invented similarity to the nearest public structure.
    """

    molecule_id: str
    panel: str
    answer: str
    adducts: tuple[str, ...]
    lists: dict[str, tuple[tuple[str, ...], tuple[str, ...]]]
    pool: int
    np_score: float
    truth_refs: int
    nn_public: float


QUERCETIN = ("quercetin", "morin", "robinetin")
LUTEOLIN = ("luteolin", "kaempferol", "fisetin", "scutellarein")
KAEMPFEROL_FIRST = ("kaempferol", "luteolin", "fisetin", "scutellarein")
MOLECULES = (
    DemoMolecule(
        "demo-01",
        "A",
        "quercetin",
        ("[M+H]+", "[M-H]-"),
        {
            "S1": (QUERCETIN, ("morin", "quercetin", "robinetin")),
            "S2": (("morin", "quercetin", "robinetin"),) * 2,
        },
        214,
        1.9,
        5,
        0.82,
    ),
    DemoMolecule(
        "demo-02",
        "A",
        "luteolin",
        ("[M+H]+", "[M-H]-"),
        {"S1": (LUTEOLIN, LUTEOLIN), "S2": (KAEMPFEROL_FIRST, LUTEOLIN)},
        268,
        2.1,
        3,
        0.77,
    ),
    DemoMolecule(
        "demo-03",
        "B",
        "isoferulic acid",
        ("[M+H]+",),
        {
            "S2": (
                ("ferulic acid", "isoferulic acid", "methyl caffeate"),
                ("ferulic acid", "methyl caffeate", "isoferulic acid"),
            )
        },
        331,
        1.2,
        0,
        0.68,
    ),
    DemoMolecule(
        "demo-04",
        "B",
        "scopoletin",
        ("[M+H]+",),
        {"S2": (("scopoletin", "isoscopoletin", "4-methylesculetin"),) * 2},
        187,
        1.6,
        0,
        0.71,
    ),
    DemoMolecule(
        "demo-05",
        "T",
        "apigenin",
        ("[M+H]+", "[M-H]-"),
        {
            "S2": (
                ("genistein", "baicalein", "apigenin", "galangin", "emodin"),
                ("genistein", "galangin", "baicalein", "emodin", "apigenin"),
            )
        },
        296,
        1.8,
        1,
        0.64,
    ),
    DemoMolecule(
        "demo-06",
        "T",
        "galangin",
        ("[M+H]+",),
        {"S2": (("apigenin", "genistein", "baicalein", "emodin", "aloe-emodin"),) * 2},
        296,
        1.7,
        1,
        0.59,
    ),
)


@dataclass
class Config:
    """Output of the demo.

    Attributes:
        out_path: File to write.
    """

    out_path: Path = HERE / "demo/review_demo.json"


def import_by_path(name: str, path: Path) -> ModuleType:
    """Import a script by path under a private module name.

    Args:
        name: Module name to register.
        path: Script to import.

    Returns:
        The imported module.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def calculated_spectra(
    smiles: str, adducts: tuple[str, ...], offset: int
) -> list[dict[str, Any]]:
    """Calculate one spectrum per adduct from the exact mass.

    Args:
        smiles: Structure of the answer.
        adducts: Adducts to calculate.
        offset: Rotation of the fixed intensities, so spectra differ.

    Returns:
        Spectra in the report format, intensities scaled to a maximum of 1.
    """
    mass = Descriptors.ExactMolWt(Chem.MolFromSmiles(smiles))
    spectra = []
    for number, adduct in enumerate(adducts):
        precursor = mass + ADDUCT_SHIFT[adduct]
        shift = offset + 2 * number
        peaks = [
            [round(precursor - loss, 4), INTENSITIES[(i + shift) % len(INTENSITIES)]]
            for i, loss in enumerate(LOSSES)
        ]
        top = max(intensity for _, intensity in peaks)
        spectra.append(
            {
                "precursor": round(precursor, 4),
                "adduct": adduct,
                "polarity": "positive" if adduct.endswith("+") else "negative",
                "peaks": sorted([mz, round(v / top, 4)] for mz, v in peaks),
            }
        )
    return spectra


def ranked_list(
    names: tuple[str, ...], truth_key: str, ce: ModuleType, br: ModuleType
) -> dict[str, Any]:
    """Describe one ranked list against the answer, as casmi_eval's records do.

    Args:
        names: Ranked compound names.
        truth_key: Official key of the answer.
        ce: The casmi_eval module.
        br: The build_review module.

    Returns:
        The report's top 25 and the record fields that depend on the list.
    """
    truth_formula, truth_fp = br.molecule_facts(
        next(s for s in COMPOUNDS.values() if ce.official_key(s) == truth_key)
    )
    top25, rank, formula_rank, similarities = [], None, None, []
    for position, name in enumerate(names, 1):
        smiles = COMPOUNDS[name]
        key = ce.official_key(smiles)
        formula, fingerprint = br.molecule_facts(smiles)
        top25.append({"key": key, "smiles": smiles, "is_truth": key == truth_key})
        if key == truth_key and rank is None:
            rank = position
        if formula == truth_formula and formula_rank is None:
            formula_rank = position
        similarities.append(DataStructs.TanimotoSimilarity(truth_fp, fingerprint))
    return {
        "top25": top25,
        "rank": rank,
        "formula_rank": formula_rank,
        "top1_key": top25[0]["key"],
        "top1_tanimoto": similarities[0],
        "best_tanimoto_top25": max(similarities),
    }


def make_run(
    run_id: str, base_run: str | None, which: int, ce: ModuleType, br: ModuleType
) -> dict[str, Any]:
    """Make the report and review records of one invented run.

    Args:
        run_id: Run identifier.
        base_run: Base run named by the report, or None.
        which: 0 for the run's own lists, 1 for the base run's.
        ce: The casmi_eval module.
        br: The build_review module.

    Returns:
        The run in the form build_review.read_run returns.
    """
    rows, molecules = [], []
    for offset, item in enumerate(MOLECULES):
        smiles = COMPOUNDS[item.answer]
        key = ce.official_key(smiles)
        polarities = {adduct[-1] for adduct in item.adducts}
        regimes = {"A": {"rank": None, "top25": []}, "B": {"rank": None, "top25": []}}
        base_rank, condition_rows = {}, {}
        for condition, lists in sorted(item.lists.items()):
            ranked = ranked_list(lists[which], key, ce, br)
            regime = "A" if condition == "S1" else "B"
            regimes[regime] = {"rank": ranked["rank"], "top25": ranked["top25"]}
            if base_run is not None:
                base_rank[regime] = ranked_list(lists[1], key, ce, br)["rank"]
            losses = ce._runtime_loss_components(
                ranked["rank"], ranked["formula_rank"], True, True, True
            )
            row = {
                "run_id": run_id,
                "panel": item.panel,
                "subset": "review",
                "condition": condition,
                "key": key,
                "molecule_id": item.molecule_id,
                "rank": ranked["rank"],
                "rr": 1 / ranked["rank"] if ranked["rank"] else 0.0,
                "n_output": len(lists[which]),
                "formula_rank": ranked["formula_rank"],
                "top1_key": ranked["top1_key"],
                "top1_tanimoto": ranked["top1_tanimoto"],
                "best_tanimoto_top25": ranked["best_tanimoto_top25"],
                "in_db": True,
                "in_window": True,
                "n_candidates": item.pool,
                "n_same_formula": item.pool // 6,
                **losses,
                "mode": "both" if len(polarities) == 2 else "positive",
                "adducts": sorted(item.adducts),
                "n_spectra": len(item.adducts),
                "mass": round(Descriptors.ExactMolWt(Chem.MolFromSmiles(smiles)), 6),
                "np_score": item.np_score,
                "nn_public": item.nn_public,
                "scaffold_in_train": True,
                "truth_refs": item.truth_refs,
            }
            rows.append(row)
            condition_rows[condition] = row
        row = condition_rows.get("S2") or condition_rows["S1"]
        molecules.append(
            {
                "metric_key": key,
                "truth_smiles": smiles,
                "pool": row["n_candidates"],
                "truth_in_window": row["in_window"],
                "spectra": calculated_spectra(smiles, item.adducts, offset),
                "regimes": regimes,
                "added": {
                    "loss": {name: row[f"loss_{name}"] for name in LOSS_NAMES},
                    "strata": {
                        name: row[name]
                        for name in ("mass", "adducts", "n_spectra", "np_score")
                    }
                    | {"truth_refs": row["truth_refs"]},
                    "base_rank": base_rank,
                },
                "_order": (item.panel, key, item.molecule_id),
            }
        )
    molecules.sort(key=lambda molecule: molecule.pop("_order"))
    report = {
        "run_id": run_id,
        "base_run": base_run,
        "subset": "review",
        "molecules": molecules,
    }
    return {"report": report, "report_g": None, "records": pl.DataFrame(rows)}


def demo_runs() -> tuple[dict[str, Any], dict[str, Any], ModuleType]:
    """Make the two invented runs.

    Returns:
        The run, its base run and the build_review module.
    """
    ce = import_by_path("casmi_eval_demo", ROOT / "pipeline/2_build_eval/casmi_eval.py")
    br = import_by_path("build_review_demo", HERE / "build_review.py")
    run = make_run("demo", "demo_base", 0, ce, br)
    base = make_run("demo_base", None, 1, ce, br)
    return run, base, br


def build_demo() -> dict[str, Any]:
    """Build the demo bundle.

    Returns:
        The bundle, marked as invented.
    """
    run, base, br = demo_runs()
    run["report"]["subset"] = "demo"
    bundle = br.build_bundle(run, base)
    return bundle | {"created_at": CREATED_AT, "note": NOTE}


def main(config: Config) -> None:
    """Write the demo bundle.

    Args:
        config: Output settings.
    """
    # Tautomer canonicalization reports long enumerations; the keys do not change.
    RDLogger.DisableLog("rdApp.*")
    bundle = build_demo()
    config.out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(bundle, ensure_ascii=False, indent=1) + "\n"
    config.out_path.write_text(text, encoding="utf-8")
    LOGGER.info("%s: %d molecules", config.out_path, len(bundle["molecules"]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main(Config())

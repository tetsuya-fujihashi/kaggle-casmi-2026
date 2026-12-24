"""Run the last step of the submission notebook on small made-up molecules.

After every other step, the notebook adds up to two structures at ranks 11 and 12.
L is a molecule's list before this step and U the DB candidates kept for ranking.
Two rules, named after their experiments (docs/experiments.md), choose from the
candidates in neither L nor U:

- exp068: the DB candidate closest in structure to the similar train molecules.
- exp067: the edited similar molecule that is in the DB and has the highest P_A.

The cell and the scoring functions it calls are read from the notebook itself, so
the tests run the submitted code, not a copy.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import polars as pl
import pytest
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "pipeline/5_submission/casmi26-exp069.ipynb"
CELLS = [
    cell
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    if cell["cell_type"] == "code"
]
NOTEBOOK_NAMES = {
    "rank_by",
    "analog_struct_scores",
    "structure_fingerprint",
    "MORGAN",
    "analog_probabilities",
}


def import_casmi_eval() -> ModuleType:
    """Import the evaluation module, which defines the competition's official key."""
    path = ROOT / "pipeline/2_build_eval/casmi_eval.py"
    spec = importlib.util.spec_from_file_location("casmi_eval_submission_tests", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def cell_source(cell_id: str) -> str:
    """Return the source of one notebook cell."""
    return next("".join(cell["source"]) for cell in CELLS if cell["id"] == cell_id)


def restore_module() -> ModuleType:
    """Run the cell of the last step in a module of its own."""
    module = ModuleType("restore_cell")
    exec(compile(cell_source("restore-exp069"), "restore-exp069", "exec"), vars(module))
    return module


def postprocessing() -> str:
    """Return the part of the final cell that applies the last step."""
    text = cell_source("bfac53ae")
    start = text.index("# ★ exp069: run only after both exp063 insertions")
    return text[start : text.index("submission.write_csv(")]


ce = import_casmi_eval()
rs = restore_module()


def notebook_scope() -> dict:
    """Define the notebook's scoring functions and its last step.

    Returns:
        A namespace holding the notebook's own definitions.
    """
    scope = {
        "np": np,
        "pl": pl,
        "ce": ce,
        "softmax": softmax,
        "Chem": Chem,
        "DataStructs": DataStructs,
        "rdBase": rdBase,
        "rdFingerprintGenerator": rdFingerprintGenerator,
    }
    for cell in CELLS:
        for node in ast.parse("".join(cell["source"])).body:
            names = (
                {node.name}
                if isinstance(node, ast.FunctionDef)
                else {t.id for t in getattr(node, "targets", []) if hasattr(t, "id")}
            )
            if names & NOTEBOOK_NAMES:
                exec(ast.unparse(node), scope)
    exec(cell_source("restore-exp069"), scope)
    assert NOTEBOOK_NAMES <= set(scope)
    return scope


def key_of(smiles: str) -> str | None:
    """Competition official key."""
    return ce.official_key(smiles)


def fake_key(smiles: str) -> str | None:
    """Key "K"+name; "_alt" is another spelling and "bad" is invalid."""
    return None if smiles.startswith("bad") else "K" + smiles.removesuffix("_alt")


def lexsort_rank(values, mass_ppm, ikeys) -> np.ndarray:
    """The notebook's rank_by order: score, then mass error, then ikey."""
    order = np.lexsort((ikeys, mass_ppm, -values))
    out = np.empty(len(values), dtype=np.int64)
    out[order] = np.arange(1, len(values) + 1)
    return out


def alcohol_window(mass: float) -> pl.DataFrame:
    """A window around one analog, pentanol: ties broken by mass error, ikey."""
    rows = [
        ("IK0", "CCO", mass),
        ("IK1", "CCCCCO", mass),
        ("IK2", "CCCCO", mass),
        ("IK3", "CCCCCCCO", mass * (1 + 1e-6)),
        ("IK4", "OCCCCC", mass),
        ("IK5", "CCCCCCO", mass * (1 + 2e-6)),
        ("IK6", "c1ccccc1O", mass),
        ("IK7", "not_a_smiles", mass),
    ]
    return pl.DataFrame(rows, schema=["ikey", "smiles", "mass"], orient="row")


def edit_pool(rows: list[tuple[str, bool, float]]) -> pl.DataFrame:
    """Edits with their DB membership and the one P_A score x."""
    smiles = [s for s, _, _ in rows]
    return pl.DataFrame(
        dict(
            smiles=smiles,
            official_key=[key_of(s) for s in smiles],
            in_db=[d for _, d, _ in rows],
            x=[x for _, _, x in rows],
        )
    )


def test_notebook_postprocessing() -> None:
    """Run the last step with the notebook's own scoring functions.

    a: both rules, different keys. b: no analogs, so only exp067. c: the C
    placeholder outside kept. d: nothing left. e: both choose heptanol, so
    exp068's spelling only and no other edit. f: only exp068.
    """
    scope = notebook_scope()
    mids = ["a", "b", "c", "d", "e", "f"]
    df_test = pl.DataFrame(
        {
            "molecule_id": mids,
            "precursor_mz": [301.007276, 120.0, 130.0, 302.0, 303.0, 304.0],
            "adduct": ["[M+H]+"] * 6,
        }
    )
    masses = dict(ce.neutral_masses(df_test).iter_rows())
    analogs = [
        dict(
            analog_rank=1, analog_key="P", analog_smiles="CCCCCO", analog_similarity=0.9
        )
    ]
    windows = {m: alcohol_window(masses[m]) for m in ("a", "e", "f")}
    windows["d"] = alcohol_window(masses["d"]).head(3)
    calls = []

    def load_candidates(db_dir, neutral_mass, condition, tables):
        """Return the stored window of the molecule with this mass."""
        assert (db_dir, condition, tables) == ("db", "submit", "tables")
        mid = next(m for m, value in masses.items() if value == neutral_mass)
        calls.append(mid)
        return windows[mid]

    def union(mid: str) -> pl.DataFrame:
        """Score the kept candidates as the notebook's earlier steps do."""
        scored = scope["rank_window"](
            windows[mid],
            masses[mid],
            analogs,
            lambda s, a: scope["analog_struct_scores"](s, a, 50, {}),
            scope["rank_by"],
        )
        return scored.filter(pl.col("ikey").is_in(["IK0", "IK1", "IK2"])).with_columns(
            pl.col("smiles").map_elements(key_of, pl.String).alias("official_key")
        )

    kept = {m: dict(frame=union(m), analogs=analogs) for m in ("a", "d", "e", "f")}
    kept["b"] = dict(frame=union("a").head(1), analogs=[])
    edits = {
        # Hexanol is exp067's best in-DB edit, beside an edit outside the DB.
        "a": edit_pool(
            [("CCCCCCO", True, 3.0), ("CCN", True, 1.0), ("CCCN", False, 5.0)]
        ),
        "b": edit_pool([("CCCN", True, 2.0), ("CCCCN", False, 3.0)]),
        # Heptanol in another spelling, then a lower edit that must stay out.
        "e": edit_pool([("OCCCCCCC", True, 3.0), ("CCN", True, 2.0)]),
        "f": edit_pool([("CCCN", False, 1.0)]),
    }
    base = pl.DataFrame(
        {
            "molecule_id": mids,
            "smiles": ["CCO;CCCCCO", "CCN", "C", "CCO", "CCO;CCCCCO", "CCO"],
        }
    )
    scope.update(
        submission=base,
        df_test=df_test,
        kept=kept,
        edits=edits,
        db_dir="db",
        tables="tables",
        load_candidates=load_candidates,
        analog_ranker={"weights": [1.0]},
        ANALOG_FEATURES=["x"],
        config=SimpleNamespace(
            analogs_used=50,
            restore_top_n=100,
            restore_budget_seconds=1800.0,
            time_budget_seconds=8 * 3600.0,
        ),
        notebook_started=time.monotonic(),
        time=time,
        logger=SimpleNamespace(info=lambda *args: None),
        report={},
    )
    exec(postprocessing(), scope)
    assert scope["submission"]["smiles"].to_list() == [
        "CCO;CCCCCO;CCCCCCCO;CCCCCCO",
        "CCN;CCCN",
        "C",
        "CCO",
        "CCO;CCCCCO;CCCCCCCO",
        "CCO;CCCCCCCO",
    ]
    assert calls == ["a", "d", "e", "f"]
    audit = scope["report"]["restore"]
    assert audit.pop("seconds") >= 0
    assert audit == dict(
        status="ok",
        error=None,
        base_sha256=hashlib.sha256(base.write_csv().encode()).hexdigest(),
        position=11,
        top_n=100,
        molecules=6,
        both=1,
        same_key=1,
        exp068_only=1,
        exp067_only=1,
        no_candidate=1,
        not_applicable=1,
        interrupted=0,
        added=5,
        window_rows=27,
    )


def test_pick_edit_rejects_bad_probabilities() -> None:
    """Stop on a missing or nonfinite P_A among eligible edits only."""
    for value in (float("nan"), None, float("inf")):
        pool = pl.DataFrame(
            dict(smiles=["C"], official_key=["X"], in_db=[True], p_a=[value]),
            schema_overrides=dict(p_a=pl.Float64),
        )
        with pytest.raises(ValueError, match="probabilities"):
            rs.pick_edit(pool, set())
        assert rs.pick_edit(pool, {"X"}) is None


def test_rank_window_ties_and_boundaries() -> None:
    """Order ties by mass error, then ikey; keep ranks 1-100 with a positive score."""
    scope = notebook_scope()
    mass = 500.0
    scores = {"tie_far": 0.9, "tie_near_b": 0.9, "tie_near_a": 0.9, "zero": 0.0}
    rows = [
        ("Z", "tie_far", mass * (1 + 3e-6)),
        ("B", "tie_near_b", mass * (1 + 1e-6)),
        ("A", "tie_near_a", mass * (1 + 1e-6)),
        ("Y", "zero", mass),
    ]
    for i in range(98):  # Ranks 4-101 by descending positive score.
        scores[f"s{i:03d}"] = 0.8 - i * 1e-3
        rows.append((f"K{i:03d}", f"s{i:03d}", mass))
    scored = rs.rank_window(
        pl.DataFrame(rows, schema=["ikey", "smiles", "mass"], orient="row"),
        mass,
        [],
        lambda smiles, analogs: np.array([scores[s] for s in smiles]),
        scope["rank_by"],
    )
    ranked = rs.top_choices(scored, 100)
    assert ranked[:3] == ["tie_near_a", "tie_near_b", "tie_far"]
    assert len(ranked) == 100 and ranked[-1] == "s096"
    assert "s097" not in ranked and "zero" not in ranked
    assert scored.filter(pl.col("smiles") == "s097")["analog_rank"].item() == 101
    # With all of ranks 1-100 excluded, rank 101 never fills the place.
    excluded = {fake_key(s) for s in ranked}
    assert rs.pick_structure(ranked, excluded, fake_key) is None


def pick(name: str) -> dict:
    """A picked structure with its fake key."""
    return dict(smiles=name, official_key=fake_key(name))


@pytest.mark.parametrize(
    "first, second, case, added",
    [
        ("x", "e", "both", ["x", "e"]),
        ("x", "x_alt", "same_key", ["x"]),
        ("x", None, "exp068_only", ["x"]),
        (None, "e", "exp067_only", ["e"]),
        (None, None, "no_candidate", []),
    ],
)
def test_merge_table(first, second, case, added) -> None:
    """Cover all five cases, keeping exp068's spelling for one structure."""
    before = [f"s{i}" for i in range(25)]
    extra, actual = rs.merge_picks(first and pick(first), second and pick(second))
    assert actual == case and [e["smiles"] for e in extra] == added
    after = rs.insert_picks(before, added)
    assert after == (before[:10] + added + before[10:])[:25]
    rs.validate_insertion(before, after, added)


@pytest.mark.parametrize("size", [1, 9, 10, 11, 23, 24, 25])
@pytest.mark.parametrize("added", [[], ["x"], ["x", "e"]])
def test_insertion_lengths(size: int, added: list[str]) -> None:
    """Keep the first ten, add at 11-12, shift the rest and cut at 25."""
    before = [f"s{i}" for i in range(size)]
    after = rs.insert_picks(before, added)
    index = min(10, size)
    assert after[:index] == before[:index]
    assert after[index : index + len(added)] == added
    assert after[:index] + after[index + len(added) :] == before[: 25 - len(added)]
    assert len(after) == min(25, size + len(added))
    assert after == (before[:10] + added + before[10:])[:25]
    rs.validate_insertion(before, after, added)
    rs.check_keys(after, [fake_key(s) for s in after])


@pytest.mark.parametrize("change", ["prefix", "tail", "order", "listed", "length"])
def test_other_changes_rejected(change: str) -> None:
    """Reject any change but the two structures at ranks 11 and 12."""
    before = [f"s{i}" for i in range(25)]
    extra = ["x", "e"]
    after = before[:10] + extra + before[10:23]
    if change == "prefix":
        after[0] = "s24"
    elif change == "tail":
        after[24] = "s24"
    elif change == "order":
        after[10], after[11] = after[11], after[10]
    elif change == "listed":
        extra = ["x", "s24"]
        after = before[:10] + extra + before[10:23]
    else:
        after.append("s23")
    with pytest.raises(ValueError):
        rs.validate_insertion(before, after, extra)


@pytest.mark.parametrize(
    "keys", [["A", "A"], ["A", None], [], [str(i) for i in range(26)]]
)
def test_check_keys(keys: list) -> None:
    """Reject duplicate, invalid, empty and overlong lists."""
    with pytest.raises(ValueError, match="distinct"):
        rs.check_keys([f"s{i}" for i in range(len(keys))], keys)


def submission_case(
    lists: dict[str, str],
    windows: dict[str, list[tuple[str, float]]],
    pools: dict[str, list[tuple[str, bool, float]]],
    analogs: bool = True,
    deadline_after: int | None = None,
    fault: str | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Run restore_submission with fake windows, scores, edits and keys.

    Args:
        lists: Each molecule's list before the step.
        windows: Each kept molecule's window as (SMILES, analog_struct); rows
            whose SMILES start with "u" are the union U.
        pools: Each molecule's edits as (SMILES, in_db, P_A).
        analogs: Whether the kept molecules have analogs.
        deadline_after: Clock reads before the deadline passes.
        fault: "read", "union", "nan" or "key" to break one step on m2.

    Returns:
        The baseline, the output and the audit.
    """
    masses = {mid: 100.0 * (i + 1) for i, mid in enumerate(lists)}
    scores = {s: v for rows in windows.values() for s, v in rows}
    frames = {
        mid: pl.DataFrame(
            [(f"IK{i:03d}", s, masses[mid]) for i, (s, _) in enumerate(rows)],
            schema=["ikey", "smiles", "mass"],
            orient="row",
        )
        for mid, rows in windows.items()
    }

    def score(smiles, triples):
        return np.array([scores[s] for s in smiles])

    def read(mass):
        mid = next(m for m, v in masses.items() if v == mass)
        if fault == "read" and mid == "m2":
            raise OSError("DB read failed")
        return frames[mid]

    found = [dict(analog_rank=1, analog_smiles="p", analog_similarity=1.0)]
    kept = {}
    for mid, frame in frames.items():
        scored = rs.rank_window(frame, masses[mid], found, score, lexsort_rank)
        union = scored.filter(pl.col("smiles").str.starts_with("u")).with_columns(
            pl.col("smiles").map_elements(fake_key, pl.String).alias("official_key")
        )
        if fault == "union" and mid == "m2":
            union = union.with_columns(analog_struct=pl.lit(0.123))
        kept[mid] = dict(frame=union, analogs=found if analogs else [])
    edits = {
        mid: pl.DataFrame(
            dict(
                smiles=[s for s, _, _ in rows],
                official_key=[
                    "Kwrong" if fault == "key" and mid == "m2" else fake_key(s)
                    for s, _, _ in rows
                ],
                in_db=[d for _, d, _ in rows],
                p_a=[
                    float("nan") if fault == "nan" and mid == "m2" else p
                    for _, _, p in rows
                ],
            )
        )
        for mid, rows in pools.items()
    }
    base = pl.DataFrame({"molecule_id": list(lists), "smiles": list(lists.values())})
    ticks = iter(range(1000))
    output, audit = rs.restore_submission(
        base,
        kept,
        edits,
        masses,
        read,
        score,
        lexsort_rank,
        lambda pool: pool,  # P_A is given.
        fake_key,
        100,
        1e9 if deadline_after is None else deadline_after,
        clock=lambda: next(ticks),
    )
    return base, output, audit


L25 = ";".join(f"s{i}" for i in range(25))


SHORT = "s0;s1"


def table_case(**kwargs):
    """Five molecules, one per case, and the C placeholder.

    m1: both, m2: one structure in two spellings (and a lower edit), m3: only
    exp068, m4: only exp067, m5: nothing outside U and L, m6: C.
    """
    lists = dict(m1=L25, m2=L25, m3=SHORT, m4=L25, m5=SHORT, m6="C")
    window = [("u1", 0.95), ("x1", 0.9), ("x2", 0.8)]
    windows = dict(
        m1=window,
        m2=[("u1", 0.95), ("y1", 0.9)],
        m3=window,
        m4=[("u1", 0.95), ("s3", 0.9)],
        m5=[("u1", 0.95), ("s0", 0.9)],
    )
    pools = dict(
        m1=[("e1", True, 0.6), ("e2", True, 0.3)],
        m2=[("y1_alt", True, 0.6), ("e2", True, 0.3)],
        m3=[("e1", False, 0.9)],
        m4=[("u1", True, 0.9), ("e1", True, 0.5)],
        m5=[("s1", True, 0.9)],
    )
    return submission_case(lists, windows, pools, **kwargs)


def test_restore_submission_table() -> None:
    """Add per case, never backfill a shared key and leave C alone."""
    base, output, audit = table_case()
    s = L25.split(";")
    assert output["smiles"].to_list() == [
        ";".join(s[:10] + ["x1", "e1"] + s[10:23]),
        ";".join(s[:10] + ["y1"] + s[10:24]),
        "s0;s1;x1",
        ";".join(s[:10] + ["e1"] + s[10:24]),
        "s0;s1",
        "C",
    ]
    assert {k: audit[k] for k in rs.COUNTS} == dict(
        both=1,
        same_key=1,
        exp068_only=1,
        exp067_only=1,
        no_candidate=1,
        not_applicable=1,
        interrupted=0,
    )
    assert audit["added"] == 5 and audit["status"] == "ok" and audit["error"] is None
    assert audit["window_rows"] == 12
    assert audit["base_sha256"] == hashlib.sha256(base.write_csv().encode()).hexdigest()


def test_original_24th_and_25th_are_excluded() -> None:
    """Skip structures already at ranks 24 and 25 in both rules."""
    lists = dict(m1=L25)
    windows = dict(m1=[("u1", 0.99), ("s23", 0.9), ("s24_alt", 0.8), ("x1", 0.7)])
    pools = dict(m1=[("s24", True, 0.9), ("s23_alt", True, 0.8), ("e1", True, 0.1)])
    _, output, audit = submission_case(lists, windows, pools)
    s = L25.split(";")
    assert output["smiles"].to_list() == [";".join(s[:10] + ["x1", "e1"] + s[10:23])]
    assert audit["both"] == 1 and audit["added"] == 2


def test_missing_analogs_affect_only_exp068() -> None:
    """Without analogs exp068 reads nothing, but exp067 still adds its edit."""
    _, output, audit = table_case(analogs=False)
    assert audit["window_rows"] == 0
    assert audit["exp067_only"] == 3 and audit["no_candidate"] == 2
    assert output["smiles"].to_list()[2] == "s0;s1"  # m3's edit is outside the DB.


@pytest.mark.parametrize(
    "case, status",
    [
        (dict(deadline_after=1), "budget"),
        (dict(deadline_after=3), "budget"),
        (dict(fault="read"), "exception"),
        (dict(fault="union"), "exception"),
        (dict(fault="nan"), "exception"),
        (dict(fault="key"), "exception"),
    ],
)
def test_faults_keep_the_original_lists(case: dict, status: str) -> None:
    """Keep every list when the deadline passes or a check fails on m2."""
    base, output, audit = table_case(**case)
    assert output.equals(base)
    assert audit["status"] == status and audit["added"] == 0
    assert all(
        audit[k] == 0 for k in ("both", "same_key", "exp068_only", "exp067_only")
    )
    assert sum(audit[k] for k in rs.COUNTS) == 6 and audit["interrupted"] >= 1
    assert (audit["error"] is None) == (status == "budget")


def test_invalid_input_keeps_the_original_lists() -> None:
    """Stop on a list whose official keys repeat, even where nothing applies."""
    lists = dict(m1=L25, m2="s0;s0_alt")
    base, output, audit = submission_case(lists, dict(m1=[("x1", 0.9)]), {})
    assert output.equals(base) and audit["status"] == "exception"
    assert "distinct" in audit["error"]

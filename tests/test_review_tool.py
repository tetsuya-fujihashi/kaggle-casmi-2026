"""Check the review tool: the demo bundle, the bundle builder and the page.

The bundle builder runs on real outputs of casmi_eval.write_outputs, made from
the small fixtures of test_casmi_eval.py. The page is checked as text; the
browser check is described in tools/review/README.md.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import polars as pl
import pytest
from test_casmi_eval import (
    ASPIRIN,
    ASPIRIN_ISOMER,
    BENZOIC,
    pseudo_test,
    runtime_tables,
)

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "tools/review"
EVAL_SCRIPT = ROOT / "pipeline/2_build_eval/casmi_eval.py"
PAGE_URLS = [
    "http://www.w3.org/2000/svg",
    "https://cdn.jsdelivr.net/npm/smiles-drawer@2.1.7/dist/smiles-drawer.min.js",
    "https://fonts.googleapis.com",
    "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500"
    "&family=IBM+Plex+Sans+JP:wght@400;500;600&display=swap",
    "https://fonts.gstatic.com",
]


def load(name: str, path: Path) -> ModuleType:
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


@pytest.fixture(scope="module")
def ce() -> ModuleType:
    """Import the evaluation module."""
    return load("casmi_eval_review_tests", EVAL_SCRIPT)


@pytest.fixture(scope="module")
def br() -> ModuleType:
    """Import the bundle builder."""
    return load("build_review_tests", REVIEW / "build_review.py")


@pytest.fixture(scope="module")
def demo() -> ModuleType:
    """Import the demo writer."""
    return load("make_demo_tests", REVIEW / "make_demo.py")


def write_run(
    ce: ModuleType,
    tables: object,
    eval_dir: Path,
    output_dir: Path,
    run_id: str,
    truth_first: bool,
    base_run: str | None = None,
) -> None:
    """Evaluate a two-candidate list and write the run's outputs.

    Args:
        ce: The evaluation module.
        tables: Fixture tables with one review and one lock molecule.
        eval_dir: Folder with the pseudo-test and the truth.
        output_dir: Predictions folder of the run.
        run_id: Run identifier.
        truth_first: Whether the answer comes before the isomer.
        base_run: Base run whose review records sit next to this run's folder.
    """

    def predict(df_queries: pl.DataFrame, condition: str) -> pl.DataFrame:
        """Rank the answer and an isomer of aspirin for every molecule."""
        rows = []
        for truth in tables.truth.iter_rows(named=True):
            order = [truth["smiles"], ASPIRIN_ISOMER]
            if not truth_first:
                order.reverse()
            rows.append(
                {"molecule_id": truth["molecule_id"], "smiles": ";".join(order)}
            )
        return pl.DataFrame(rows)

    records, submissions = ce.evaluate(
        predict, [("S1", "A"), ("S2", "A")], eval_dir, tables, run_id, track="gen"
    )
    df_base = None
    if base_run is not None:
        base_records = output_dir.parents[2] / base_run / "output/predictions"
        df_base = pl.read_parquet(base_records / f"records_review_{base_run}.parquet")
    ce.write_outputs(
        records, submissions, eval_dir, output_dir, run_id, base_run, df_base
    )


def test_demo_file_is_reproducible(demo: ModuleType, tmp_path: Path) -> None:
    """make_demo.py writes exactly the demo file in the repository."""
    path = tmp_path / "review_demo.json"
    demo.main(demo.Config(out_path=path))
    assert path.read_bytes() == (REVIEW / "demo/review_demo.json").read_bytes()


def test_demo_is_invented_and_uses_only_its_own_compounds(demo: ModuleType) -> None:
    """The demo says it is invented and lists only make_demo's isomers."""
    bundle = json.loads((REVIEW / "demo/review_demo.json").read_text(encoding="utf-8"))
    assert bundle["subset"] == "demo"
    assert "作り物" in bundle["note"]
    own = set(demo.COMPOUNDS.values())
    for molecule in bundle["molecules"]:
        assert molecule["molecule_id"].startswith("demo-")
        assert molecule["truth"]["smiles"] in own
        for result in molecule["results"].values():
            for row in result["top"] + result["base_top"]:
                assert row["smiles"] in own
                assert row["same_formula"]


def test_build_review_reads_casmi_eval_outputs(
    ce: ModuleType, br: ModuleType, tmp_path: Path
) -> None:
    """Bundle a run and its base from write_outputs, without the lock molecule."""
    tables = runtime_tables(ce, [ASPIRIN, BENZOIC], subsets=["review", "lock"])
    pseudo_test(ce, tables).write_parquet(tmp_path / "test_like_A.parquet")
    tables.truth.write_parquet(tmp_path / "truth.parquet")
    base_dir = tmp_path / "runs/base/output/predictions"
    new_dir = tmp_path / "runs/new/output/predictions"
    write_run(ce, tables, tmp_path, base_dir, "base", truth_first=False)
    write_run(ce, tables, tmp_path, new_dir, "new", truth_first=True, base_run="base")

    path = br.main(br.Config(run_id="new", predictions_dir=new_dir, base_dir=base_dir))

    assert path == new_dir / "review_new.json.gz"
    text = gzip.decompress(path.read_bytes()).decode("utf-8")
    bundle = json.loads(text)
    assert (bundle["format"], bundle["run_id"], bundle["base_run"]) == (
        br.FORMAT,
        "new",
        "base",
    )
    assert [m["key"] for m in bundle["molecules"]] == [ce.official_key(ASPIRIN)]
    assert ce.official_key(BENZOIC) not in text
    results = bundle["molecules"][0]["results"]
    assert {c: (r["rank"], r["base_rank"]) for c, r in results.items()} == {
        "S1": (1, 2),
        "S2": (1, 2),
    }
    for result in results.values():
        assert [row["truth"] for row in result["top"]] == [True, False]
        assert [row["truth"] for row in result["base_top"]] == [False, True]
        assert all(row["same_formula"] for row in result["top"])


def test_read_run_refuses_lock_rows(br: ModuleType, tmp_path: Path) -> None:
    """Records or reports outside the review subset stop the builder."""
    report = {"run_id": "x", "subset": "review", "base_run": None, "molecules": []}
    (tmp_path / "report_x.json").write_text(json.dumps(report), encoding="utf-8")
    pl.DataFrame({"subset": ["review", "lock"]}).write_parquet(
        tmp_path / "records_review_x.parquet"
    )
    with pytest.raises(ValueError, match="outside the review subset"):
        br.read_run(tmp_path, "x")
    lock = report | {"run_id": "y", "subset": "lock"}
    (tmp_path / "report_y.json").write_text(json.dumps(lock), encoding="utf-8")
    with pytest.raises(ValueError, match="not a review report"):
        br.read_run(tmp_path, "y")
    with pytest.raises(FileNotFoundError):
        br.read_run(tmp_path, "z")


def test_base_folder_needs_a_base_run(br: ModuleType, tmp_path: Path) -> None:
    """A base folder is refused when the report names no base run."""
    report = {"run_id": "x", "subset": "review", "base_run": None, "molecules": []}
    (tmp_path / "report_x.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="names no base run"):
        br.main(br.Config(run_id="x", predictions_dir=tmp_path, base_dir=tmp_path))


def test_command_line(br: ModuleType) -> None:
    """The command line fills the settings in order."""
    config = br.parse_args(
        ["exp1", "out/predictions", "--base-dir", "base/predictions", "--out", "r.gz"]
    )
    assert config == br.Config(
        "exp1", Path("out/predictions"), Path("base/predictions"), Path("r.gz")
    )


def test_page_is_a_plain_file() -> None:
    """The page stands alone and loads only its fonts and the structure drawer."""
    html = (REVIEW / "casmi_review.html").read_text(encoding="utf-8")
    assert html.startswith('<!DOCTYPE html>\n<html lang="ja">\n<head>\n')
    assert '<meta charset="utf-8">' in html
    assert "[hidden] { display: none !important; }" in html
    assert html.rstrip().endswith("</body>\n</html>")
    assert "claude" not in html.lower()
    assert sorted(set(re.findall(r"https?://[^\"' <>)]+", html))) == PAGE_URLS
    for path in re.findall(r"<code>(tools/review/[^<]+)</code>", html):
        assert (ROOT / path).is_file(), path

"""Run the DB v2 builder end to end on the fake inputs of test_build_inputs.py."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import polars as pl
import pytest
import test_build_inputs as fixtures

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def runner() -> ModuleType:
    """Import build_db_v2.py."""
    return fixtures.import_script(
        "build_db_v2_test_module", ROOT / "pipeline/1_build_db/build_db_v2.py"
    )


def test_runner_builds_a_complete_db_v2(runner: ModuleType, tmp_path: Path) -> None:
    """Run build_inputs, then Map and Reduce, and check the Dataset folder."""
    inputs_module = fixtures.import_script(
        "build_inputs_for_db_v2", ROOT / "pipeline/1_build_db/build_inputs.py"
    )
    sources = fixtures.write_sources(tmp_path / "sources")
    inputs_dir = fixtures.run_build(inputs_module, tmp_path / "sources", sources, "in")
    config = runner.Config(
        inputs_dir=inputs_dir,
        train_parquet=sources["train_parquet"],
        test_parquet=tmp_path / "sources/competition/test.parquet",
        coconut_zip=sources["coconut_zip"],
        build_root=tmp_path / "build",
        dataset_dir=tmp_path / "dataset",
        n_workers=1,
        batch_size=2,
        log_dir=tmp_path / "logs",
    )
    runner.main(config)
    db_dir = tmp_path / "dataset/db_v2"
    manifest = json.loads((db_dir / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["db_version"] == "db_v2"
    assert (db_dir / "build_inputs_manifest.json").is_file()
    metadata = json.loads((tmp_path / "dataset/dataset-metadata.json").read_text())
    assert metadata["id"] == "<kaggle-username>/casmi-db-v2-reduce"
    df = pl.read_parquet(sorted((db_dir / "structures").glob("*.parquet")))
    assert df.height == manifest["structures"]["rows"] == 9
    # A second Reduce must not overwrite the finished DB.
    with pytest.raises(FileExistsError):
        runner.main(runner.Config(**{**config.__dict__, "stage": "reduce"}))


def test_runner_rejects_an_unknown_stage(runner: ModuleType) -> None:
    """Stop before any work when the stage is misspelled."""
    with pytest.raises(ValueError, match="stage"):
        runner.check_inputs(runner.Config(stage="mapp"))

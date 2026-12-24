"""Build DB v2 on one computer with the Map and Reduce of build_db.py.

Overview:
    DB v2 reads the inputs that build_inputs.py makes from official files (one
    PubChem tier, the popularity pool and the natural-product table) and runs
    build_db.py here as one Map shard followed by the Reduce:

    1. Check the inputs and link train/test into a folder of their own, because
       build_db.py looks files up by name below its input folders.
    2. Map: normalize every structure in spawned workers into mass-ordered parts.
    3. Attach the Map folder under a separate input root, as on Kaggle.
    4. Reduce: merge the parts into ``db_v2/`` and copy the input manifest beside
       it, so the Dataset records where its inputs came from.

Inputs:
    data/work/db_v2_inputs/ (from build_inputs.py), data/train.parquet,
    data/test.parquet and the official COCONUT archive.

Outputs:
    data/work/db_v2_build/ (Map parts and work files) and
    data/inputs/casmi-db-v2-reduce/ (``db_v2/`` and ``dataset-metadata.json``, the
    folder to upload as the Kaggle Dataset ``casmi-db-v2-reduce``). The run log
    goes to data/work/db_v2_build/logs/.

Usage:
    .venv/bin/python -I pipeline/1_build_db/build_db_v2.py [map|reduce|all]
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger("build_db_v2")
TIER_ARRAYS = (
    "mass",
    "off",
    "smiles",
    "ik14",
    "cid",
    "lsid",
    "lpmid",
    "lpatent",
    "np",
    "lotus_refs",
)


@dataclass
class Config:
    """Paths and settings of the local DB v2 build.

    Attributes:
        inputs_dir: Output folder of build_inputs.py.
        train_parquet: Competition train file.
        test_parquet: Competition test file.
        coconut_zip: Official COCONUT archive.
        build_root: Work, Map and attachment folders.
        dataset_dir: Folder uploaded as the Kaggle Dataset.
        dataset_id: Kaggle Dataset id written to dataset-metadata.json.
        n_workers: Map worker processes.
        batch_size: Tier rows per Map job.
        map_time_limit_s: Map stops cleanly after this many seconds.
        stage: ``map``, ``reduce`` or ``all``.
        log_dir: Run log folder.
    """

    inputs_dir: Path = ROOT / "data/work/db_v2_inputs"
    train_parquet: Path = ROOT / "data/train.parquet"
    test_parquet: Path = ROOT / "data/test.parquet"
    coconut_zip: Path = (
        ROOT / "data/external/coconut_2026-11/coconut_csv_lite-11-2026.zip"
    )
    build_root: Path = ROOT / "data/work/db_v2_build"
    dataset_dir: Path = ROOT / "data/inputs/casmi-db-v2-reduce"
    dataset_id: str = "<kaggle-username>/casmi-db-v2-reduce"
    n_workers: int = 12
    batch_size: int = 1_000_000
    map_time_limit_s: int = 36_000
    stage: str = "all"
    log_dir: Path = ROOT / "data/work/db_v2_build/logs"


def setup_logging(log_dir: Path) -> Path:
    """Log to the console and to a timestamped file.

    Args:
        log_dir: Directory for the log file.

    Returns:
        Path of the log file.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"build_db_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    LOGGER.propagate = False
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(path)):
        handler.setFormatter(formatter)
        LOGGER.addHandler(handler)
    return path


def check_inputs(config: Config) -> None:
    """Stop early if an input is missing or the stage is unknown.

    Args:
        config: Build settings.

    Raises:
        ValueError: If the stage is unknown.
        FileNotFoundError: If an input file is missing.
    """
    if config.stage not in {"map", "reduce", "all"}:
        raise ValueError(f"stage must be map, reduce or all, not {config.stage}")
    required = [
        *(config.inputs_dir / f"pc_{name}.npy" for name in TIER_ARRAYS),
        config.inputs_dir / "pool_popularity.csv",
        config.inputs_dir / "natural_products.parquet",
        config.inputs_dir / "build_inputs_manifest.json",
        config.train_parquet,
        config.test_parquet,
        config.coconut_zip,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing inputs: {missing}")


def link_competition_files(config: Config) -> Path:
    """Link train and test into a folder that holds nothing else.

    Args:
        config: Build settings.

    Returns:
        The competition folder for build_db.py.

    Raises:
        FileExistsError: If a link already points somewhere else.
    """
    folder = config.build_root / "competition"
    folder.mkdir(parents=True, exist_ok=True)
    for source in (config.train_parquet, config.test_parquet):
        link = folder / source.name
        if link.is_symlink() or link.exists():
            if link.resolve() != source.resolve():
                raise FileExistsError(f"{link} points to {link.resolve()}")
            continue
        link.symlink_to(source.resolve())
    return folder


def import_build_db() -> ModuleType:
    """Import build_db.py by name so that spawned workers can import it too.

    Returns:
        The build_db module.
    """
    sys.path.insert(0, str(ROOT / "pipeline/1_build_db"))
    import build_db  # noqa: PLC0415  # Imported after the path is set.

    return build_db


def build_db_config(
    build_db: ModuleType, config: Config, competition_dir: Path, mode: str
) -> object:
    """Describe one build_db.py run with the DB v2 inputs.

    Args:
        build_db: The imported module.
        config: Build settings.
        competition_dir: Folder with the train and test links.
        mode: ``map`` or ``reduce``.

    Returns:
        A build_db Config.
    """
    source = f"local:{config.inputs_dir.name} (pipeline/1_build_db/build_inputs.py)"
    return build_db.Config(
        db_version="db_v2",
        mode=mode,
        shard_index=0,
        shard_count=1,
        input_root=config.build_root / "attached",
        map_dir=config.build_root / "map",
        map_time_limit_s=config.map_time_limit_s,
        competition_dir=competition_dir,
        prior_dir=config.inputs_dir,
        knowledge_dir=config.inputs_dir,
        coconut_zip=config.coconut_zip,
        work_dir=config.build_root / "work",
        db_dir=config.dataset_dir / "db_v2",
        batch_size=config.batch_size,
        n_workers=config.n_workers,
        tier_names=("main",),
        prior_url=source,
        knowledge_url=source,
    )


def run_map(build_db: ModuleType, config: Config, competition_dir: Path) -> None:
    """Run the Map and require it to finish every job.

    Args:
        build_db: The imported module.
        config: Build settings.
        competition_dir: Folder with the train and test links.

    Raises:
        RuntimeError: If the Map stopped before finishing.
    """
    (config.build_root / "attached").mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    build_db.main(build_db_config(build_db, config, competition_dir, "map"))
    manifest = json.loads((config.build_root / "map/map_manifest.json").read_text())
    LOGGER.info(
        "Map %s in %.0f s: %s parts",
        manifest["status"],
        time.monotonic() - started,
        len(manifest["parts"]),
    )
    if manifest["status"] != "complete":
        raise RuntimeError(f"Map stopped with status {manifest['status']}")


def attach_map(config: Config) -> None:
    """Expose the Map folder under the input root, as a Kaggle Dataset would be.

    Args:
        config: Build settings.

    Raises:
        FileExistsError: If the attachment points to another folder.
    """
    link = config.build_root / "attached/db_v2_map"
    target = (config.build_root / "map").resolve()
    if link.is_symlink() or link.exists():
        if link.resolve() != target:
            raise FileExistsError(f"{link} points to {link.resolve()}")
        return
    link.symlink_to(target)


def run_reduce(build_db: ModuleType, config: Config, competition_dir: Path) -> None:
    """Run the Reduce, then add the input manifest and the Dataset metadata.

    Args:
        build_db: The imported module.
        config: Build settings.
        competition_dir: Folder with the train and test links.

    Raises:
        RuntimeError: If the Reduce did not complete.
    """
    started = time.monotonic()
    build_db.main(build_db_config(build_db, config, competition_dir, "reduce"))
    db_dir = config.dataset_dir / "db_v2"
    manifest = json.loads((db_dir / "manifest.json").read_text())
    if manifest["status"] != "complete" or manifest["is_partial"]:
        raise RuntimeError("Reduce did not produce a complete DB")
    shutil.copy2(
        config.inputs_dir / "build_inputs_manifest.json",
        db_dir / "build_inputs_manifest.json",
    )
    title = config.dataset_id.split("/")[1]
    metadata = {
        "id": config.dataset_id,
        "title": title,
        "licenses": [{"name": "other"}],
    }
    (config.dataset_dir / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    size = sum(path.stat().st_size for path in db_dir.rglob("*") if path.is_file())
    LOGGER.info(
        "Reduce complete in %.0f s: %s rows, %.2f GB in %s",
        time.monotonic() - started,
        manifest["structures"]["rows"],
        size / 1e9,
        db_dir,
    )


def main(config: Config) -> None:
    """Run the requested stages of the local DB v2 build.

    Args:
        config: Build settings.
    """
    log_path = setup_logging(config.log_dir)
    LOGGER.info("Stage %s; log %s", config.stage, log_path)
    check_inputs(config)
    competition_dir = link_competition_files(config)
    build_db = import_build_db()
    if config.stage in {"map", "all"}:
        run_map(build_db, config, competition_dir)
    if config.stage in {"reduce", "all"}:
        attach_map(config)
        run_reduce(build_db, config, competition_dir)


if __name__ == "__main__":
    main(Config(stage=sys.argv[1] if len(sys.argv) > 1 else "all"))

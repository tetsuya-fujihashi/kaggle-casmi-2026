"""Lay out the MIST and MS-GPT source code that the offline notebooks read.

Overview:
    The Kaggle notebooks run with the Internet off, so the code of the two public
    projects is attached as Kaggle Datasets. For each project this script downloads
    the pinned GitHub commit, keeps its ``src/`` folder and licence files, and checks
    the ``src/`` files against the digest of the code used in the competition. Model
    weights are not needed: MIST is trained from scratch, and of MS-GPT only the
    structure-repair module is used.

Inputs:
    Internet access to github.com.

Outputs:
    data/inputs/casmi-mist-v1/ and data/inputs/casmi-msgpt-v1/, each with the source
    folder, provenance.json and dataset-metadata.json, ready for
    ``kaggle datasets create --dir-mode zip``.

Usage:
    .venv/bin/python -I pipeline/3_prepare_models/prepare_sources.py
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import stat
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger("prepare_sources")


@dataclass(frozen=True)
class SourcePackage:
    """One public project and the Dataset folder that holds its code.

    Attributes:
        dataset: Kaggle Dataset name, also the output folder name.
        key: Name of the project's entry in provenance.json, read by the notebooks.
        repository: GitHub repository URL.
        commit: Pinned commit.
        licence: Licence stated in the repository.
        folder: Folder inside the Dataset that receives the files.
        kept: Top-level files and folders to keep.
        src_sha256: Digest of the ``src/`` files used in the competition.
    """

    dataset: str
    key: str
    repository: str
    commit: str
    licence: str
    folder: str
    kept: tuple[str, ...]
    src_sha256: str


PACKAGES = (
    SourcePackage(
        dataset="casmi-mist-v1",
        key="mist",
        repository="https://github.com/coleygroup/MIST",
        commit="48e339be6535546c87ba4f6b81a0f787c2e4ac40",
        licence="MIT",
        folder="mist_source",
        kept=("LICENSE.md", "LICENSES", "NOTICE.md", "pyproject.toml", "src"),
        src_sha256="3c0f68c00c8254dc4ef9b7ab05ac48cff19020111abbf73a5941daabdbafab33",
    ),
    SourcePackage(
        dataset="casmi-msgpt-v1",
        key="ms_gpt",
        repository="https://github.com/VIKI623/MS-GPT",
        commit="ec032f87dcaa54c6380176c2f959e11335440ae5",
        licence="Apache-2.0",
        folder="ms_gpt_source",
        kept=("LICENSE", "pyproject.toml", "src"),
        src_sha256="c1e279f5bb78a5faf9e0e24dbe3776884691ec0a8fd8e982d3187fe683deab07",
    ),
)


@dataclass
class Config:
    """Paths and settings.

    Attributes:
        output_root: Folder that receives one subfolder per Dataset.
        username: Kaggle user name written to dataset-metadata.json.
        download_timeout_s: curl time limit for one archive.
    """

    output_root: Path = ROOT / "data/inputs"
    username: str = "<kaggle-username>"
    download_timeout_s: int = 600


def download_archive(package: SourcePackage, target: Path, timeout_s: int) -> None:
    """Download the ZIP archive of the pinned commit.

    Args:
        package: Project to download.
        target: File to write.
        timeout_s: Time limit in seconds.
    """
    url = f"{package.repository}/archive/{package.commit}.zip"
    LOGGER.info("Downloading %s", url)
    subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "3",
            "--max-time",
            str(timeout_s),
            "--output",
            str(target),
            url,
        ],
        check=True,
    )


def extract_kept_files(archive: Path, kept: tuple[str, ...], target: Path) -> None:
    """Copy the kept files of a GitHub archive without its top folder.

    Args:
        archive: GitHub ZIP archive, whose files all sit below one folder.
        kept: Top-level names to keep.
        target: New folder to write.

    Raises:
        ValueError: If a member could be written outside the target or is a link.
        FileNotFoundError: If a kept name is missing from the archive.
    """
    found = set()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            parts = PurePosixPath(member.filename).parts
            if ".." in parts or member.filename.startswith("/"):
                raise ValueError(f"Unsafe path in {archive.name}: {member.filename}")
            if member.is_dir() or len(parts) < 2 or parts[1] not in kept:
                continue
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Link in {archive.name}: {member.filename}")
            path = target.joinpath(*parts[1:])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(zipped.read(member))
            found.add(parts[1])
    if missing := sorted(set(kept) - found):
        raise FileNotFoundError(f"{archive.name} has no {missing}")


def folder_digest(folder: Path) -> str:
    """Hash every file of a folder with its relative path.

    GitHub does not promise byte-identical archives, so the files are compared
    instead of the ZIP.

    Args:
        folder: Folder to hash.

    Returns:
        Hexadecimal SHA-256.
    """
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        content = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f"{path.relative_to(folder).as_posix()}\0{content}\n".encode())
    return digest.hexdigest()


def build_dataset(package: SourcePackage, archive: Path, config: Config) -> Path:
    """Write one Dataset folder from a downloaded archive.

    Args:
        package: Project to lay out.
        archive: Its GitHub ZIP archive.
        config: Paths and settings.

    Returns:
        The Dataset folder.

    Raises:
        FileExistsError: If the folder already exists.
        ValueError: If the code differs from the code used in the competition.
    """
    target = config.output_root / package.dataset
    if target.exists():
        raise FileExistsError(f"{target} already exists; move it away to rebuild")
    config.output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=config.output_root) as temporary:
        stage = Path(temporary) / package.dataset
        extract_kept_files(archive, package.kept, stage / package.folder)
        digest = folder_digest(stage / package.folder / "src")
        if digest != package.src_sha256:
            raise ValueError(f"{package.dataset}: src/ has digest {digest}")
        provenance = {
            "dataset": package.dataset,
            package.key: {
                "repository": package.repository,
                "commit": package.commit,
                "license": package.licence,
                "src_sha256": digest,
            },
        }
        metadata = {
            "id": f"{config.username}/{package.dataset}",
            "title": package.dataset,
            "licenses": [{"name": "other"}],
        }
        for name, value in (
            ("provenance.json", provenance),
            ("dataset-metadata.json", metadata),
        ):
            (stage / name).write_text(json.dumps(value, indent=2) + "\n")
        shutil.move(str(stage), str(target))
    return target


def main(config: Config) -> None:
    """Download and lay out every package.

    Args:
        config: Paths and settings.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for package in PACKAGES:
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / f"{package.dataset}.zip"
            download_archive(package, archive, config.download_timeout_s)
            target = build_dataset(package, archive, config)
        LOGGER.info("Wrote %s", target)


if __name__ == "__main__":
    main(Config())

"""Download the official source files of the structure database with checksums.

Overview:
    Every source goes into its own directory under ``data/external/``. Files are
    fetched with curl (redirects, retries, resume) and checked against the
    publisher's checksum when one is published (PubChem ``.md5`` files, Zenodo
    record checksums) or the SHA-256 recorded at the first download (COCONUT),
    otherwise against the server's Content-Length. Each directory gets a
    ``SOURCES.json`` with the URL, size, MD5, SHA-256, Last-Modified time and
    licence of every file. Downloaded files are only hashed here, never opened as
    code or parsed.

Inputs:
    Internet access to ftp.ncbi.nlm.nih.gov, coconut.s3.uni-jena.de, zenodo.org
    and www.npatlas.org.

Outputs:
    data/external/<source>/<files>, data/external/<source>/SOURCES.json and a run
    log under data/external/download_logs/.

Usage:
    .venv/bin/python -I pipeline/1_build_db/download_sources.py
    .venv/bin/python -I pipeline/1_build_db/download_sources.py lotus_260413
    .venv/bin/python -I pipeline/1_build_db/download_sources.py --plan

    Without names every source is fetched; ``--plan`` only lists the files. A rerun
    skips files already recorded in SOURCES.json and resumes partial downloads.
    PubChem replaces its files regularly, so a later download is a newer snapshot
    than the one used in the competition (2026-12-06).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

LOGGER = logging.getLogger("download_sources")
PUBCHEM_BASE = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/"
RECORD_NAME = "SOURCES.json"
HEX32 = re.compile(r"^[0-9a-f]{32}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class FileSpec:
    """One file to download.

    Attributes:
        url: Download URL.
        name: File name inside the source directory.
        md5: Expected MD5 published with the file, if any.
        sha256: Expected SHA-256 published with the file, if any.
        md5_url: URL of a published ``.md5`` file to read before downloading.
    """

    url: str
    name: str
    md5: str | None = None
    sha256: str | None = None
    md5_url: str | None = None


@dataclass(frozen=True)
class SourceSpec:
    """One source and the files it contributes.

    Attributes:
        name: Directory name under the download root.
        title: Human-readable name of the source.
        version: Release or date of the files.
        licence: Licence of the files as stated by the publisher.
        files: Files with fixed URLs.
        zenodo_record: Zenodo record whose files are listed at run time.
        zenodo_pattern: Regular expression selecting files of the Zenodo record.
    """

    name: str
    title: str
    version: str
    licence: str
    files: tuple[FileSpec, ...] = ()
    zenodo_record: str | None = None
    zenodo_pattern: str | None = None


SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec(
        name="pubchem_extras_20261207",
        title="PubChem Compound Extras",
        version="files dated 2026-12-06 on the FTP listing (see last_modified)",
        licence="NCBI/PubChem: public data without use restrictions (https://www.ncbi.nlm.nih.gov/home/about/policies/)",
        files=tuple(
            FileSpec(PUBCHEM_BASE + name, name, md5_url=PUBCHEM_BASE + name + ".md5")
            for name in (
                "CID-SMILES.gz",
                "CID-InChI-Key.gz",
                "CID-Mass.gz",
                "CID-SID.gz",
                "CID-PMID.gz",
                "CID-Patent.gz",
            )
        ),
    ),
    SourceSpec(
        name="coconut_2026-11",
        title="COCONUT lite CSV",
        version="2026-11",
        licence="CC0 1.0",
        files=(
            FileSpec(
                "https://coconut.s3.uni-jena.de/prod/downloads/2026-11/coconut_csv_lite-11-2026.zip",
                "coconut_csv_lite-11-2026.zip",
                sha256="81f3edc1731f01da289fe6b84d162667863e331d52041a781565e1af2eb79939",
            ),
        ),
    ),
    SourceSpec(
        name="lotus_260413",
        title="LOTUS frozen dataset union wikidata (with metadata)",
        version="260413, Zenodo record 19360665 (2026-04-13)",
        licence="CC BY 4.0",
        zenodo_record="19360665",
        zenodo_pattern=r"^260413_frozen_metadata\.csv\.gz$",
    ),
    SourceSpec(
        name="npatlas_202409",
        title="The Natural Products Atlas, full download",
        version="NPAtlas_download.tsv, Last-Modified 2024-09-13",
        licence="CC BY-NC 4.0",
        files=(
            FileSpec(
                "https://www.npatlas.org/static/downloads/NPAtlas_download.tsv",
                "NPAtlas_download.tsv",
            ),
        ),
    ),
)


@dataclass
class Config:
    """Runtime settings.

    Attributes:
        root: Directory that receives one subdirectory per source.
        log_dir: Directory for the run log.
        sources: Names of the sources to fetch; empty means all.
        plan_only: List the files without downloading.
        workers: Number of files downloaded at the same time.
        max_seconds_per_file: curl time limit for one file.
        request_timeout_s: Time limit for small requests (HEAD, .md5, Zenodo record).
    """

    root: Path = Path("data/external")
    log_dir: Path = Path("data/external/download_logs")
    sources: list[str] = field(default_factory=list)
    plan_only: bool = False
    workers: int = 4
    max_seconds_per_file: int = 4 * 3600
    request_timeout_s: int = 120


def setup_logging(log_dir: Path) -> Path:
    """Log to the console and to a timestamped file.

    Args:
        log_dir: Directory for the log file.

    Returns:
        Path of the log file.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"download_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(path)):
        handler.setFormatter(formatter)
        LOGGER.addHandler(handler)
    return path


def fetch_text(url: str, timeout_s: int) -> str:
    """Return a small text response, such as a ``.md5`` file or a Zenodo record.

    Args:
        url: URL to read.
        timeout_s: Time limit in seconds.

    Returns:
        Decoded response body.

    Raises:
        RuntimeError: If curl fails after its retries.
    """
    # curl retries transient failures (zenodo.org timed out once in the TLS handshake).
    result = subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "5",
            "--retry-delay",
            "10",
            "--retry-all-errors",
            "--max-time",
            str(timeout_s),
            url,
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"{url}: curl exit code {result.returncode}: {message}")
    return result.stdout.decode("utf-8")


def head_headers(url: str, timeout_s: int) -> dict[str, str]:
    """Read the final response headers of a URL after redirects.

    Args:
        url: URL to inspect.
        timeout_s: Time limit in seconds.

    Returns:
        Lower-case header names mapped to values; empty when the request fails.
    """
    result = subprocess.run(
        ["curl", "--silent", "--head", "--location", "--max-time", str(timeout_s), url],
        capture_output=True,
        text=True,
        check=False,
    )
    headers: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if line.upper().startswith("HTTP/"):
            headers = {}  # Keep only the last response of a redirect chain.
        elif ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
    return headers


def resolve_files(source: SourceSpec, config: Config) -> list[FileSpec]:
    """List the files of a source, reading the Zenodo record when needed.

    Args:
        source: Source description.
        config: Runtime settings.

    Returns:
        Files to download, with published checksums when available.

    Raises:
        ValueError: If a Zenodo pattern matches no file.
    """
    files = list(source.files)
    if source.zenodo_record:
        record = json.loads(
            fetch_text(
                f"https://zenodo.org/api/records/{source.zenodo_record}",
                config.request_timeout_s,
            )
        )
        pattern = re.compile(source.zenodo_pattern or ".*")
        matched = 0
        for entry in record.get("files", []):
            key = str(entry.get("key", ""))
            if not pattern.search(key):
                continue
            checksum = str(entry.get("checksum", ""))
            md5 = checksum.removeprefix("md5:") if checksum.startswith("md5:") else None
            files.append(FileSpec(url=str(entry["links"]["self"]), name=key, md5=md5))
            matched += 1
        if matched == 0:
            raise ValueError(
                f"{source.name}: no Zenodo file matches {source.zenodo_pattern}"
            )
    for spec in files:
        if Path(spec.name).name != spec.name or spec.name.startswith("."):
            raise ValueError(f"{source.name}: unsafe file name {spec.name!r}")
    return sorted(files, key=lambda spec: spec.name)


def prepare_directory(directory: Path, files: list[FileSpec]) -> None:
    """Create the source directory, or accept it if it holds only this script's files.

    Args:
        directory: Source directory.
        files: Files expected in it.

    Raises:
        RuntimeError: If the directory holds anything else.
    """
    allowed = (
        {RECORD_NAME}
        | {spec.name for spec in files}
        | {spec.name + ".part" for spec in files}
    )
    if directory.exists():
        unknown = sorted(
            path.name for path in directory.iterdir() if path.name not in allowed
        )
        if unknown:
            raise RuntimeError(
                f"{directory} holds files this script did not write: {unknown[:5]}"
            )
    directory.mkdir(parents=True, exist_ok=True)


def file_hashes(path: Path) -> tuple[str, str]:
    """Return the MD5 and SHA-256 of a file.

    Args:
        path: File to hash.

    Returns:
        Hex MD5 and hex SHA-256.
    """
    md5, sha256 = hashlib.md5(), hashlib.sha256()  # noqa: S324 - MD5 only to compare with publishers
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            md5.update(block)
            sha256.update(block)
    return md5.hexdigest(), sha256.hexdigest()


class RecordBook:
    """Thread-safe reader and writer of every source's SOURCES.json."""

    def __init__(self) -> None:
        """Create the book with one lock shared by all writers."""
        self._lock = threading.Lock()

    def load(self, directory: Path) -> dict:
        """Read a source record, or return an empty one.

        Args:
            directory: Source directory.

        Returns:
            The parsed record.
        """
        path = directory / RECORD_NAME
        return json.loads(path.read_text()) if path.exists() else {"files": {}}

    def add(self, directory: Path, source: SourceSpec, name: str, entry: dict) -> None:
        """Add one verified file to the source record and rewrite it atomically.

        Args:
            directory: Source directory.
            source: Source description.
            name: File name.
            entry: Verified facts about the file.
        """
        with self._lock:
            record = self.load(directory)
            record.update(
                source=source.name,
                title=source.title,
                version=source.version,
                licence=source.licence,
                zenodo_record=source.zenodo_record,
            )
            record["files"][name] = entry
            temporary = directory / (RECORD_NAME + ".tmp")
            temporary.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
            temporary.replace(directory / RECORD_NAME)


def run_curl(url: str, target: Path, config: Config, resume: bool) -> int:
    """Download a URL into a partial file with curl.

    Args:
        url: Download URL.
        target: Partial file to write or extend.
        config: Runtime settings.
        resume: Whether to continue an existing partial file.

    Returns:
        The curl exit code.
    """
    command = [
        "curl",
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--retry",
        "5",
        "--retry-delay",
        "15",
        "--max-time",
        str(config.max_seconds_per_file),
        "--output",
        str(target),
    ]
    if resume:
        command[1:1] = ["--continue-at", "-"]
    return subprocess.run([*command, url], check=False).returncode


def download_file(
    source: SourceSpec,
    spec: FileSpec,
    directory: Path,
    config: Config,
    book: RecordBook,
) -> str:
    """Download, verify and record one file.

    Args:
        source: Source description.
        spec: File to fetch.
        directory: Source directory.
        config: Runtime settings.
        book: Shared record writer.

    Returns:
        A short status: ``skipped`` or ``verified by <method>``.

    Raises:
        RuntimeError: If the download fails or a check does not match.
    """
    final, partial = directory / spec.name, directory / (spec.name + ".part")
    if final.exists() and spec.name in book.load(directory)["files"]:
        return "skipped"
    expected_md5 = spec.md5
    if spec.md5_url:
        published = fetch_text(spec.md5_url, config.request_timeout_s).split()
        expected_md5 = published[0].lower() if published else None
        if not expected_md5 or not HEX32.match(expected_md5):
            raise RuntimeError(f"{spec.name}: unreadable published MD5 {published[:1]}")
    headers = head_headers(spec.url, config.request_timeout_s)
    length = (
        int(headers["content-length"])
        if headers.get("content-length", "").isdigit()
        else None
    )
    if final.exists():
        final.replace(partial)  # Verified bytes were never recorded; check them again.
    if not (
        partial.exists() and length is not None and partial.stat().st_size == length
    ):
        code = run_curl(spec.url, partial, config, resume=partial.exists())
        if code == 33:  # The server refused a byte range: start again from zero.
            partial.unlink()
            code = run_curl(spec.url, partial, config, resume=False)
        if code != 0:
            raise RuntimeError(f"{spec.name}: curl exit code {code}; rerun to resume")
    md5, sha256 = file_hashes(partial)
    size = partial.stat().st_size
    if expected_md5 and md5 != expected_md5:
        partial.unlink()
        raise RuntimeError(
            f"{spec.name}: MD5 {md5} != published {expected_md5}; partial file removed"
        )
    if spec.sha256 and sha256 != spec.sha256:
        partial.unlink()
        raise RuntimeError(
            f"{spec.name}: SHA-256 {sha256} != published {spec.sha256};"
            " partial file removed"
        )
    if not expected_md5 and not spec.sha256:
        if length is None:
            raise RuntimeError(
                f"{spec.name}: no checksum and no Content-Length to verify against"
            )
        if size != length:
            raise RuntimeError(
                f"{spec.name}: {size} bytes != Content-Length {length}; rerun to resume"
            )
    method = "md5" if expected_md5 else ("sha256" if spec.sha256 else "content-length")
    partial.replace(final)
    book.add(
        directory,
        source,
        spec.name,
        {
            "url": spec.url,
            "bytes": size,
            "md5": md5,
            "sha256": sha256,
            "verified_by": method,
            "last_modified": headers.get("last-modified"),
            "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    return f"verified by {method}"


def plan(config: Config) -> list[tuple[SourceSpec, FileSpec, Path]]:
    """Resolve the files of the selected sources.

    Args:
        config: Runtime settings.

    Returns:
        (source, file, directory) for every file to fetch.

    Raises:
        ValueError: If an unknown source name is requested.
    """
    known = {source.name: source for source in SOURCES}
    unknown = sorted(set(config.sources) - set(known))
    if unknown:
        raise ValueError(f"Unknown sources {unknown}; choose from {sorted(known)}")
    selected = (
        [known[name] for name in config.sources] if config.sources else list(SOURCES)
    )
    jobs = []
    for source in selected:
        directory = config.root / source.name
        for spec in resolve_files(source, config):
            jobs.append((source, spec, directory))
    return jobs


def main(config: Config) -> int:
    """Download every selected file and report failures.

    Args:
        config: Runtime settings.

    Returns:
        Process exit code: 0 when every file is verified, 1 otherwise.
    """
    log_path = setup_logging(config.log_dir)
    LOGGER.info("Log file: %s", log_path)
    jobs = plan(config)
    for source, spec, directory in jobs:
        LOGGER.info("Planned %s/%s <- %s", directory.name, spec.name, spec.url)
    if config.plan_only:
        return 0
    by_directory: dict[Path, list[FileSpec]] = {}
    for _, spec, directory in jobs:
        by_directory.setdefault(directory, []).append(spec)
    for directory, files in by_directory.items():
        prepare_directory(directory, files)
    book, failures = RecordBook(), []
    with ThreadPoolExecutor(max_workers=config.workers) as pool:
        futures = {
            pool.submit(
                download_file, source, spec, directory, config, book
            ): f"{directory.name}/{spec.name}"
            for source, spec, directory in jobs
        }
        for future in as_completed(futures):
            label = futures[future]
            try:
                LOGGER.info("%s: %s", label, future.result())
            except Exception as error:  # noqa: BLE001 - report every file, then fail at the end
                failures.append(label)
                LOGGER.error("%s: %s", label, error)
    if failures:
        LOGGER.error("%d of %d files failed: %s", len(failures), len(jobs), failures)
        return 1
    LOGGER.info("All %d files verified", len(jobs))
    return 0


def parse_args() -> Config:
    """Build the configuration from the command line.

    Returns:
        Runtime settings.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sources", nargs="*", help="source names; default all")
    parser.add_argument(
        "--plan", action="store_true", help="list the files without downloading"
    )
    parser.add_argument("--workers", type=int, default=Config.workers)
    args = parser.parse_args()
    return Config(sources=args.sources, plan_only=args.plan, workers=args.workers)


if __name__ == "__main__":
    sys.exit(main(parse_args()))

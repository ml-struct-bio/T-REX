#!/usr/bin/env python3
"""Check built distributions: no private runtime files or external checkouts, and nothing missing.

The wheel must ship every packaged data file under ``trex/data``. The source distribution must
be a usable source tree: the backend plugins, ``uv.lock``, the packaged data and every test
file and fixture, not only the ``*.py`` modules.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import zipfile

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
#: Source-tree paths whose files each distribution must contain (relative to the repository root).
WHEEL_REQUIRED = ("trex/data",)
SDIST_REQUIRED = ("LICENSE", "uv.lock", "plugins", "trex/data", "trex/tests")
#: Local outputs that are never part of a distribution (when the source tree is not a Git checkout).
_LOCAL_OUTPUTS = {"__pycache__", ".pytest_cache", "build", "dist"}


def unexpected_members(names: list[str], *, wheel: bool) -> list[str]:
    unexpected = []
    for name in names:
        path = PurePosixPath(name)
        parts = path.parts
        private = (
            path.is_absolute()
            or ".." in parts
            or any(part in {".git", "__pycache__", "slurm_logs", "internal", "audit", "reviews"}
                   or part.startswith(".venv") for part in parts)
            or path.name.startswith(".env")
            or path.suffix in {".pyc", ".pyo"}
        )
        external_checkout = (
            bool(parts) and parts[0] == "external"
            and name != "external/README.md"
            and not (len(parts) == 3 and parts[1] == "patches" and path.suffix == ".patch")
        )
        if private or external_checkout or (wheel and name.startswith("trex/tests/")):
            unexpected.append(name)
    return unexpected


def source_files(root: Path, paths: tuple[str, ...]) -> list[str]:
    """Files under ``paths``: the tracked files of a Git checkout, else every file on disk."""
    if (root / ".git").exists():
        listed = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--", *paths],
                                check=True, capture_output=True, text=True).stdout
        return sorted(name for name in listed.split("\0") if name)
    found = []
    for path in paths:
        source = root / path
        candidates = [source] if source.is_file() else sorted(source.rglob("*"))
        for candidate in candidates:
            relative = candidate.relative_to(root)
            if (candidate.is_file() and candidate.suffix not in {".pyc", ".pyo"}
                    and not _LOCAL_OUTPUTS.intersection(relative.parts)
                    and not any(part.endswith(".egg-info") for part in relative.parts)):
                found.append(relative.as_posix())
    return found


def missing_members(names: list[str], required: list[str]) -> list[str]:
    present = set(names)
    return [name for name in required if name not in present]


def check_distribution(path: Path, *, required: list[str] | None = None) -> dict[str, object]:
    wheel = path.suffix == ".whl"
    if wheel:
        with zipfile.ZipFile(path) as archive:
            corrupt = archive.testzip()
            if corrupt:
                raise ValueError(f"Corrupt wheel member: {corrupt}")
            names = [info.filename for info in archive.infolist() if not info.is_dir()]
    else:
        with tarfile.open(path) as archive:
            names = [member.name.partition("/")[2] for member in archive.getmembers()
                     if member.isfile() or member.issym() or member.islnk()]
    unexpected = unexpected_members(names, wheel=wheel)
    if unexpected:
        raise ValueError(f"{path.name}: unexpected distribution files: {unexpected}")
    missing = missing_members(names, required or [])
    if missing:
        raise ValueError(f"{path.name}: missing distribution files: {missing}")
    return {"file": path.name, "members": len(names), "required_present": len(required or []),
            "bytes": path.stat().st_size}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=REPOSITORY_ROOT,
                        help="source tree the distributions were built from (default: this checkout)")
    args = parser.parse_args()
    wheels = list(args.dist_dir.glob("*.whl"))
    sources = list(args.dist_dir.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1:
        parser.error("expected exactly one wheel and one source distribution")
    root = args.repo.resolve()
    reports = [check_distribution(wheels[0], required=source_files(root, WHEEL_REQUIRED)),
               check_distribution(sources[0], required=source_files(root, SDIST_REQUIRED))]
    print(json.dumps({"ok": True, "distributions": reports}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

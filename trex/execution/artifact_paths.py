"""Controller-side execution artifact locations shared by writers and readers.

Native outputs and progress-owned files need not share a directory. These
helpers locate existing layouts; they never rewrite recorded identity paths.
"""
from __future__ import annotations

import os
from pathlib import Path

WORKER_RECEIPT_NAME = "trex_worker_state.json"


def _path(value: str | Path | None) -> Path | None:
    return Path(value) if isinstance(value, (str, Path)) and value else None


def artifact_directory(*, output_dir=None, progress_path=None) -> Path | None:
    """Existing sidecar convention: progress parent, otherwise parser output."""
    progress = _path(progress_path)
    return progress.parent if progress is not None else _path(output_dir)


def worker_receipt_path(*, output_dir=None, progress_path=None) -> Path | None:
    directory = artifact_directory(output_dir=output_dir, progress_path=progress_path)
    return directory / WORKER_RECEIPT_NAME if directory is not None else None


def progress_artifact(progress_path, name) -> Path | None:
    """Locate a progress-owned artifact without falling back to native output."""
    progress = _path(progress_path)
    return progress.parent / name if progress is not None else None


def resolve_worker_log(*, output_dir=None, progress_path=None, worker_log_path=None,
                       probe_relative=True) -> tuple[Path | None, str | None]:
    """Select the recorded log, or the established unrecorded-log convention.

    Explicit missing/unreadable logs never borrow another file. Only records
    without a log path may probe the parent of a results/ directory. Reports
    disable relative probing because archived relative paths have no known base.
    Return a lookup error alongside the original path so diagnosis can retain it.
    """
    if worker_log_path is not None and worker_log_path != "":
        path = _path(worker_log_path)
        if path is None:
            return None, "TypeError: worker_log_path is not a path"
        try:
            encoded = os.fsencode(path)
            if b"\x00" in encoded:
                raise ValueError("embedded null byte in worker_log_path")
        except ValueError as exc:
            return None, f"{type(exc).__name__}: {exc}"
        return path, None
    directory = artifact_directory(output_dir=output_dir, progress_path=progress_path)
    if directory is None:
        return None, None
    path = directory / "worker.log"
    if directory.name == "results" and (probe_relative or path.is_absolute()):
        try:
            if not path.is_file():
                path = directory.parent / "worker.log"
        except OSError as exc:
            return path, f"{type(exc).__name__}: {exc}"
    return path, None

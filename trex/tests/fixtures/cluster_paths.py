"""Cluster-only storage named by frozen configs and archived evidence.

Frozen campaign configs can pin absolute target structures and residue maps on a
cluster's project storage. The same storage can be reached through more than one mount
spelling, so a resolved path may carry any root listed in ``CLUSTER_STORAGE``. The roots
come from ``TREX_TEST_CLUSTER_STORAGE`` (colon-separated absolute paths) and default to
the generic ``DEFAULT_STORAGE``. None of it exists on CI or a laptop. A test that needs
unmounted storage can only be skipped. Where the storage is mounted, nothing is excused:
a missing file there is a real failure.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable

STORAGE_ENV = "TREX_TEST_CLUSTER_STORAGE"
DEFAULT_STORAGE = ("/cluster/project", "/mnt/project", "/mnt/cluster/project", "/cluster/scratch")


def storage_roots(value: str | None = None) -> tuple[Path, ...]:
    """Cluster storage roots: ``value``, else ``TREX_TEST_CLUSTER_STORAGE``, else ``DEFAULT_STORAGE``."""
    value = os.environ.get(STORAGE_ENV) if value is None else value
    roots = [part.rstrip("/") for part in (value or "").split(":") if part.strip("/")] or list(DEFAULT_STORAGE)
    if any(not root.startswith("/") for root in roots):
        raise ValueError(f"{STORAGE_ENV} lists absolute paths only")
    return tuple(Path(root) for root in roots)


CLUSTER_STORAGE = storage_roots()


def _cluster_path(roots: Iterable[Path]) -> re.Pattern:
    """An absolute path under a cluster root; not the same names inside another path such as a
    checkout under ~/cluster/project."""
    names = "|".join(re.escape(str(root)) for root in sorted(roots, key=lambda root: -len(str(root))))
    return re.compile(r"(?<![\w./~-])(?:" + names + r")/[^\s'\",;)\]}]+")


def cluster_storage_mounted() -> bool:
    return any(root.is_dir() for root in CLUSTER_STORAGE)


def unavailable_cluster_paths(texts: Iterable[object]) -> list[str]:
    """Cluster paths named in ``texts`` that are absent because the storage is not mounted here."""
    reference = Path("/data/trex/reference")
    absent = set()
    mounted = cluster_storage_mounted()
    cluster_path = _cluster_path(CLUSTER_STORAGE)
    for text in texts:
        if not text:
            continue
        if not reference.is_dir():
            absent.update(re.findall(r"(?<![\w./~-])/data/trex/reference/[^\s'\",;)\]}]+", str(text)))
        if not mounted:
            absent.update(cluster_path.findall(str(text)))
    return sorted({path.rstrip(".:") for path in absent if not Path(path.rstrip(".:")).exists()})

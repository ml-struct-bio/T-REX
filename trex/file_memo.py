"""Per-process content digests memoized by exact file identity.

Every decision projection re-hashes the same immutable worker outputs, AF2 reports and frozen
input copies (``campaign_runtime.parent_geometry``) and the structural-root pool's design files
(``structural_roots``, ``clustering_cache``). These helpers return exactly what a fresh read
would return while the file's identity ``(device, inode, size, mtime_ns, ctime_ns)`` is
unchanged: any write or atomic replace changes mtime/ctime (and usually the inode), so changed
content is hashed again on the next call. A value is stored only when the identity was the same
before and after it was computed. Failures are never memoized: a missing or unreadable file
takes the caller's original code path (and its original error) on every call. Nothing here is
authority by itself; callers keep their content checks and only skip the recomputation of an
unchanged file.

Racy timestamps (the case git calls "racily clean"): a file rewritten in place with the same
size within one timestamp tick of its previous write keeps all five identity fields. A value is
therefore stored only for files whose mtime and ctime were already at least ``RACY_MARGIN_S`` in
the past when the computation began; a newer file is hashed again on every call. Any later write
or ``utime`` of a stored file sets its ctime to the time of that change, which differs from the
stored ctime, so the change is always seen.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Callable

LIMIT = 1 << 18  # entries per table; a full table is cleared (bounded memory, never a stale hit)
RACY_MARGIN_S = 5.0  # store only identities whose last change is at least this old (see the docstring)

_lock = threading.Lock()
_tables: dict[str, dict] = {}


def signature(path) -> tuple | None:
    """``(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)``, or None when the file cannot be stat'ed."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def settled(sig, now_ns: int) -> bool:
    """Whether identity ``sig`` last changed at least ``RACY_MARGIN_S`` before ``now_ns`` (never for None)."""
    return sig is not None and now_ns - max(sig[3], sig[4]) >= RACY_MARGIN_S * 1e9


def _get(table: str, key):
    with _lock:
        return _tables.get(table, {}).get(key)


def _put(table: str, key, value) -> None:
    with _lock:
        entries = _tables.setdefault(table, {})
        if len(entries) >= LIMIT:
            entries.clear()
        entries[key] = value


def clear() -> None:
    with _lock:
        _tables.clear()


def sha256(path, compute: Callable[[Path], str] | None = None) -> str:
    """``compute(path)`` (default ``af2_observation.file_sha256``), recomputed only when the file
    identity changed. ``compute`` is the caller's own hash function, so a miss behaves exactly like
    an unmemoized call (its reads, checks and errors)."""
    if compute is None:
        from .af2_observation import file_sha256 as compute
    path = Path(path)
    started = time.time_ns()
    before = signature(path)
    if before is None:
        return compute(path)  # the original error for a missing/unreadable file
    key = (os.fspath(path), getattr(compute, "__qualname__", repr(compute)), before)
    value = _get("sha256", key)
    if value is None:
        value = compute(path)
        if signature(path) == before and settled(before, started):
            _put("sha256", key, value)
    return value


def remember(table: str, key, paths, compute):
    """``compute()`` memoized under ``key`` while every file in ``paths`` keeps its identity.

    ``compute`` returns ``(value, paths_read)``: the value and the files it depends on beyond
    ``paths`` (e.g. a frozen copy it created). A file without an identity (absent) is never memoized."""
    paths = [os.fspath(p) for p in paths]
    hit = _get(table, key)
    if hit is not None:
        value, identities = hit
        if all(signature(p) == sig for p, sig in identities):
            return value
    started = time.time_ns()
    before = [(p, signature(p)) for p in paths]
    value, extra = compute()
    identities = before + [(os.fspath(p), signature(p)) for p in extra]
    if all(settled(sig, started) for _, sig in identities) and all(
            signature(p) == sig for p, sig in before):
        _put(table, key, (value, tuple(identities)))
    return value

"""Per-process content digests memoized by exact file identity.

Every decision projection re-hashes the same immutable worker outputs, AF2 reports and frozen
input copies (``campaign_runtime.parent_geometry``). These helpers return exactly what a fresh read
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

import errno
import os
import threading
import time
from pathlib import Path
from stat import S_ISREG
from typing import Callable

LIMIT = 1 << 18  # entries per table; a full table is cleared (bounded memory, never a stale hit)
RACY_MARGIN_S = 5.0  # store only identities whose last change is at least this old (see the docstring)
PREFETCH_THREADS = 16  # a network file system stat waits on the server, so threads overlap the waits

_lock = threading.Lock()
_tables: dict[str, dict] = {}
_scope = threading.local()
_ABSENT = (errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP)  # errors pathlib's is_file reports as False


class StatOnce:
    """Wraps calls so that, on the calling thread, each path is stat'ed once across all of them.

    For the reads of one archive snapshot (a tick's evidence stages): the first ``os.stat`` of a
    path, or its OSError, answers every later ``signature`` and ``is_file`` of that path in calls
    wrapped by the same instance, including the after-checks of ``sha256`` and ``remember``. A file
    that changes meanwhile is seen as changed by the next stat outside the instance (the next tick)."""

    def __init__(self):
        self.stats: dict = {}

    def __call__(self, fn):
        def wrapped(*args, **kwargs):
            outer, _scope.stats = getattr(_scope, "stats", None), self.stats
            try:
                return fn(*args, **kwargs)
            finally:
                _scope.stats = outer
        return wrapped

    def prefetch(self, paths) -> None:
        """Take the first ``os.stat`` (or its OSError) of each path now, ``PREFETCH_THREADS`` at a time.

        It is the value the path's first use in this instance would store, only taken earlier."""
        todo = [p for p in dict.fromkeys(map(os.fspath, paths)) if p not in self.stats]

        def first_stat(path):
            try:
                return os.stat(path)
            except OSError as exc:
                return exc
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(PREFETCH_THREADS) as pool:
            for path, value in zip(todo, pool.map(first_stat, todo)):
                self.stats.setdefault(path, value)


def known_paths(*tables) -> list:
    """The files whose identities the named tables hold: what their next hits stat."""
    paths = {}
    with _lock:
        for name in tables:
            for key, entry in _tables.get(name, {}).items():
                for path in ([key[0]] if name == "sha256" else [p for p, _ in entry[1]]):
                    paths[path] = None
    return list(paths)


def stat(path) -> os.stat_result:
    """``os.stat(path)``; inside a ``StatOnce`` call the path's first result or OSError is reused."""
    stats = getattr(_scope, "stats", None)
    if stats is None:
        return os.stat(path)
    key = os.fspath(path)
    if key not in stats:
        try:
            stats[key] = os.stat(key)
        except OSError as exc:
            stats[key] = exc
    if isinstance(stats[key], OSError):
        raise stats[key].with_traceback(None)
    return stats[key]


def is_file(path) -> bool:
    """``Path(path).is_file()``, read through ``stat``."""
    try:
        return S_ISREG(stat(path).st_mode)
    except OSError as exc:
        if exc.errno not in _ABSENT:
            raise
        return False
    except ValueError:
        return False


def signature(path) -> tuple | None:
    """``(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)``, or None when the file cannot be stat'ed."""
    try:
        st = stat(path)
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

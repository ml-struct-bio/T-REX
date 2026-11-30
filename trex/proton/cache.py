"""Per-process verification caches keyed by exact file identity.

Every Proton projection re-verifies registrations, plans, receipts and the
archive rows they bind. These helpers make repeated verification cheap without
trusting a path: a cached result is reused only while the file's
``(device, inode, size, mtime_ns, ctime_ns)`` signature is unchanged. Any write
or atomic replace changes mtime/ctime (and usually the inode), so drift is still
detected on the next call. Nothing here is execution authority by itself; the
callers keep their existing content checks and only skip recomputation.

* ``sha256``/``matches``: content hash memoized by file signature.
* ``checked_json``: hash-checked JSON parse; callers get a private deep copy.
* ``result_index``/``candidate_index``: one archive row index per archive file
  revision (shared by a projection and by a reservation transaction), so
  nothing re-scans and deep-copies the whole archive under the ledger flock.
* ``verified_observation``: memoized raw-array re-verification of an AF2
  receipt, keyed by the receipt and every artifact it reads.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

from ..af2_observation import file_sha256
from ..identity import require_digest

_LIMIT = 8192
_SHA: dict = {}
_JSON: dict = {}
_INDEX: dict = {}
_PREFIX: dict = {}
_OBSERVATIONS: dict = {}


def signature(path) -> tuple | None:
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _bounded(cache: dict) -> dict:
    if len(cache) > _LIMIT:
        cache.clear()
    return cache


def sha256(path) -> str:
    """Content SHA256; recomputed whenever the file signature changes."""
    path = Path(path)
    key = (str(path.resolve()), signature(path))
    if key[1] is None:
        raise FileNotFoundError(str(path))
    value = _SHA.get(key)
    if value is None:
        value = file_sha256(path)
        if signature(path) == key[1]:  # unchanged while hashing
            _bounded(_SHA)[key] = value
    return value


def matches(path, expected: str) -> bool:
    return sha256(path) == require_digest(expected)


def checked_json(path, sha: str):
    """Parse a JSON receipt only if its bytes still have the registered digest."""
    path = Path(path)
    require_digest(sha)
    sig = signature(path)
    if sig is None:
        raise FileNotFoundError(str(path))
    key = (str(path.resolve()), sig, sha)
    value = _JSON.get(key)
    if value is None:
        raw = path.read_bytes()  # hash exactly the bytes that are parsed
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("Registered receipt changed")
        value = json.loads(raw)
        if signature(path) == sig:
            _bounded(_JSON)[key] = value
            _bounded(_SHA)[(key[0], sig)] = sha
    return copy.deepcopy(value)


def json_file(path):
    """Parsed JSON memoized by file signature (no digest binding; callers that
    need one use ``checked_json``). Returns a private deep copy."""
    path = Path(path)
    sig = signature(path)
    if sig is None:
        raise FileNotFoundError(str(path))
    key = ("json", str(path.resolve()), sig)
    value = _JSON.get(key)
    if value is None:
        value = json.loads(path.read_text())
        if signature(path) == sig:
            _bounded(_JSON)[key] = value
    return copy.deepcopy(value)


_MEMO: dict = {}


def memo_files(kind: str, paths, extra, compute):
    """Memoize a *successful* deterministic check over files (e.g. a PDB parse).

    Keyed by every input file's signature plus ``extra``; failures are never
    cached, so a broken input is re-examined on every call.
    """
    paths = [Path(p) for p in paths]
    files = tuple((str(p.resolve()), signature(p)) for p in paths)
    key = (kind, files, extra)
    if key in _MEMO:
        return _MEMO[key]
    value = compute()
    if tuple((str(p.resolve()), signature(p)) for p in paths) == files:
        _bounded(_MEMO)[key] = value
    return value


def _archive_key(archive, filename: str):
    root = Path(archive.root)
    return (str(root.resolve()), filename, signature(root / filename),
            signature(root / "operator_interruptions.json"))


def result_index(archive, *, append_only_prefix: bool = False) -> dict:
    """result_id -> [ResultRecord] for the current archive revision (read-only).

    ``append_only_prefix=True`` (verification of *existing* digest-bound row
    references, e.g. inside a reservation transaction) may return the newest
    index of the same file if the file only grew since: the archive is
    append-only, every reference carries its row digest, and callers refresh
    fully on a miss. Nothing then rescans the archive under the ledger flock
    just because a worker appended an unrelated row.
    """
    from ..schemas import ResultRecord
    key = _archive_key(archive, "result_records.jsonl")
    index = _INDEX.get(key)
    if index is None and append_only_prefix:
        prefix = _PREFIX.get(key[:2])
        if (prefix is not None and key[2] is not None and prefix[0][2] is not None
                and key[2][:2] == prefix[0][2][:2] and key[2][2] >= prefix[0][2][2] and key[3] == prefix[0][3]):
            return prefix[1]
    if index is None:
        index = {}
        for record in archive.iter_records(ResultRecord):
            index.setdefault(record.result_id, []).append(record)
        if _archive_key(archive, "result_records.jsonl") == key:
            _bounded(_INDEX)[key] = index
            _PREFIX[key[:2]] = (key, index)
    return index


def candidate_index(archive) -> dict:
    """candidate_id -> ActionCandidate for the current archive revision (read-only)."""
    from ..schemas import ActionCandidate
    key = _archive_key(archive, "action_candidates.jsonl")
    index = _INDEX.get(key)
    if index is None:
        index = {c.candidate_id: c for c in archive.iter_records(ActionCandidate)}
        if _archive_key(archive, "action_candidates.jsonl") == key:
            _bounded(_INDEX)[key] = index
    return index


def _observation_dependencies(report: dict, report_dir: Path) -> list[Path]:
    audit = report.get("metric_audit") or {}
    paths = []
    for value in (audit.get("confidence_file"), audit.get("metric_reference_pdb"), report.get("input_pdb")):
        if value:
            path = Path(value)
            paths.append(path if path.is_absolute() else report_dir / path)
    return paths


def verified_observation(report_path, report_sha256: str | None = None) -> tuple[dict, dict]:
    """(report, raw metrics) after ``verify_observation``; memoized by file identity.

    The key covers the receipt and every artifact the verifier reads, so a
    changed confidence array, reference or input invalidates the memo.
    """
    from ..af2_observation import verify_observation
    path = Path(report_path)
    if report_sha256 is not None and not matches(path, report_sha256):
        raise ValueError("AF2 receipt changed")
    report = json.loads(path.read_text())
    dependencies = _observation_dependencies(report, path.parent)
    key = (str(path.resolve()), signature(path), tuple((str(p), signature(p)) for p in dependencies))
    raw = _OBSERVATIONS.get(key)
    if raw is None:
        raw = verify_observation(report, path.parent)
        _bounded(_OBSERVATIONS)[key] = raw
    return report, dict(raw)


def clear() -> None:
    """Drop every memo (tests and long-lived tools may call this explicitly)."""
    for cache in (_SHA, _JSON, _INDEX, _PREFIX, _OBSERVATIONS, _MEMO):
        cache.clear()

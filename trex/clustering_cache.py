"""Exact in-process caches for T-REX clustering passes.

These helpers deliberately cache only *identical full input sets*. They are not
incremental clustering: if a new strict success or near-miss enters a pass, the
full pass is recomputed so a new structure can still merge with any older one.
"""

from __future__ import annotations

import hashlib
import copy
import json
import shutil
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Any

from .foldseek_clusterer import (
    ClusteringResult,
    _record_binder_chain,
    _pdb_for_result,
    _scored_pdb_path,
    cluster_archive_pdbs,
    cluster_structure_files,
)
from .schemas import ResultRecord
from .identity import reported_binder_sequence
from .execution.deadline import PlanningDeadlineReached, check_planning_work
from .sequence_clusterer import (
    SequenceClusteringResult,
    _sequence_for_result,
    cluster_archive_sequences,
)

_MAX_CACHE_ENTRIES = 24
_FOLDSEEK_CACHE: OrderedDict[str, ClusteringResult] = OrderedDict()
_MMSEQS_CACHE: OrderedDict[str, SequenceClusteringResult] = OrderedDict()
_CACHEABLE_STATUSES = {"ok", "no_structures", "no_sequences"}

# Cache the full sequence-extraction input, including identity verification and
# inline sequences. Recovery can change the source without changing a file.
_SEQ_EXTRACT_CACHE: "OrderedDict[tuple, tuple[str, str]]" = OrderedDict()
_MAX_SEQ_EXTRACT_ENTRIES = 8192


def _cached_sequence_for_result(r: ResultRecord, binder_chain_id: str) -> tuple[str, str]:
    art = r.artifacts or {}
    path = _pdb_for_result(r)
    fingerprint = _file_fingerprint(path) if path is not None else {}
    record_chain = _record_binder_chain(r, binder_chain_id)
    key = (
        r.target_id,
        r.result_id,
        tuple(sorted(fingerprint.items())),
        record_chain,
        "output_chain_map" in art,
        reported_binder_sequence(r),
    )
    hit = _SEQ_EXTRACT_CACHE.get(key)
    if hit is not None:
        _SEQ_EXTRACT_CACHE.move_to_end(key)
        return hit
    val = _sequence_for_result(r, binder_chain_id=binder_chain_id)
    _SEQ_EXTRACT_CACHE[key] = val
    _SEQ_EXTRACT_CACHE.move_to_end(key)
    while len(_SEQ_EXTRACT_CACHE) > _MAX_SEQ_EXTRACT_ENTRIES:
        _SEQ_EXTRACT_CACHE.popitem(last=False)
    return val


def _file_fingerprint(path: Path) -> dict[str, Any]:
    check_planning_work()
    try:
        st = path.stat()
        return {
            "path": str(path.resolve()),
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "sha256": _content_sha256(path),
        }
    except PlanningDeadlineReached:
        raise
    except OSError:
        return {"path": str(path), "missing": True}


def _content_sha256(path: Path) -> str:
    # Memoized by exact file identity (trex.file_memo): an unchanged pool file is not read again
    # each decision; a new or changed file is hashed by _content_sha256_uncached.
    check_planning_work()
    from .file_memo import sha256
    return sha256(path, _content_sha256_uncached)


def _content_sha256_uncached(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            check_planning_work()
            digest.update(chunk)
    return digest.hexdigest()


# The content fingerprint of a tool binary (the Foldseek binary is ~0.7 GB)
# is memoized per file identity (resolved path, inode, size, mtime_ns); any replacement of
# the file changes that identity and is hashed again. Memoization does not change the fingerprint.
_BINARY_CONTENT: dict[tuple, dict[str, Any]] = {}


def _binary_fingerprint(binary_name: str) -> dict[str, Any]:
    resolved = shutil.which(binary_name)
    if resolved is None:
        return {"requested": binary_name, "resolved": None}
    path = Path(resolved)
    try:
        st = path.stat()
        identity = (str(path.resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    except OSError:
        identity = None
    content = _BINARY_CONTENT.get(identity) if identity is not None else None
    if content is None:
        content = _file_fingerprint(path)
        if identity is not None and not content.get("missing"):
            _BINARY_CONTENT[identity] = content
    return {
        "requested": binary_name,
        "resolved": str(path.resolve()),
        **content,
    }


def _digest(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _remember(
    cache: OrderedDict[str, Any],
    key: str,
    value: Any,
) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > _MAX_CACHE_ENTRIES:
        cache.popitem(last=False)


# Live re-clustering cadence. During a planning decision, the named Foldseek pools
# (per-tick evidence pools and structural roots) re-cluster only after this many new
# canonical strict successes since the last full pass, or once the last full pass is
# this old; in between each pool reuses its last complete result. Members that arrived
# after that pass have no cluster yet (partial coverage: SU is carried forward and SU
# repeats wait). The campaign's final SU readout re-clusters offline in full.
LIVE_RECLUSTER_STRICT_INTERVAL = 10
LIVE_RECLUSTER_MAX_AGE_S = 1800.0
import threading as _threading
_LIVE_LOCK = _threading.Lock()
# The decision in progress: (campaign key, tick ID, reuse?). Per campaign key: the
# canonical strict count and time of the last full pass, and each pool's last result.
_LIVE_GATE: dict[str, Any] = {"key": None, "tick": None, "reuse": False}
_LIVE_STATE: dict[str, dict[str, Any]] = {}
_LAST_LIVE: dict[tuple[str, str], ClusteringResult] = {}


def begin_live_clustering(campaign_key: str, tick_id: str, strict_count: int, *, now: float | None = None) -> bool:
    """Decide once per planning tick whether the live pools re-cluster; True = full pass."""
    import time
    now = time.time() if now is None else now
    with _LIVE_LOCK:
        if _LIVE_GATE["key"] == campaign_key and _LIVE_GATE["tick"] == tick_id:
            return not _LIVE_GATE["reuse"]
        state = _LIVE_STATE.setdefault(campaign_key, {"strict": None, "at": None})
        refresh = (state["strict"] is None or strict_count - state["strict"] >= LIVE_RECLUSTER_STRICT_INTERVAL
                   or now - state["at"] >= LIVE_RECLUSTER_MAX_AGE_S)
        _LIVE_GATE.update(key=campaign_key, tick=tick_id, reuse=not refresh)
        if refresh:
            state.update(strict=strict_count, at=now)
        return refresh


def end_live_clustering() -> None:
    """Outside a planning decision every pass is a full (exact-input cached) pass."""
    with _LIVE_LOCK:
        _LIVE_GATE.update(key=None, tick=None, reuse=False)


def _live_reuse(pool_scope: str) -> ClusteringResult | None:
    if not pool_scope or pool_scope == "legacy":
        return None
    with _LIVE_LOCK:
        if not _LIVE_GATE["reuse"]:
            return None
        last = _LAST_LIVE.get((_LIVE_GATE["key"], pool_scope))
        tick = _LIVE_GATE["tick"]
    if last is None:
        return None
    reused = _copy_foldseek_result(last)
    return replace(reused, provenance={**reused.provenance, "live_reuse": {
        "tick_id": tick, "reason": f"fewer than {LIVE_RECLUSTER_STRICT_INTERVAL} new canonical strict successes "
                                   f"and less than {LIVE_RECLUSTER_MAX_AGE_S:.0f} s since the last full pass"}})


def _remember_live(pool_scope: str, result: ClusteringResult) -> None:
    if not pool_scope or pool_scope == "legacy" or result.status != "ok":
        return
    with _LIVE_LOCK:
        if _LIVE_GATE["key"] is not None:
            _LAST_LIVE[(_LIVE_GATE["key"], pool_scope)] = _copy_foldseek_result(result)


def _copy_foldseek_result(result: ClusteringResult) -> ClusteringResult:
    return replace(result, cluster_by_result_id=dict(result.cluster_by_result_id), provenance=copy.deepcopy(result.provenance))


def _copy_sequence_result(result: SequenceClusteringResult) -> SequenceClusteringResult:
    return replace(result, cluster_by_result_id=dict(result.cluster_by_result_id))


def _foldseek_input_fingerprint(
    results: list[ResultRecord],
    *,
    target_id: str,
    foldseek_binary: str,
    min_tm_score: float,
    only_result_ids: set[str] | None,
    structure_scope: str,
    binder_chain_id: str,
    alignment_type: int | None,
    pool_scope: str = "legacy",
    threads: int = 1,
) -> str:
    inputs: list[dict[str, Any]] = []
    for r in results:
        if r.target_id != target_id:
            continue
        if only_result_ids is not None and r.result_id not in only_result_ids:
            continue
        # Use the same eligibility predicate as clustering so a cache hit represents the
        # same input set.
        path = _scored_pdb_path(r)
        if path is None:
            continue
        inputs.append({
            "result_id": r.result_id,
            "archive_id": (r.bins or {}).get("archive_id"),
            "evaluation_profile": (r.bins or {}).get("scoring_protocol_sha256"),
            "artifact": _file_fingerprint(path),
            "binder_chain_id": _record_binder_chain(r, binder_chain_id),
        })
    payload = {
        "kind": "foldseek",
        "pool_scope": pool_scope,
        "target_id": target_id,
        "binary": _binary_fingerprint(foldseek_binary),
        "min_tm_score": min_tm_score,
        "only_result_ids": sorted(only_result_ids) if only_result_ids is not None else None,
        "structure_scope": structure_scope,
        "binder_chain_id": binder_chain_id,
        "alignment_type": alignment_type,
        "min_seq_id": 0.0,
        "cov_mode": 0,
        "inputs": inputs,
    }
    if threads != 1:  # a one-thread call keeps the existing key
        payload["threads"] = threads
    return _digest(payload)


def cluster_archive_pdbs_cached(
    results: list[ResultRecord],
    *,
    target_id: str,
    foldseek_binary: str = "foldseek",
    min_tm_score: float = 0.60,  # T-REX live objective; report 0.5/0.6/0.8 as a sweep.
    timeout_seconds: int = 600,
    only_result_ids: set[str] | None = None,
    structure_scope: str = "binder_chain",
    binder_chain_id: str = "B",
    alignment_type: int | None = 1,
    pool_scope: str = "legacy",
    threads: int = 1,
) -> ClusteringResult:
    """Run Foldseek with exact-input memoization.

    A cache hit is allowed only when the whole effective clustering input is
    unchanged. Failed/no-binary outcomes are intentionally not cached, so a
    transient environment problem can recover on the next tick.
    """

    key = _foldseek_input_fingerprint(
        results,
        target_id=target_id,
        foldseek_binary=foldseek_binary,
        min_tm_score=min_tm_score,
        only_result_ids=only_result_ids,
        structure_scope=structure_scope,
        binder_chain_id=binder_chain_id,
        alignment_type=alignment_type,
        pool_scope=pool_scope,
        threads=threads,
    )
    check_planning_work()
    cached = _FOLDSEEK_CACHE.get(key)
    if cached is not None:
        _FOLDSEEK_CACHE.move_to_end(key)
        _remember_live(pool_scope, cached)
        return _copy_foldseek_result(cached)
    reused = _live_reuse(pool_scope)
    if reused is not None:
        return reused

    result = cluster_archive_pdbs(
        results,
        target_id=target_id,
        foldseek_binary=foldseek_binary,
        min_tm_score=min_tm_score,
        timeout_seconds=timeout_seconds,
        only_result_ids=only_result_ids,
        structure_scope=structure_scope,
        binder_chain_id=binder_chain_id,
        alignment_type=alignment_type,
        **({"threads": threads} if threads != 1 else {}),
    )
    check_planning_work()
    result = replace(result, provenance={**result.provenance, "pool_scope": pool_scope, "input_fingerprint": key})
    if result.status in _CACHEABLE_STATUSES:
        _remember(_FOLDSEEK_CACHE, key, _copy_foldseek_result(result))
    _remember_live(pool_scope, result)
    return result


def cluster_structures_cached(
    structures: dict[str, tuple[Path, str]],
    *,
    target_id: str,
    pool_scope: str,
    foldseek_binary: str = "foldseek",
    min_tm_score: float = 0.60,
    timeout_seconds: int = 600,
    alignment_type: int | None = 1,
    metadata: dict[str, dict] | None = None,
    threads: int = 1,
) -> ClusteringResult:
    """Exact-input memoization for explicit structure pools (e.g. structural roots).

    The fingerprint kind and pool_scope are separate from archive clustering, so a
    root pool can never reuse a strict/near-miss/all-scored result.
    ``threads`` (structural-root pool, ``structural_roots.root_foldseek_threads``)
    is part of the key and passed on only when it is not 1, so a one-thread call keeps
    the default call and key.
    """
    if not pool_scope or pool_scope == "legacy":
        raise ValueError("Explicit structure pools need a named pool_scope")
    payload = {
        "kind": "foldseek_structure_files",
        "pool_scope": pool_scope,
        "target_id": target_id,
        "binary": _binary_fingerprint(foldseek_binary),
        "min_tm_score": min_tm_score,
        "alignment_type": alignment_type,
        "min_seq_id": 0.0,
        "cov_mode": 0,
        "inputs": [
            {"result_id": rid, "artifact": _file_fingerprint(Path(path)), "binder_chain_id": chain,
             "metadata": (metadata or {}).get(rid, {})}
            for rid, (path, chain) in sorted(structures.items())
        ],
    }
    if threads != 1:
        payload["threads"] = threads
    key = _digest(payload)
    check_planning_work()
    cached = _FOLDSEEK_CACHE.get(key)
    if cached is not None:
        _FOLDSEEK_CACHE.move_to_end(key)
        _remember_live(pool_scope, cached)
        return _copy_foldseek_result(cached)
    reused = _live_reuse(pool_scope)
    if reused is not None:
        return reused
    result = cluster_structure_files(
        structures, target_id=target_id, foldseek_binary=foldseek_binary,
        min_tm_score=min_tm_score, timeout_seconds=timeout_seconds,
        alignment_type=alignment_type, metadata=metadata, **({"threads": threads} if threads != 1 else {}))
    check_planning_work()
    result = replace(result, provenance={**result.provenance, "pool_scope": pool_scope, "input_fingerprint": key})
    if result.status in _CACHEABLE_STATUSES:
        _remember(_FOLDSEEK_CACHE, key, _copy_foldseek_result(result))
    _remember_live(pool_scope, result)
    return result


def _sequence_input_fingerprint(
    results: list[ResultRecord],
    *,
    target_id: str,
    mmseqs_binary: str,
    min_seq_id: float,
    coverage: float,
    only_result_ids: set[str] | None,
    binder_chain_id: str,
) -> str:
    inputs: list[dict[str, Any]] = []
    for r in results:
        if r.target_id != target_id:
            continue
        if only_result_ids is not None and r.result_id not in only_result_ids:
            continue
        if r.exit_status != "ok":
            continue
        seq, source = _cached_sequence_for_result(r, binder_chain_id)
        if not seq:
            continue
        inputs.append({
            "result_id": r.result_id,
            "source": source,
            "binder_chain_id": _record_binder_chain(r, binder_chain_id),
            "length": len(seq),
            "sequence_sha256": hashlib.sha256(seq.encode("utf-8")).hexdigest(),
        })
    payload = {
        "kind": "mmseqs",
        "target_id": target_id,
        "binary": _binary_fingerprint(mmseqs_binary),
        "min_seq_id": min_seq_id,
        "coverage": coverage,
        "only_result_ids": sorted(only_result_ids) if only_result_ids is not None else None,
        "binder_chain_id": binder_chain_id,
        "inputs": sorted(inputs, key=lambda x: x["result_id"]),
    }
    return _digest(payload)


def cluster_archive_sequences_cached(
    results: list[ResultRecord],
    *,
    target_id: str,
    mmseqs_binary: str = "mmseqs",
    min_seq_id: float = 0.90,
    coverage: float = 0.80,
    timeout_seconds: int = 600,
    only_result_ids: set[str] | None = None,
    binder_chain_id: str = "B",
) -> SequenceClusteringResult:
    key = _sequence_input_fingerprint(
        results,
        target_id=target_id,
        mmseqs_binary=mmseqs_binary,
        min_seq_id=min_seq_id,
        coverage=coverage,
        only_result_ids=only_result_ids,
        binder_chain_id=binder_chain_id,
    )
    cached = _MMSEQS_CACHE.get(key)
    if cached is not None:
        _MMSEQS_CACHE.move_to_end(key)
        return _copy_sequence_result(cached)

    result = cluster_archive_sequences(
        results,
        target_id=target_id,
        mmseqs_binary=mmseqs_binary,
        min_seq_id=min_seq_id,
        coverage=coverage,
        timeout_seconds=timeout_seconds,
        only_result_ids=only_result_ids,
        binder_chain_id=binder_chain_id,
    )
    if result.status in _CACHEABLE_STATUSES:
        _remember(_MMSEQS_CACHE, key, _copy_sequence_result(result))
    return result


def clear_clustering_caches() -> None:
    """Testing hook."""

    _LAST_LIVE.clear()
    _LIVE_STATE.clear()
    _LIVE_GATE.update(key=None, tick=None, reuse=False)
    _FOLDSEEK_CACHE.clear()
    _MMSEQS_CACHE.clear()
    _SEQ_EXTRACT_CACHE.clear()

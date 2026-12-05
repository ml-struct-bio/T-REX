"""Structural-root diversity over frozen original-parent design backbones.

The root pool is the binder-only design backbone of every de novo
generator final (an original parent). Redesigns and canonical L observations
inherit their origin parent's root through recorded lineage; a descendant's own
evaluated structure never redefines its root. Clustering is Foldseek at the
structural-diversity profile's root TM (``tm_score_0_6``: 0.6, or the run's configured SU TM;
``trex.diversity_profile.thresholds``) with
the frozen command/options, sorted input order and a cache namespace separate
from the strict, recent, near-miss and all-scored pools. This is not SU credit.

Unknown lineage, an unresolved binder chain, an unextractable structure or a
failed/absent Foldseek pass yields ``None``: an unknown root is never counted as
an independent root.
"""
from __future__ import annotations

import hashlib
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from .identity import RecordRef, digest
from .execution.deadline import check_planning_work
from .schemas import ResultRecord, to_jsonable

from .diversity_profile import PROFILE_THRESHOLDS, TM06_ONLY, thresholds

#: The default (target-frame) root profile and its values; other single-threshold profiles use
#: :func:`pool_scope` / :func:`tm_threshold`.
PROFILE = TM06_ONLY
POOL_SCOPE = f"{TM06_ONLY}:structural_root"
TM_THRESHOLD = PROFILE_THRESHOLDS[TM06_ONLY]["structural_root"]


def pool_scope(profile: str = PROFILE) -> str:
    return f"{profile}:structural_root"


def tm_threshold(profile: str = PROFILE) -> float:
    """The structural-root Foldseek TM of a single-threshold profile (the run's configured SU TM when set)."""
    if profile not in PROFILE_THRESHOLDS:
        raise ValueError("Unknown structural root clustering profile")
    return thresholds(profile)["structural_root"]


def configured_profile() -> str:
    """The live run's single-threshold profile (``tm_score_0_6`` when none is configured)."""
    from .diversity_profile import active_profile
    profile = active_profile()
    return profile if profile in PROFILE_THRESHOLDS else PROFILE
ALIGNMENT_TYPE = 1
RECEIPT_SCHEMA = "trex.structural-root-clusters.v1"


def default_generator_families() -> frozenset[str]:
    """Registry families that generate de novo designs (no parent structure)."""
    from .capability_registry import default_registry
    registry = default_registry()
    return frozenset(name for name, cap in registry.capabilities.items()
                     if cap.role == "generator" and not cap.requires_parent_pdb)


def as_record_ref(result_ref: Any) -> RecordRef | None:
    """The one call contract of root lookups: a RecordRef or its dict form.

    The dict form is ``RecordRef.to_dict()`` (archive_id, kind, local_id,
    row_sha256; extra presentation keys are ignored). Anything else, or a
    malformed ref, is None (unknown root), never an exception.
    """
    if isinstance(result_ref, RecordRef):
        return result_ref
    if isinstance(result_ref, Mapping):
        try:
            return RecordRef(**{k: result_ref[k] for k in ("archive_id", "kind", "local_id", "row_sha256")})
        except (KeyError, TypeError, ValueError):
            return None
    return None


@dataclass(frozen=True)
class RootClusterMap:
    """Origin-root and root-cluster lookup (the profile's root TM) for one archive namespace.

    Lookups take a RecordRef or its dict form (:func:`as_record_ref`); the
    namespace and exact row hash must match. A bare local-ID string is accepted
    only by an un-namespaced in-memory pool (``archive_id=None``).
    """

    archive_id: str | None
    origin_by_result: dict[str, str | None]
    cluster_by_root: dict[str, str]
    row_sha256: dict[str, str]
    receipt: dict = field(default_factory=dict)

    def _local_id(self, result_ref: Any) -> str | None:
        if isinstance(result_ref, str):
            # A bare ID cannot prove its namespace or row revision.
            return result_ref if self.archive_id is None else None
        ref = as_record_ref(result_ref)
        if ref is None:
            return None
        if ref.kind != "result" or (self.archive_id is not None and ref.archive_id != self.archive_id):
            return None  # Foreign namespaces are never joined by local ID.
        if self.row_sha256.get(ref.local_id) != ref.row_sha256:
            return None  # A stale or changed row cannot inherit a root.
        return ref.local_id

    def origin_of(self, result_ref: Any) -> str | None:
        """The original-parent (de novo final) result ID, or None when unknown."""
        local = self._local_id(result_ref)
        return self.origin_by_result.get(local) if local is not None else None

    def cluster_of(self, result_ref: Any) -> str | None:
        """Namespaced root cluster, or None (unknown; never an independent root)."""
        origin = self.origin_of(result_ref)
        return self.cluster_by_root.get(origin) if origin is not None else None


def _records(archive) -> list[ResultRecord]:
    records = archive.iter_records(ResultRecord) if hasattr(archive, "iter_records") else archive
    out = []
    for record in records:
        check_planning_work()
        out.append(record)
    return out


def _design_path(record: ResultRecord) -> Path | None:
    artifacts = record.artifacts or {}
    for key in ("pdb_path", "cif_path"):
        value = artifacts.get(key)
        if value and Path(value).is_file():
            return Path(value)
    return None


def _binder_chain(record: ResultRecord, path: Path, *, target_pdb, target_chains, binder_chain_id) -> str:
    """Verified binder chain of the design; empty means unresolved (excluded)."""
    from .foldseek_clusterer import _record_binder_chain
    from .output_identity import MAP_KEY, STATUS_KEY, resolve_output_chains
    if (record.bins or {}).get(STATUS_KEY) == "unresolved":
        return ""
    if MAP_KEY in (record.artifacts or {}):
        return _record_binder_chain(record, "")
    if target_pdb is not None and target_chains:
        try:
            return resolve_output_chains(path, Path(target_pdb), tuple(target_chains))["binder_chain"]
        except (OSError, ValueError, TypeError, KeyError):
            return ""
    chain = _record_binder_chain(record, binder_chain_id)
    return "" if chain in set(target_chains or ()) else chain


def ledger_binder_chains(ledger_state: Mapping | None, archive_id: str | None = None) -> dict[str, dict]:
    """Binder chains verified at tranche admission, keyed by native final result ID.

    Each ledger final row froze its design (``frozen_input.file_sha256``) and
    resolved its chain map against the frozen target structure. Conflicting or
    incomplete entries are dropped (unresolved), never guessed.
    """
    out: dict[str, dict] = {}
    conflicts: set[str] = set()
    for batch in ((ledger_state or {}).get("batches") or {}).values():
        for row in batch.get("final_rows") or []:
            ref = as_record_ref(row.get("source_ref"))
            frozen = row.get("frozen_input") or {}
            chain = (frozen.get("chain_map") or {}).get("binder_chain")
            sha = frozen.get("file_sha256")
            if (ref is None or ref.kind != "result" or not isinstance(chain, str) or not chain
                    or not isinstance(sha, str) or (archive_id is not None and ref.archive_id != archive_id)):
                continue
            entry = {"file_sha256": sha, "binder_chain": chain,
                     "target_chains": list((frozen.get("chain_map") or {}).get("target_chains") or [])}
            if ref.local_id in out and out[ref.local_id] != entry:
                conflicts.add(ref.local_id)
            out.setdefault(ref.local_id, entry)
    for local_id in conflicts:
        out.pop(local_id, None)
    return out


def _bytes_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verified_chain(entry: Mapping, path: Path, target_chains: tuple[str, ...]) -> str:
    """Ledger-verified chain only for the exact same design bytes; otherwise unresolved.

    The hash is memoized by exact file identity (``trex.file_memo``): an unchanged design file
    is not re-read each decision; a new or changed file is hashed again."""
    from .file_memo import sha256 as identity_sha256
    if identity_sha256(path, _bytes_sha256) != entry.get("file_sha256"):
        return ""
    chain = entry.get("binder_chain") or ""
    return "" if chain in set(target_chains) else chain


def root_clusters(
    archive,
    *,
    profile: str = PROFILE,
    target_id: str | None = None,
    archive_id: str | None = None,
    target_pdb: str | Path | None = None,
    target_chains: Iterable[str] = (),
    binder_chain_id: str = "B",
    generator_families: Iterable[str] | None = None,
    foldseek_binary: str = "foldseek",
    timeout_seconds: int = 600,
    verified_binder_chains: Mapping[str, Mapping] | None = None,
    foldseek_threads: int = 1,
) -> RootClusterMap:
    """Cluster frozen original-parent design backbones and propagate roots by lineage.

    ``verified_binder_chains`` (from :func:`ledger_binder_chains`) supplies the
    binder chain resolved at tranche admission, used only when the design file
    still has the admitted bytes.
    """
    threshold = tm_threshold(profile)
    scope = pool_scope(profile)
    from .clustering_cache import cluster_structures_cached
    from .foldseek_clusterer import easy_cluster_options
    families = frozenset(generator_families) if generator_families is not None else default_generator_families()
    target_chains = tuple(target_chains or ())
    if binder_chain_id in target_chains:
        raise ValueError("Fallback binder chain cannot be a target chain")
    records = []
    for record in _records(archive):
        if target_id is not None and record.target_id != target_id:
            continue
        origin = (record.bins or {}).get("archive_id")
        if archive_id is not None and origin is not None and origin != archive_id:
            continue  # Foreign rows require an explicit registered import.
        records.append(record)
    by_id: dict[str, ResultRecord] = {}
    for record in records:
        if record.result_id in by_id:
            raise ValueError("Duplicate local result ID in root view; namespace before joining")
        by_id[record.result_id] = record

    def parents(record):
        return sorted({p for p in record.parent_ids or [] if p in by_id and p != record.result_id})

    def is_root(record):
        bins = record.bins or {}
        return (record.method_family in families and record.exit_status == "ok"
                and not bins.get("accounting_only")
                and not parents(record))

    roots = {rid for rid, record in by_id.items() if is_root(record)}
    origin_by_result: dict[str, str | None] = {}
    unknown_reasons: dict[str, int] = {}

    def resolve(rid):
        path, seen = [], set()
        current, origin = rid, None
        while True:
            if current in origin_by_result:
                origin = origin_by_result[current]
                break
            if current in seen:
                unknown_reasons["lineage_cycle"] = unknown_reasons.get("lineage_cycle", 0) + 1
                break
            seen.add(current)
            path.append(current)
            if current in roots:
                origin = current
                break
            upstream = parents(by_id[current])
            if len(upstream) != 1:
                key = "no_recorded_parent" if not upstream else "ambiguous_parents"
                unknown_reasons[key] = unknown_reasons.get(key, 0) + 1
                break
            current = upstream[0]
        for item in path:
            origin_by_result[item] = origin
        return origin

    for rid in sorted(by_id):
        check_planning_work()
        resolve(rid)

    structures, manifest, unresolved = {}, {}, []
    verified = dict(verified_binder_chains or {})
    for rid in sorted(roots):
        check_planning_work()
        record = by_id[rid]
        path = _design_path(record)
        source = "ledger_verified_chain_map" if rid in verified else "resolved"
        if path is None or path.suffix.lower() != ".pdb":
            chain = ""
        elif rid in verified:
            chain = _verified_chain(verified[rid], path, target_chains)
        else:
            chain = _binder_chain(record, path, target_pdb=target_pdb, target_chains=target_chains,
                                  binder_chain_id=binder_chain_id)
        if not chain:
            unresolved.append(rid)
            continue
        structures[rid] = (path, chain)
        manifest[rid] = {"family": record.method_family, "binder_chain": chain, "structure_path": str(path),
                         "binder_chain_source": source}
    clustering = cluster_structures_cached(
        structures, target_id=target_id or "", pool_scope=scope, foldseek_binary=foldseek_binary,
        min_tm_score=threshold, timeout_seconds=timeout_seconds, alignment_type=ALIGNMENT_TYPE,
        metadata={rid: {"family": manifest[rid]["family"]} for rid in structures}, threads=foldseek_threads)
    for rid, value in (clustering.provenance.get("inputs") or {}).items():
        if rid in manifest:
            manifest[rid]["structure_sha256"] = value.get("structure_sha256")
    cluster_by_root = ({rid: f"{scope}/{cid}" for rid, cid in clustering.cluster_by_result_id.items()
                        if rid in structures} if clustering.status == "ok" else {})
    options = easy_cluster_options(threshold, ALIGNMENT_TYPE, foldseek_threads)
    known = [rid for rid, origin in origin_by_result.items() if origin in cluster_by_root]
    receipt = {
        "schema": RECEIPT_SCHEMA, "profile": profile, "pool_scope": scope,
        "tm_threshold": threshold, "archive_id": archive_id, "target_id": target_id,
        "status": clustering.status,
        "pool": "binder-only design backbones of de novo generator finals (original parents)",
        "generator_families": sorted(families),
        "lineage_rule": "descendant -> unique recorded parent result, repeated until a de novo root",
        "unknown_root_policy": "None; never counted as an independent root",
        "pool_manifest": manifest, "pool_manifest_sha256": digest(manifest),
        "foldseek": {key: clustering.provenance.get(key) for key in (
            "binary", "binary_sha256", "command", "input_order", "input_fingerprint", "threshold", "alignment_type")}
            | {"options": options, "options_sha256": digest({"subcommand": "easy-cluster", "options": options,
                                                              "structure_scope": "binder_chain"}),
               "n_structures": clustering.n_structures, "n_clusters": clustering.n_clusters,
               "n_scope_fallback": clustering.n_scope_fallback, "stderr_tail": clustering.stderr_tail[-200:]},
        "coverage": {"records": len(by_id), "root_designs": len(roots),
                     "root_designs_clustered": len(cluster_by_root),
                     "root_designs_unresolved_structure_binder_or_format": len(unresolved),
                     "records_with_known_origin": sum(o is not None for o in origin_by_result.values()),
                     "records_with_known_root_cluster": len(known),
                     "unknown_origin_reasons": dict(sorted(unknown_reasons.items())),
                     "distinct_root_clusters": len(set(cluster_by_root.values()))},
    }
    receipt["receipt_sha256"] = digest(receipt)
    check_planning_work()
    return RootClusterMap(archive_id=archive_id, origin_by_result=origin_by_result,
                          cluster_by_root=cluster_by_root,
                          row_sha256={rid: digest(to_jsonable(record)) for rid, record in by_id.items()},
                          receipt=receipt)


def campaign_root_clusters(
    archive,
    *,
    archive_id: str,
    target_id: str,
    target_chains: Iterable[str],
    target_pdb: str | Path | None = None,
    ledger_state: Mapping | None = None,
    foldseek_binary: str = "foldseek",
    generator_families: Iterable[str] | None = None,
    profile: str = PROFILE,
    foldseek_threads: int = 1,
) -> RootClusterMap:
    """The single entry for one campaign archive (controller snapshot and export).

    Namespaced by ``archive_id`` and ``target_id``. Binder chains come from a
    recorded output map, the tranche ledger's verified admission map, or the
    frozen target structure. Without the target structure no chain letter is
    guessed (an unresolved root is unknown, never independent).
    """
    chains = tuple(target_chains)
    fallback = next((c for c in "B" + string.ascii_uppercase if c not in chains), "") if target_pdb else ""
    verified = ledger_binder_chains(ledger_state, archive_id) if ledger_state is not None else None
    return root_clusters(archive, profile=profile, target_id=target_id, archive_id=archive_id,
                         target_pdb=target_pdb, target_chains=chains, binder_chain_id=fallback,
                         generator_families=generator_families, foldseek_binary=foldseek_binary,
                         verified_binder_chains=verified, foldseek_threads=foldseek_threads)


def configured_foldseek_binary(adapter=None) -> str:
    """The Foldseek the live controller uses for tick SU.

    An explicit adapter setting, else ``TREX_FOLDSEEK_BIN`` (the installation/runtime
    profile value, resolved as ``RuntimePaths.foldseek_command``), else ``foldseek`` on PATH.
    """
    import os
    explicit = getattr(adapter, "foldseek_binary", None) if adapter is not None else None
    if isinstance(explicit, (str, Path)) and str(explicit).strip():
        return str(explicit)
    configured = os.environ.get("TREX_FOLDSEEK_BIN", "").strip()
    if configured:
        path = Path(configured).expanduser()
        return str(path if path.is_absolute() else Path(os.path.abspath(path)))
    return "foldseek"


ROOT_FOLDSEEK_THREADS = 8


def root_foldseek_threads() -> int:
    """Foldseek threads for the live controller's structural-root pool: 8, or half the CPUs.

    The root pool is re-clustered whenever a decision sees a new root set (455 s of a 603 s
    decision at 12 h scale on one thread). 1 and 8 threads gave identical clusters on a
    4,496-root pool (429.6 s -> 84.6 s).
    The thread count is recorded in the root receipt's Foldseek options and command. The
    per-tick evidence pools, clustered at the same time, use the same cap
    (foldseek_clusterer.live_pool_foldseek_threads), so together they do not exceed the CPUs;
    export keeps one thread."""
    import os
    return max(1, min(ROOT_FOLDSEEK_THREADS, len(os.sched_getaffinity(0)) // 2))


def adapter_root_clusters(adapter, *, ledger_state: Mapping | None = None) -> RootClusterMap:
    """Root map of a live tranche controller (the export's call, plus the root Foldseek thread count)."""
    state = ledger_state if ledger_state is not None else adapter.ledger.read()
    return campaign_root_clusters(adapter.archive, archive_id=adapter.origin, target_id=adapter.target.target_id,
                                  target_chains=adapter.target.chain_ids,
                                  target_pdb=getattr(adapter, "target_pdb", None), ledger_state=state,
                                  foldseek_binary=configured_foldseek_binary(adapter),
                                  profile=configured_profile(), foldseek_threads=root_foldseek_threads())


__all__ = ["PROFILE", "POOL_SCOPE", "TM_THRESHOLD", "RootClusterMap", "adapter_root_clusters", "as_record_ref",
           "campaign_root_clusters", "configured_foldseek_binary", "configured_profile",
           "root_foldseek_threads", "ledger_binder_chains",
           "pool_scope", "root_clusters", "tm_threshold"]

"""Foldseek clustering of archived binder structures.

Run strict-success clustering separately for SU counts and scored-structure clustering
for duplication evidence. Missing binaries or untrusted binder identities produce no
fallback SU credit. Cluster mappings update the in-memory evidence view; archived
records remain unchanged.
"""

from __future__ import annotations
from .output_identity import structure_file

import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from .af2_chain_identity import resolve_prediction_chains, validate_prediction_chains
from .schemas import ResultRecord
from .execution.deadline import PlanningDeadlineReached, check_planning_work, planning_work_seconds
from .output_identity import MAP_KEY, STATUS_KEY, validate_output_chains


def _binary_sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            check_planning_work()
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ClusteringResult:
    """Outcome of a Foldseek clustering call."""

    cluster_by_result_id: dict[str, str]
    n_structures: int
    n_clusters: int
    status: str  # "ok" | "no_binary" | "no_structures" | "failed" | "no_clusters"
    stderr_tail: str = ""
    structure_scope: str = "full_complex"
    n_scope_fallback: int = 0
    provenance: dict = field(default_factory=dict)


def _link_or_copy(src: Path, dest: Path) -> None:
    try:
        os.symlink(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def _pdb_chain_ids(path: Path) -> set[str]:
    chains: set[str] = set()
    try:
        for line in path.read_text(errors="replace").splitlines():
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("ATOM  ", "HETATM")) and len(line) > 21:
                ch = line[21].strip()
                if ch:
                    chains.add(ch)
    except OSError:
        return set()
    return chains


def _record_binder_chain(r: ResultRecord, default: str = "B") -> str:
    """Return the artifact's binder chain, or empty for unresolved AF2 identity.

    AF2 can rename input chains. For records without a stored output chain map, recover
    output identity from the adjacent AF2 report and structures without rewriting the archive.
    Empty means exclude; it must never trigger a guessed-chain fallback.
    Other backends retain their explicit per-record multichain metadata.
    """
    art = getattr(r, "artifacts", None) or {}
    bins = getattr(r, "bins", None) or {}
    if bins.get(STATUS_KEY) == "unresolved":
        return ""
    if MAP_KEY in art:
        try:
            mapping = validate_output_chains(json.loads(art[MAP_KEY]), Path(art["pdb_path"]))
            return mapping["binder_chain"]
        except (OSError, ValueError, TypeError, KeyError):
            return ""
    is_af2 = (
        "af2_strict_basis" in bins or "af2_chain_identity" in bins
        or "af2_prediction_chains" in art or "af2_report_path" in art
        or Path(art.get("pdb_path", "")).name == "af2_refilter_prediction.pdb"
    )
    if is_af2:
        path = _pdb_for_result(r)
        if path is None:
            return ""
        try:
            if art.get("af2_prediction_chains"):
                mapping = validate_prediction_chains(
                    json.loads(art["af2_prediction_chains"]), path,
                )
            else:
                report_path = Path(art.get("af2_report_path") or path.with_name("af2_refilter_result.json"))
                if not report_path.is_file():
                    report_path = path.with_name("af2_refilter_result.json")
                report = json.loads(report_path.read_text())
                if not isinstance(report, dict):
                    return ""
                mapping = resolve_prediction_chains(report, path, report_dir=report_path.parent)
            return mapping["binder_chain"]
        except (OSError, ValueError, TypeError):
            return ""
    for key in ("binder_chain", "binder_chain_id"):
        value = str(bins.get(key, "") or "").strip()
        if value:
            return value.split(",")[0].strip() or default
    # Complexa can relabel its input target. Missing output metadata cannot
    # be recovered from a campaign-level chain label. Archive-aware callers
    # prepare verified output maps before reaching this helper.
    if r.method_family.startswith("complexa"):
        return ""
    return default


def _write_chain_only_pdb(
    src: Path,
    dest: Path,
    *,
    preferred_chain: str = "B",
) -> tuple[bool, str | None]:
    """Write a single-chain PDB for Foldseek clustering.

    T-REX evaluates binder diversity, not target diversity. Multi-chain complex PDBs
    all contain the same target chain, and Foldseek emits per-chain entries; if
    the shared target chain is allowed into clustering, the result_id-level map can
    be contaminated by target-chain clusters. Prefer the controller-recorded binder chain, with B retained only as the single-chain target convention.
    """
    if not preferred_chain or src.suffix.lower() != ".pdb":
        return False, None
    chains = _pdb_chain_ids(src)
    if not chains:
        return False, None
    if preferred_chain in chains:
        chain = preferred_chain
    else:
        return False, None

    wrote_atom = False
    out_lines: list[str] = []
    try:
        for line in src.read_text(errors="replace").splitlines():
            # Identity verification reads the first model only. Later models
            # can use the same labels for different chains.
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("ATOM  ", "HETATM")):
                if len(line) > 21 and line[21].strip() == chain:
                    out_lines.append(line)
                    wrote_atom = True
            elif line.startswith("TER"):
                if wrote_atom:
                    out_lines.append(line)
                    wrote_atom = False
        if not out_lines:
            return False, None
        dest.write_text("\n".join(out_lines) + "\nEND\n")
        return True, chain
    except OSError:
        return False, None


# Chain-only binder structures, kept for the controller process by design content:
# an unchanged design is not copied, re-hashed or re-extracted on every clustering
# pass. A design's bytes are read once, hashed, and its chain-only PDB is written from
# those same bytes, so the receipt hash and the clustered content always match.
import threading as _threading

_CHAIN_STORE_LOCK = _threading.Lock()
_CHAIN_STORE: dict[tuple[str, str], Path | None] = {}
_CHAIN_STORE_DIR: list[Path] = []


def _chain_store_dir() -> Path:
    with _CHAIN_STORE_LOCK:
        if not _CHAIN_STORE_DIR:
            import atexit
            directory = Path(tempfile.mkdtemp(prefix="trex_chain_store_"))
            atexit.register(shutil.rmtree, directory, True)
            _CHAIN_STORE_DIR.append(directory)
        return _CHAIN_STORE_DIR[0]


def clear_chain_store() -> None:
    """Testing hook: forget stored chain-only structures (files are removed at exit)."""
    with _CHAIN_STORE_LOCK:
        _CHAIN_STORE.clear()


def _file_bytes_sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _stored_binder_structure(path: Path, chain: str) -> tuple[str, Path | None]:
    """``(sha256 of the design bytes, chain-only PDB or None)`` for one clustering input.

    ``None`` means the binder chain cannot be extracted (counted as a scope fallback). The
    digest is memoized by exact file identity (``trex.file_memo``); a changed file is read
    and hashed again."""
    import hashlib
    from .file_memo import sha256 as identity_sha256
    path = Path(path)
    if not chain or path.suffix.lower() != ".pdb":
        return identity_sha256(path, _file_bytes_sha256), None
    known = identity_sha256(path, _file_bytes_sha256)
    with _CHAIN_STORE_LOCK:
        hit = _CHAIN_STORE.get((known, chain), False)
    if hit is None or (hit is not False and hit.exists()):
        return known, hit
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    directory = _chain_store_dir()
    safe_chain = "".join(c if c.isalnum() else "_" for c in chain)
    source = Path(tempfile.mkstemp(dir=directory, suffix=".pdb")[1])
    try:
        source.write_bytes(data)
        partial = Path(tempfile.mkstemp(dir=directory, suffix=".pdb")[1])
        ok, _ = _write_chain_only_pdb(source, partial, preferred_chain=chain)
        value = None
        if ok:
            value = directory / f"{actual}_{safe_chain}.pdb"
            os.replace(partial, value)
        else:
            partial.unlink(missing_ok=True)
    finally:
        source.unlink(missing_ok=True)
    with _CHAIN_STORE_LOCK:
        _CHAIN_STORE[(actual, chain)] = value
    return actual, value


def _pdb_for_result(r: ResultRecord) -> Path | None:
    """Use the explicitly recorded structure for this result."""
    path = structure_file(r.artifacts or {})
    if path is not None and path.suffix.lower() in {".pdb", ".cif", ".mmcif"}:
        return path
    return None


def _resolve_stem(stem: str, name_to_result_id: dict[str, str]) -> str | None:
    """Map a Foldseek output stem to a known input result ID.

    Foldseek can append chain or model suffixes, such as ``_A`` or
    ``_MODEL_3_A``. Prefer an exact input-stem match, then remove trailing
    underscore-delimited segments until a known stem is found. Return None
    when no input matches; an unknown stem cannot receive cluster credit.
    """
    if stem in name_to_result_id:
        return name_to_result_id[stem]
    base = stem
    while "_" in base:
        base = base.rpartition("_")[0]
        rid = name_to_result_id.get(base)
        if rid is not None:
            return rid
    return None


def _parse_cluster_tsv(
    tmp: Path,
    name_to_result_id: dict[str, str],
) -> dict[str, str]:
    """Parse foldseek easy-cluster's `*_cluster.tsv` output.

    Foldseek emits a `<prefix>_cluster.tsv` with two tab-separated columns:
    `<representative_member_stem>\\t<member_stem>`. Cluster_id is anchored
    to the representative's result_id so the same cluster gets the same
    label across multiple runs as long as the representative survives.
    """
    cluster_files = sorted(tmp.glob("**/*cluster*.tsv"))
    if not cluster_files:
        return {}
    out: dict[str, str] = {}
    for path in cluster_files:
        for line in path.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            rep_stem, member_stem = parts[0], parts[1]
            rep_rid = _resolve_stem(rep_stem, name_to_result_id)
            member_rid = _resolve_stem(member_stem, name_to_result_id)
            if member_rid is None:
                continue
            cluster_id = f"foldseek:{rep_rid or rep_stem}"
            out[member_rid] = cluster_id
    return out


def _scored_pdb_path(r: ResultRecord) -> Path | None:
    """Return the artifact for a successful record with at least one qualification
    measurement.

    This predicate is shared by clustering, cache fingerprints, and scored-window
    selection. Unscored intermediates are excluded.
    """
    if r.exit_status != "ok":
        return None
    m = r.metrics or {}
    if not any(k in m for k in ("pLDDT", "iPAE", "binder_scRMSD")):
        return None
    return _pdb_for_result(r)


#: Foldseek threads of the live controller's clustering pools (capped by half the available CPUs).
LIVE_POOL_FOLDSEEK_THREADS = 8


def live_pool_foldseek_threads() -> int:
    """Foldseek threads for the live controller's evidence pools: 8, or half the CPUs.

    On recorded per-tick evidence pools (all scored, canonical strict, near miss), 1, 4, 8
    and 16 threads gave identical partitions; three pools of 608/728/140 structures took
    119.5 s on one thread, 25.2 s on eight and 24.5 s on sixteen.
    The structural-root clustering runs at the same time (structural_roots.root_foldseek_threads),
    so each takes at most half the CPUs: on 16 CPUs both at 16 threads took about 144 s,
    both at 8 threads about 27 s, with identical clusters.
    The campaign's final SU readout re-clusters offline with its own settings."""
    import os
    return max(1, min(LIVE_POOL_FOLDSEEK_THREADS, len(os.sched_getaffinity(0)) // 2))


def easy_cluster_options(min_tm_score: float, alignment_type: int | None = 1, threads: int = 1) -> list[str]:
    """Frozen easy-cluster options shared by every T-REX clustering pool."""
    # Sorted inputs keep greedy representative selection stable; 1 and 8 threads gave
    # identical clusters on the live pools (see live_pool_foldseek_threads).
    # Avoid --shuffle because it is unavailable in some supported Foldseek builds.
    # The live controller's pools (structural roots and the per-tick evidence pools)
    # use live_pool_foldseek_threads(); export and post-hoc passes keep one thread.
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("Foldseek threads must be a positive integer")
    options = [
        # Cluster binder structures at the caller's TM threshold.
        # The live SU threshold is the run profile's (``tm_score_0_6``: 0.6);
        # diagnostic and post-hoc passes
        # can request different thresholds.
        "--tmscore-threshold",
        str(min_tm_score),
        "--min-seq-id",
        "0.0",
        "--cov-mode",
        "0",
        "--threads",
        str(threads),
    ]
    if alignment_type is not None:
        options.extend(["--alignment-type", str(alignment_type)])
    return options


def cluster_archive_pdbs(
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
    threads: int = 1,
) -> ClusteringResult:
    """Cluster eligible binder structures, optionally restricted to selected result IDs.

    SU counting clusters qualified designs separately: nonqualified structures must not
    merge otherwise distinct qualified clusters. Missing Foldseek returns an empty
    mapping with no_binary status; no per-result SU fallback is allowed.
    """
    structures: dict[str, tuple[Path, str]] = {}
    metadata: dict[str, dict] = {}
    for r in results:
        check_planning_work()
        if r.target_id != target_id:
            continue
        if only_result_ids is not None and r.result_id not in only_result_ids:
            continue
        # scored-with-PDB predicate (shared single source — see _scored_pdb_path)
        path = _scored_pdb_path(r)
        if path is None:
            continue
        # A duplicate local result ID in one clustering view raises (pools are
        # namespaced before joining). Resolve the binder identity separately for each result.
        if r.result_id in structures:
            raise ValueError("Duplicate local result ID in clustering view; namespace before joining")
        structures[r.result_id] = (path, _record_binder_chain(r, binder_chain_id))
        metadata[r.result_id] = {"archive_id": (r.bins or {}).get("archive_id"),
                                 "evaluator_profile": (r.bins or {}).get("scoring_protocol_sha256")}
    return cluster_structure_files(
        structures, target_id=target_id, foldseek_binary=foldseek_binary,
        min_tm_score=min_tm_score, timeout_seconds=timeout_seconds,
        structure_scope=structure_scope, alignment_type=alignment_type, metadata=metadata,
        **({"threads": threads} if threads != 1 else {}))


def cluster_structure_files(structures: dict[str, tuple[Path, str]], **options) -> ClusteringResult:
    """Cluster explicit ``{result_id: (structure_path, binder_chain)}`` inputs.

    Binder-chain pools read each design once per content (``_stored_binder_structure``):
    the receipt hash and the chain-only structure Foldseek clusters come from the same
    bytes. Other scopes copy each input once into a private directory, so the receipt hash
    and the clusters are read from that copy even if the original is rewritten meanwhile.
    """
    check_planning_work()
    if options.get("structure_scope", "binder_chain") == "binder_chain":
        prepared = {}
        for rid, (path, binder_chain) in sorted(structures.items()):
            check_planning_work()
            prepared[rid] = _stored_binder_structure(Path(path), binder_chain)
        return _cluster_pinned_structure_files(structures, prepared=prepared, **options)
    with tempfile.TemporaryDirectory(prefix="trex_foldseek_inputs_") as raw:
        pinned = {}
        for idx, (rid, (path, binder_chain)) in enumerate(sorted(structures.items())):
            check_planning_work()
            copy = Path(raw) / f"r_{idx:05d}{Path(path).suffix.lower() or '.pdb'}"
            shutil.copyfile(path, copy)
            pinned[rid] = (copy, binder_chain)
        return _cluster_pinned_structure_files(pinned, **options)


def _run_foldseek(cmd, timeout_seconds):
    # Readout and offline clustering use the plain subprocess timeout. Only the
    # decision owner can cancel planning; recheck for shortened deadlines too.
    if planning_work_seconds() is None:
        return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout_seconds)
    expires = time.monotonic() + timeout_seconds
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True) as proc:
        try:
            while True:
                remaining = expires - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout_seconds)
                wait = min(.2, remaining, planning_work_seconds())
                try:
                    stdout, stderr = proc.communicate(timeout=wait)
                    check_planning_work()
                    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            # A child may still hold pipes even if the session leader exited.
            # Own and reap the whole Foldseek session before freeing its inputs.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            raise


def _cluster_pinned_structure_files(
    structures: dict[str, tuple[Path, str]],
    *,
    target_id: str,
    foldseek_binary: str = "foldseek",
    min_tm_score: float = 0.60,
    timeout_seconds: int = 600,
    structure_scope: str = "binder_chain",
    alignment_type: int | None = 1,
    metadata: dict[str, dict] | None = None,
    threads: int = 1,
    prepared: dict[str, tuple[str, Path | None]] | None = None,
) -> ClusteringResult:
    """Cluster explicit ``{result_id: (structure_path, binder_chain)}`` inputs.

    Inputs are sorted by result ID; an empty binder chain is excluded (never a
    guessed chain). The receipt records binary, command, options and input hashes.
    ``prepared`` (binder-chain scope): ``{result_id: (design sha256, chain-only PDB or None)}``
    already extracted from the same bytes; it replaces re-reading and re-extracting.
    """
    import hashlib
    metadata = metadata or {}
    receipt = {"schema": "trex.foldseek-receipt.v1", "target_id": target_id,
               "threshold": min_tm_score, "structure_scope": structure_scope,
               "alignment_type": alignment_type, "input_order": [], "inputs": {}, "command": None,
               "options": easy_cluster_options(min_tm_score, alignment_type, threads)}
    def outcome(**values):
        return ClusteringResult(**values, provenance=receipt)
    pdbs: dict[str, Path] = {}
    chain_by_rid: dict[str, str] = {}
    for rid, (path, binder_chain) in structures.items():
        check_planning_work()
        receipt["inputs"][rid] = {
            **{k: metadata.get(rid, {}).get(k) for k in ("archive_id", "evaluator_profile")},
            **{k: v for k, v in metadata.get(rid, {}).items() if k not in {"archive_id", "evaluator_profile"}},
            "structure_sha256": (prepared[rid][0] if prepared is not None
                                 else hashlib.sha256(Path(path).read_bytes()).hexdigest()),
            "binder_chain": binder_chain}
        pdbs[rid] = Path(path)
        chain_by_rid[rid] = binder_chain

    receipt["input_order"] = sorted(pdbs)
    if not pdbs:
        return outcome(
            cluster_by_result_id={},
            n_structures=0,
            n_clusters=0,
            status="no_structures",
            structure_scope=structure_scope,
        )

    binary = shutil.which(foldseek_binary)
    if binary is None:
        return outcome(
            cluster_by_result_id={},
            n_structures=len(pdbs),
            n_clusters=0,
            status="no_binary",
            structure_scope=structure_scope,
        )

    receipt["binary"] = str(Path(binary).resolve())
    try:
        receipt["binary_sha256"] = _binary_sha256(Path(binary))
        with tempfile.TemporaryDirectory(prefix="trex_foldseek_") as raw_tmp:
            tmp = Path(raw_tmp)
            input_dir = tmp / "structures"
            input_dir.mkdir()
            name_to_rid: dict[str, str] = {}
            n_scope_fallback = 0
            for idx, (rid, path) in enumerate(sorted(pdbs.items())):
                check_planning_work()
                stem = f"r_{idx:05d}"  # Distinct result IDs can share a sanitised stem
                if structure_scope == "binder_chain":
                    dest = input_dir / f"{stem}.pdb"
                    if prepared is not None:
                        stored = prepared[rid][1]
                        ok = stored is not None
                        if ok:
                            try:
                                os.link(stored, dest)
                            except OSError:
                                shutil.copyfile(stored, dest)
                    else:
                        ok, _chain = _write_chain_only_pdb(
                            path,
                            dest,
                            preferred_chain=chain_by_rid[rid],
                        )
                    if not ok:
                        # Skip unresolved binder chains. Mixing whole complexes with
                        # binder-only structures would create invalid clusters and
                        # misleading coverage.
                        n_scope_fallback += 1
                        continue
                else:
                    dest = input_dir / f"{stem}{path.suffix.lower() or '.pdb'}"
                    _link_or_copy(path, dest)
                name_to_rid[dest.stem] = rid

            check_planning_work()
            # Validate binder extraction before the singleton shortcut; file
            # existence alone does not establish a clusterable structure.
            if not name_to_rid:
                return outcome(
                    cluster_by_result_id={},
                    n_structures=len(pdbs),
                    n_clusters=0,
                    status="no_structures",
                    structure_scope=structure_scope,
                    n_scope_fallback=n_scope_fallback,
                )
            if len(name_to_rid) == 1:
                rid = next(iter(name_to_rid.values()))
                return outcome(
                    cluster_by_result_id={rid: f"foldseek:{rid}"},
                    n_structures=len(pdbs),
                    n_clusters=1,
                    status="ok",
                    structure_scope=structure_scope,
                    n_scope_fallback=n_scope_fallback,
                )

            out_prefix = tmp / "clusters"
            work_dir = tmp / "work"
            cmd = [
                binary,
                "easy-cluster",
                str(input_dir),
                str(out_prefix),
                str(work_dir),
                *easy_cluster_options(min_tm_score, alignment_type, threads),
            ]
            # The per-call temporary directory is not provenance; a stable placeholder
            # keeps receipts (and their hashes) reproducible for identical inputs.
            receipt["command"] = [str(part).replace(raw_tmp, "<tmp>") for part in cmd]
            proc = _run_foldseek(cmd, timeout_seconds)
            if proc.returncode != 0:
                return outcome(
                    cluster_by_result_id={},
                    n_structures=len(pdbs),
                    n_clusters=0,
                    status="failed",
                    structure_scope=structure_scope,
                    n_scope_fallback=n_scope_fallback,
                    stderr_tail=(proc.stderr or proc.stdout or "").replace(raw_tmp, "<tmp>")[-500:],
                )
            cluster_map = _parse_cluster_tsv(tmp, name_to_rid)
            if not cluster_map:
                return outcome(
                    cluster_by_result_id={},
                    n_structures=len(pdbs),
                    n_clusters=0,
                    status="no_clusters",
                    structure_scope=structure_scope,
                    n_scope_fallback=n_scope_fallback,
                )
            n_clusters = len(set(cluster_map.values()))
            return outcome(
                cluster_by_result_id=cluster_map,
                n_structures=len(pdbs),
                n_clusters=n_clusters,
                status="ok",
                structure_scope=structure_scope,
                n_scope_fallback=n_scope_fallback,
            )
    except PlanningDeadlineReached:
        raise  # Do not cache or report an incomplete pass as a measured result.
    except Exception as exc:  # noqa: BLE001
        return outcome(
            cluster_by_result_id={},
            n_structures=len(pdbs),
            n_clusters=0,
            status="failed",
            structure_scope=structure_scope,
            stderr_tail=f"{type(exc).__name__}: {exc}",
        )


def apply_clusters_to_bins(
    results: list[ResultRecord],
    cluster_map: dict[str, str],
    bin_key: str = "foldseek",
) -> int:
    """Add cluster IDs to in-memory result bins and return the number updated.

    The frozen dataclass contains a mutable bins mapping. foldseek denotes
    scored-structure clustering; foldseek_su denotes strict-only clustering.
    """
    n = 0
    for r in results:
        cid = cluster_map.get(r.result_id)
        if cid is None:
            continue
        r.bins[bin_key] = cid
        n += 1
    return n

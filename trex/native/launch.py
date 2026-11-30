"""Native launch construction: from a validated candidate to a started worker process.

Everything here determines what a native method actually runs (argv, environment,
GPU binding, prepared inputs and launch records); method qualification receipts
bind this module's import closure. The controller decides *whether* and *where*
to launch (parent selection, length policy, slots); this module decides *how*.
No global campaign state is read: the run seed, runtime paths and target chain
facts are explicit arguments.
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import TYPE_CHECKING

from ..backend_extensions import validate_backend_command
from ..backends.af2 import prepare_af2_refilter_launch
from ..backends.complexa import build_complexa_overrides, build_complexa_shell_command
from ..backends.process_management import (
    popen_kwargs as _popen_kwargs,
    worker_environment as _credential_free_environment,
)
from ..backends.proteinmpnn import prepare_proteinmpnn_launch
from ..backends.worker_memory import (
    apply_worker_memory_environment as _apply_worker_memory_environment,
    extension_memory_environment as _extension_memory_environment,
)
from .errors import PermanentDispatchSkip, PrelaunchFailure
from .gpu import physical_gpu as _physical_gpu

if TYPE_CHECKING:
    from ..campaign.runtime import RuntimePaths
    from ..schemas import ActionCandidate


def _exec_af2_refilter_async(
    cand: ActionCandidate,
    out_dir: Path,
    parent_pdb: Path,
    target_chain: str,
    binder_chain: str,
    gpu_id: str,
    *,
    runtime_paths: RuntimePaths,
    campaign_seed: int,
    metric_reference_pdb: Path | None = None,
) -> tuple["subprocess.Popen | None", Path]:
    """Launch standardized AF2 evaluation and return the process handle and output
    directory.

    The caller waits and parses af2_refilter_result.json for designs requiring separate
    evaluation.
    """
    paths = runtime_paths
    out_dir.mkdir(parents=True, exist_ok=True)
    if not paths.complexa_python.exists():
        print(
            "  [SKIP] python missing for AF2 refilter: " f"{paths.complexa_python}",
            flush=True,
        )
        return None, out_dir
    if not parent_pdb.exists():
        print(f"  [SKIP] parent_pdb missing for AF2 refilter: {parent_pdb}", flush=True)
        return None, out_dir
    if not paths.af2_data_dir.exists():
        print(
            f"  [SKIP] AF2 multimer params missing: {paths.af2_data_dir}",
            flush=True,
        )
        return None, out_dir

    launch = prepare_af2_refilter_launch(
        output_dir=out_dir,
        parent_pdb=parent_pdb,
        target_chain=target_chain,
        binder_chain=binder_chain,
        gpu_id=gpu_id,
        python=paths.complexa_python,
        community_root=paths.community_models_root,
        af2_data_dir=paths.af2_data_dir,
        trex_repo_root=paths.repo_root,
        candidate_id=cand.candidate_id,
        campaign_seed=campaign_seed,
        config_delta=cand.config_delta,
        metric_reference_pdb=metric_reference_pdb,
    )
    log_path = out_dir / "worker.log"
    from ..backends.af2_resident import RESIDENT, evaluator_mode, pool as resident_pool, write_per_process_mode
    if evaluator_mode() == RESIDENT:
        # Same argv/environment, evaluated by this GPU's resident AF2 worker (model loaded once).
        print(f"  [worker:af2_refilter][gpu={gpu_id}] pdb={parent_pdb.name} (resident)", flush=True)
        proc = resident_pool().submit(launch, gpu_id=gpu_id, log_path=log_path)
        proc._trex_worker_log_path = log_path
        return proc, launch.output_dir
    write_per_process_mode(launch.output_dir)
    log_fp = open(log_path, "w")
    print(f"  [worker:af2_refilter][gpu={gpu_id}] pdb={parent_pdb.name}", flush=True)
    proc = subprocess.Popen(
        launch.argv,
        env=launch.environment,
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        **_popen_kwargs(),
    )
    log_fp.close()  # The child owns a duplicate file descriptor; close the parent handle.
    proc._trex_worker_log_path = log_path
    return proc, launch.output_dir

def _cif_to_pdb(cif_path: Path) -> Path | None:
    """Convert CIF to a cached sibling PDB for PDB-only consumers. Return None on
    conversion failure.
    """
    if cif_path.suffix.lower() != ".cif":
        return cif_path
    pdb_path = cif_path.with_suffix(".converted.pdb")
    if pdb_path.exists() and pdb_path.stat().st_size > 0:
        return pdb_path
    try:
        from Bio.PDB import MMCIFParser, PDBIO  # type: ignore

        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure(cif_path.stem, str(cif_path))
        io = PDBIO()
        io.set_structure(structure)
        io.save(str(pdb_path))
        if pdb_path.exists() and pdb_path.stat().st_size > 0:
            return pdb_path
    except Exception as e:
        print(f"  [cif_to_pdb] {cif_path.name} failed: {e}", flush=True)
    return None

def _pdb_chain_ids(path: Path) -> tuple[str, ...]:
    """Return distinct chain IDs from ATOM rows in file order.

    Supports PDB and mmCIF input; returns an empty tuple for missing or unreadable files.
    """
    if not path.exists():
        return ()
    out: list[str] = []
    is_cif = path.suffix.lower() in {".cif", ".mmcif"}
    try:
        lines = path.read_text(errors="ignore").splitlines()
    except OSError:
        return ()
    for raw in lines:
        if not raw.startswith("ATOM"):
            continue
        if is_cif:
            parts = raw.split()
            chain_id = parts[6].strip() if len(parts) > 6 else ""
        else:
            if len(raw) < 22:
                continue
            chain_id = raw[21].strip()
        if chain_id and chain_id not in out:
            out.append(chain_id)
    return tuple(out)



def _pdb_residues_per_chain(path: Path) -> dict[str, int]:
    """Count distinct residues per chain (ATOM lines only). PDB + mmCIF."""
    if not path.exists():
        return {}
    is_cif = path.suffix.lower() in {".cif", ".mmcif"}
    seen: set[tuple[str, str]] = set()
    counts: dict[str, int] = {}
    try:
        lines = path.read_text(errors="ignore").splitlines()
    except OSError:
        return {}
    for raw in lines:
        if not raw.startswith("ATOM"):
            continue
        if is_cif:
            parts = raw.split()
            if len(parts) < 9:
                continue
            ch = parts[6].strip()
            resseq = parts[8].strip() if len(parts) > 8 else parts[-1]
        else:
            if len(raw) < 27:
                continue
            ch = raw[21].strip()
            resseq = raw[22:27].strip()
        if not ch:
            continue
        key = (ch, resseq)
        if key in seen:
            continue
        seen.add(key)
        counts[ch] = counts.get(ch, 0) + 1
    return counts

def _csv_chains(chain_ids: list[str] | tuple[str, ...]) -> str:
    return ",".join(c for c in chain_ids if c)

#: Families whose native target conditioning is sequence-only (their plugin applies the
#: one-hotspot-copy-per-repeated-target-chain policy).
SEQUENCE_ONLY_FAMILIES = frozenset({"esmfold2_design"})

def sequence_only_launch_target(target, family: str):
    """The configured per-site hotspot anchor of a sequence-only family.

    ESMFold2-design's hotspot mapping (trex_esmfold2.adapter.sequence_only_hotspots) keeps the
    hotspots of the first chain, in launch order, inside each group of identical target chains
    and records the dropped ones on the assessment. ``execution.sequence_only_hotspots``
    (env ``TREX_SEQUENCE_ONLY_HOTSPOTS``, e.g. ``C82``) names that anchor explicitly: a
    sequence-only family receives exactly those tokens, so the mapping anchors their chain
    and keeps one hotspot per interchangeable copy group.

    A site can hold several hotspots on one chain (e.g. five hotspots, three of them,
    C82/C85/C86, on the same chain). Reordering alone would leave all of them in the anchor
    group, which the qualification check of that mapping rejects ("not one hotspot per
    interchangeable copy group"), so the configured anchor set is the whole launch target for
    these families; the dropped hotspots are still recorded on the assessment. Structure-conditioned
    families receive the target exactly as configured.
    """
    configured = [token for token in os.environ.get("TREX_SEQUENCE_ONLY_HOTSPOTS", "").split(",") if token]
    if not configured or family not in SEQUENCE_ONLY_FAMILIES:
        return target
    hotspots = list(target.hotspots or ())
    missing = [token for token in configured if token not in hotspots]
    if missing:
        raise ValueError(f"sequence_only_hotspots {missing} are not hotspots of target {target.target_id}")
    return dc_replace(target, hotspots=configured)

def _first_free_chain_id(used: list[str] | tuple[str, ...], default: str = "B") -> str:
    used_set = {c for c in used if c}
    if default and default not in used_set:
        return default
    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        if c not in used_set:
            return c
    return default or "B"

def _resolve_pdb_chains(
    pdb_path: Path,
    *,
    target_default: str = "A",
    binder_default: str = "B",
    target_res_count: int | None = None,
    target_chain_ids: list[str] | tuple[str, ...] | None = None,
    target_pdb: Path | None = None,
) -> tuple[str, str]:
    """Introspect a parent PDB to pick (target_chain, binder_chain).

    Parent PDBs reach the AF2 refilter from heterogeneous sources whose chain
    conventions DIFFER. Prefer the target constraint's chain IDs when a
    multi-chain target is preserved. Otherwise fall back to
    residue-count matching, only for callers without a target reference.
    All production dispatch paths supply target_pdb and verify exact target
    subunit sequences; unknown or ambiguous roles cannot dispatch.
    """
    if target_pdb is not None:
        from ..output_identity import resolve_output_chains
        from ..af2_chain_identity import ChainIdentityError

        try:
            mapping = resolve_output_chains(
                pdb_path,
                target_pdb,
                target_chain_ids or (),
            )
        except ChainIdentityError as exc:
            raise PermanentDispatchSkip(
                f"Unresolved parent output chain identity: {exc}"
            ) from exc
        return ",".join(mapping["target_chains"]), mapping["binder_chain"]
    counts = _pdb_residues_per_chain(pdb_path)
    if len(counts) < 2:
        return target_default, binder_default

    known = tuple(c for c in (target_chain_ids or ()) if c)
    tref = target_res_count
    if len(known) > 1 and tref is not None:
        tol = 0.15 * tref
        target_like = tuple(c for c, n in counts.items() if abs(n - tref) <= tol)
        if len(target_like) == len(known):
            non_target = [c for c in counts if c not in target_like]
            if non_target:
                binder = max(non_target, key=lambda c: counts[c])
                return _csv_chains(target_like), binder
        collapsed_target = [
            c
            for c, n in counts.items()
            if abs(n - tref * len(known)) <= tol * len(known)
        ]
        if len(collapsed_target) == 1:
            target = collapsed_target[0]
            binder = max((c for c in counts if c != target), key=lambda c: counts[c])
            return target, binder

    if len(known) > 1:
        present_known = tuple(c for c in known if c in counts)
        if len(present_known) == len(known):
            non_target = [c for c in counts if c not in present_known]
            if non_target:
                binder = max(non_target, key=lambda c: counts[c])
                return _csv_chains(present_known), binder

    if tref is not None:
        target = min(counts, key=lambda c: abs(counts[c] - tref))
        binder = max((c for c in counts if c != target), key=lambda c: counts[c])
        if abs(counts[target] - tref) > 0.15 * tref:
            print(
                f"  [WARN _resolve_pdb_chains] no chain matches target size "
                f"~{tref} in {pdb_path.name} (chains={counts}); using closest={target}",
                flush=True,
            )
        return target, binder
    print(
        f"  [WARN _resolve_pdb_chains] target size unknown for {pdb_path.name} "
        f"(chains={counts}); defaulting target={target_default}/binder={binder_default}",
        flush=True,
    )
    return target_default, binder_default


def _exec_proteinmpnn_async(
    cand: ActionCandidate,
    out_dir: Path,
    parent_pdb: Path,
    gpu_id: str,
    binder_chain: str = "B",
    *,
    runtime_paths: RuntimePaths,
    campaign_seed: int,
) -> tuple["subprocess.Popen | None", Path]:
    """Launch ProteinMPNN sequence redesign.

    The parser threads sequences onto the parent structure; downstream AF2 evaluation
    supplies qualification measurements.
    """
    paths = runtime_paths
    out_dir.mkdir(parents=True, exist_ok=True)
    proteinmpnn_directory = paths.proteinmpnn_dir
    if not proteinmpnn_directory.exists() or not paths.proteinmpnn_weights.exists():
        print(f"  [SKIP] ProteinMPNN scripts/weights missing", flush=True)
        return None, out_dir
    if not paths.complexa_python.exists() or not parent_pdb.exists():
        print(f"  [SKIP] python or parent PDB missing", flush=True)
        return None, out_dir

    launch = prepare_proteinmpnn_launch(
        output_dir=out_dir,
        parent_pdb=parent_pdb,
        binder_chain=binder_chain,
        gpu_id=gpu_id,
        python=paths.complexa_python,
        proteinmpnn_dir=proteinmpnn_directory,
        candidate_id=cand.candidate_id,
        campaign_seed=campaign_seed,
        config_delta=cand.config_delta,
    )
    sequence_count = int((cand.config_delta or {}).get("num_seq_per_target", 8))
    log_path = out_dir / "worker.log"
    log_fp = open(log_path, "w")
    print(
        f"  [worker:proteinmpnn][gpu={gpu_id}] "
        f"parent={parent_pdb.name} num_seq={sequence_count}",
        flush=True,
    )
    proc = subprocess.Popen(
        launch.argv,
        env=launch.environment,
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        **_popen_kwargs(),
    )
    log_fp.close()
    proc._trex_worker_log_path = log_path
    return proc, launch.output_dir

def _exec_complexa_async(
    cand: ActionCandidate,
    out_dir: Path,
    target_id: str,
    run_name: str,
    gpu_id: str,
    *,
    runtime_paths: RuntimePaths,
    campaign_seed: int,
    output_namespace: str | None = None,
) -> tuple["subprocess.Popen | None", Path]:
    """Launch Complexa asynchronously with a candidate-specific output directory. Return
    (None, out_dir) when the executable or weights are unavailable.
    """
    paths = runtime_paths
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    complexa_repository = paths.complexa_repo.expanduser().resolve()
    complexa_python = Path(os.path.abspath(paths.complexa_python.expanduser()))
    if not complexa_python.exists():
        print(f"  [SKIP] Complexa python missing", flush=True)
        return None, out_dir
    physical_run_name = (
        f"{run_name}_a{output_namespace}" if output_namespace else run_name
    )
    overrides = build_complexa_overrides(
        family=cand.method_family,
        candidate_id=cand.candidate_id,
        config_delta=cand.config_delta,
        target_id=target_id,
        run_name=physical_run_name,
        repo=complexa_repository,
        campaign_seed=campaign_seed,
        seed_run_name=run_name,
    )
    progress_path = out_dir / "trex_progress.jsonl"
    shell_command = build_complexa_shell_command(
        repo=complexa_repository,
        python=complexa_python,
        overrides=overrides,
        progress_path=progress_path,
        candidate_id=cand.candidate_id,
        worker_out=out_dir,
    )
    complexa_output_directory = (
        out_dir / "inference"
        / f"search_binder_local_pipeline_{target_id}_{physical_run_name}"
    )
    from ..backends.complexa import (progress_protocol_id, effective_complexa_config, initial_default_record,
                                    phase_workload)
    # A profile initial default (the paper's MCTS recipe) is part of what this launch runs;
    # without one (target-frame) the effective config is the explicit request.
    effective = effective_complexa_config(cand.method_family, cand.config_delta)
    profile_defaults = initial_default_record(cand.method_family)
    configuration = {
        "schema_version": 1, "candidate_id": cand.candidate_id,
        "requested_config": cand.config_delta,
        "effective_config": effective,
        "effective_config_scope": "explicit overrides only; omitted parameters inherit pinned native config",
        "batch_policy": {"requested": cand.config_delta.get("batch_size"),
            "source": "explicit_request" if "batch_size" in cand.config_delta else "pinned_native_config",
            "explicit_ceiling": os.environ.get("TREX_COMPLEXA_MAX_BATCH_SIZE") or None,
            "automatic_clipping": False, "search_batch_override": False},
        "phase_workload": phase_workload(cand.method_family, effective),
        "native_overrides": overrides, "progress_protocol_id": progress_protocol_id(overrides),
        "storage": {
            "working_directory": str(out_dir),
            "output_directory": str(complexa_output_directory),
            # Keep the configured short temporary path; deep worker paths can
            # exceed PyTorch's Unix-socket limit. Unset means native fallback.
            "inherited_tmpdir": os.environ.get("TMPDIR"),
        },
    }
    from ..methods.runtime_settings import runtime_record
    runtime_settings = runtime_record(cand.method_family)
    if runtime_settings is not None:
        # Non-scientific runtime setting (JAX allocator); exported by the shell command.
        configuration["runtime_settings"] = runtime_settings
    if profile_defaults is not None:
        configuration["effective_config_scope"] = (
            "explicit overrides plus the recorded initial-default profile for omitted settings "
            "(initial_default_profile); other omitted parameters inherit pinned native config")
        configuration["initial_default_profile"] = profile_defaults
    (out_dir / "launch_configuration.json").write_text(json.dumps(configuration, indent=2, sort_keys=True))
    worker_environment = _credential_free_environment()
    worker_environment["CUDA_VISIBLE_DEVICES"] = _physical_gpu(gpu_id)
    log_path = out_dir / "worker.log"
    log_fp = open(log_path, "w")
    print(
        f"  [worker:{cand.method_family}][gpu={gpu_id}] launching → {physical_run_name}",
        flush=True,
    )
    proc = subprocess.Popen(
        ["bash", "-c", shell_command],
        env=worker_environment,
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        **_popen_kwargs(),
    )
    log_fp.close()
    proc._trex_worker_log_path = log_path
    proc._trex_progress_path = progress_path
    from ..backends.complexa import progress_protocol_id, bounded_complexa_config
    proc._trex_progress_protocol_id = progress_protocol_id(overrides)
    return proc, complexa_output_directory


def _exec_extension_async(adapter, context, worker_out: Path, *, gpu_id: str):
    """Start one validated extension-adapter command; return (process, output directory)."""
    try:
        command = validate_backend_command(adapter.build_command(context), worker_out)
        command.output_dir.mkdir(parents=True, exist_ok=True)
        worker_out.mkdir(parents=True, exist_ok=True)
        env = _credential_free_environment(command.env)  # Also drops credentials an adapter adds
        memory_receipt = _apply_worker_memory_environment(
            env, _extension_memory_environment(context.candidate.method_family))
        if memory_receipt:
            (worker_out / "memory_environment.json").write_text(
                json.dumps(memory_receipt, indent=2, sort_keys=True) + "\n")
        # The operator adapter may select program options, but the controller
        # remains authoritative for worker-slot GPU isolation.
        env["CUDA_VISIBLE_DEVICES"] = "" if gpu_id == 'cpu' else _physical_gpu(gpu_id)
        log_path = worker_out / "worker.log"
        argv = list(command.argv)
        cwd = str(command.cwd) if command.cwd is not None else None
        popen_options = _popen_kwargs()
        log_fp = log_path.open("w")
    except PermanentDispatchSkip:
        raise
    except Exception as exc:
        if gpu_id != 'cpu':
            raise
        # No Popen call has been attempted. Reuse the existing unstarted-release
        # path; exceptions from Popen or later still require recovery evidence.
        raise PrelaunchFailure(
            f"CPU extension preparation failed before process creation: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            **popen_options,
        )
    finally:
        log_fp.close()
    out_dir = command.output_dir
    proc._trex_worker_log_path = log_path
    print(
        f"  [worker:{context.candidate.method_family}][gpu={gpu_id}] launching extension",
        flush=True,
    )
    return proc, out_dir

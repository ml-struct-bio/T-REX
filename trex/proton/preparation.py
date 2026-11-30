"""Prepare reproducible native center inputs for admitted campaign parents.

The controller prepares supported single and mixed center compositions under
the pinned native scan rule. The LLM selects a plan, lambda, seed and output
count. Preparation uses the shared campaign budget without a parent quota,
prior-stage requirement, or reservation of hypothetical future design blocks.

Actual CPU-only preparation cost, exact source/input identities, process-group
liveness, timeouts and restart/shutdown settlement follow the T-REX controller
contracts. The config key is ``proton.auto_prepare_stage_a``; explicit
false disables preparation, otherwise configured Proton preparation is enabled.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

JOB_SCHEMA = "trex.proton-center-preparation-job.v1"
KILL_GRACE_S = 30          # wrapper kill/exit latency inside the reservation
KILL_CONFIRM_S = 2.        # how long the service backstop waits for a SIGKILL to take effect
LAUNCH_GRACE_S = 120       # reserved but never started -> released unstarted
TIER_ORDER = {"PH-P0": 0, "PH-P1": 1, "PH-P2": 2}
CPU_OUTSIDE_WORKER_POOL = "cpu_core_h_outside_worker_pool"  # charge basis
LEGACY_GPU_INTERVAL = "gpu_worker_wall_interval_legacy"  # GPU-interval basis, honoured when a reservation records it
_PROCS: dict = {}          # job_id -> Popen handle of this controller process (reaping only)


# ---------------------------------------------------------------------------
# Configuration (fail closed)
# ---------------------------------------------------------------------------

def settings(config: dict) -> dict:
    proton = config.get("proton") or {}
    flag = proton.get("auto_prepare_stage_a", True)
    if flag is False:
        return {"enabled": False, "reason": "disabled_by_config"}
    if flag is not True:
        return {"enabled": False, "reason": "invalid_config: proton.auto_prepare_stage_a must be a boolean"}
    prep = proton.get("center_preparation")
    caps = proton.get("pilot_block_caps") or {}
    try:
        from ..identity import require_digest
        if not isinstance(prep, dict) or set(prep) != {"runtime_manifest", "runtime_manifest_sha256",
                                                        "cpu_threads", "timeout_s"}:
            raise ValueError("proton.center_preparation needs exactly runtime_manifest, runtime_manifest_sha256, "
                             "cpu_threads, timeout_s")
        require_digest(prep["runtime_manifest_sha256"])
        if type(prep["cpu_threads"]) is not int or prep["cpu_threads"] < 1:
            raise ValueError("center_preparation.cpu_threads must be a positive integer")
        if type(prep["timeout_s"]) is not int or prep["timeout_s"] < 1:
            raise ValueError("center_preparation.timeout_s must be a positive integer")
        require_digest(proton.get("python_sha256"))
        if not proton.get("python"):
            raise ValueError("proton.python is required")
    except (ValueError, TypeError, AttributeError) as exc:
        return {"enabled": False, "reason": f"invalid_config: {exc}"}
    reserved_s = prep["timeout_s"] + KILL_GRACE_S
    return {"enabled": True, "reason": None, **prep, "python": proton["python"],
            "python_sha256": proton["python_sha256"], "pilot_block_caps": caps,
            "reservation": {"gpu_h": 0., "cpu_core_h": reserved_s * prep["cpu_threads"] / 3600,
                            "charge_basis": CPU_OUTSIDE_WORKER_POOL,
                            "basis": "allocated CPU threads x (timeout + kill grace); CPU-only process outside "
                                     "the GPU worker pool, 0 worker GPU-h"}}


STAGE_B_MODES = ("disabled", "controller_after_tau_freeze")


def stage_b_mode(config: dict) -> dict:
    """Mixed centers are available during ordinary preparation, without a stage gate."""
    return {'enabled':settings(config)['enabled'], 'mode':'independent',
            'reason':'Center composition is chosen by the LLM; no prior-stage or tau requirement'}


def _jobs_root(adapter) -> Path:
    return Path(adapter.archive.root) / "proton_registry" / "preparation_jobs"


# ---------------------------------------------------------------------------
# Process identity (restart-safe tracking without trusting a bare pid)
# ---------------------------------------------------------------------------

def _boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


def _start_ticks(pid: int) -> int | None:
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


def _group_liveness(pgid: int) -> str:
    """Check the remaining writers only after the leader ended; zombies cannot write."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return "exited"
    except OSError:
        return "unknown"
    unknown = False
    try:
        for path in Path("/proc").iterdir():
            if not path.name.isdecimal():
                continue
            try:
                fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
                if int(fields[2]) == pgid and fields[0] not in {"Z", "X"}:
                    return "running"
            except (FileNotFoundError, ProcessLookupError):
                continue  # exited while being read
            except (OSError, IndexError, ValueError):
                unknown = True  # cannot exclude an unreadable group member
    except OSError:
        return "unknown"
    return "unknown" if unknown else "exited"


def _liveness(process: dict | None) -> str:
    """``running``, ``exited`` or ``unknown`` for the recorded wrapper's group.

    The wrapper starts a session and its runner inherits the group. A missing/zombie
    leader alone does not prove that its writers ended. Keep the reservation until
    its writers end; unreadable or incomplete identity never authorizes a signal.
    A record from another node is exited: the wrapper ran
    inside the controller's single-node Slurm job, whose processes Slurm ends with the job,
    so a controller on another node means that allocation and the wrapper ended. Service
    and shutdown use this one verdict."""
    if not process or process.get("node") != socket.gethostname():
        return "exited"  # another node: its allocation ended with it (single-node Slurm jobs)
    try:
        fields = Path(f"/proc/{process.get('pid')}/stat").read_text().rsplit(")", 1)[1].split()
        ticks = int(fields[19])
    except (FileNotFoundError, ProcessLookupError):
        fields, ticks = None, None
    except (OSError, IndexError, ValueError):
        return "unknown"
    recorded_ticks, recorded_boot, boot = process.get("start_ticks"), process.get("boot_id"), _boot_id()
    if ticks is not None and recorded_ticks is not None and ticks != recorded_ticks:
        return "exited"  # the pid belongs to another process now
    if None not in (boot, recorded_boot) and recorded_boot != boot:
        return "exited"  # recorded on an earlier boot
    if fields is None or fields[0] in {"Z", "X"}:
        group = _group_liveness(process["pid"])
        if group != "running":
            return group
        # The leader is gone, but its group still contains a writer. As in worker
        # recovery, another boot or a reused leader was excluded above.
    if None in (boot, recorded_boot, recorded_ticks):
        return "unknown"  # a live pid whose identity cannot be confirmed (current or recorded)
    return "running"


def _recorded_process(entry: dict, started: dict | None = None) -> dict | None:
    """The wrapper's own identity record, else the controller's launch record of it."""
    if started is None:
        path = entry["dir"] / "started.json"
        try:
            started = json.loads(path.read_text()) if path.exists() else None
        except (OSError, ValueError):
            started = None  # unreadable: the launch record identifies the same wrapper
    return (started or {}).get("process") or entry["state"].get("process")


def _observed_liveness(entry: dict) -> str | None:
    """An active job's writer liveness as the controller can observe it (read-only view)."""
    if entry["state"]["status"] not in {"reserved", "running"}:
        return None
    proc = _PROCS.get(entry["job"]["job_id"])
    if proc is not None and proc.poll() is None:
        return "running"
    return _liveness(_recorded_process(entry))


def _exit_proven(proc, process: dict | None) -> bool:
    """Both the owned wrapper and its recorded process group must have ended."""
    return not (proc is not None and proc.poll() is None) and _liveness(process) == "exited"


def _await_exit(proc, process: dict | None, seconds: float) -> bool:
    until = time.monotonic() + seconds
    while not _exit_proven(proc, process) and time.monotonic() < until:
        time.sleep(.05)
    return _exit_proven(proc, process)


def _process_identity(pid: int) -> dict:
    return {"pid": pid, "start_ticks": _start_ticks(pid), "boot_id": _boot_id(), "node": socket.gethostname()}


def _reap(job_id):
    proc = _PROCS.get(job_id)
    if proc is not None and proc.poll() is not None:
        _PROCS.pop(job_id, None)


# ---------------------------------------------------------------------------
# Ledger reservation / settlement (one transaction each, pH lane)
# ---------------------------------------------------------------------------

def _reserve(ledger, job: dict, job_sha256: str) -> dict:
    """Atomic pH reservation before launch (ledger API shared with other pH auxiliary work)."""
    reservation = job["reservation"]
    return ledger.reserve_ph_auxiliary(charge_id=job["charge_id"], kind="center_preparation", job_id=job["job_id"],
                                       gpu_h=reservation["gpu_h"], cpu_core_h=reservation["cpu_core_h"],
                                       receipt_sha256=job_sha256,
                                       basis=reservation.get("charge_basis", LEGACY_GPU_INTERVAL))


def _settle(ledger, charge_id: str, *, gpu_h: float, cpu_core_h: float, receipt_sha256: str, basis: str) -> dict:
    return ledger.settle_ph_auxiliary(charge_id, gpu_h=gpu_h, cpu_core_h=cpu_core_h, receipt_sha256=receipt_sha256,
                                      basis=basis)


# ---------------------------------------------------------------------------
# Job records
# ---------------------------------------------------------------------------

def _load_jobs(adapter) -> list[dict]:
    root = _jobs_root(adapter)
    out = []
    for directory in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        try:
            job = json.loads((directory / "job.json").read_text())
            state = json.loads((directory / "state.json").read_text())
        except (OSError, ValueError):
            continue  # a half-created job without state never reserved anything (state is written first)
        if job.get("schema") != JOB_SCHEMA or job.get("job_id") != directory.name:
            continue
        out.append({"dir": directory, "job": job, "state": state})
    return out


def _write_state(entry: dict, **changes) -> None:
    from ..identity import atomic_json
    entry["state"] = {**entry["state"], **changes, "updated_at": time.time()}
    atomic_json(entry["dir"] / "state.json", entry["state"])


CHARGE_BASES = {
    CPU_OUTSIDE_WORKER_POOL: ("allocated CPU threads x wall interval; CPU-only process outside the GPU worker pool, "
                              "0 worker GPU-h; not a utilization measurement"),
    LEGACY_GPU_INTERVAL: ("one GPU-worker wall interval + allocated CPU threads (GPU-interval reservation basis, "
                          "settled on the basis it was reserved under); not a utilization measurement")}


def charge_basis(wall_s: float, threads: int, *, basis: str = CPU_OUTSIDE_WORKER_POOL) -> dict:
    """The one center-preparation charge rule.

    The automatic service (``_cost_receipt``) and the operator script
    ``scripts/qualify_proton_pilot.py`` both charge exactly this: CPU core-hours
    of the allocated threads over the wall interval and 0 worker GPU-h (the job
    is CPU-only and holds no GPU worker slot), so neither ``spent_gpu_h`` nor the
    pH GPU reservation counts it. A job reserved under the GPU-interval
    basis settles on that recorded basis (``basis=LEGACY_GPU_INTERVAL``).
    """
    if isinstance(wall_s, bool) or not isinstance(wall_s, (int, float)) or wall_s < 0:
        raise ValueError("Preparation wall interval must be a nonnegative number of seconds")
    if type(threads) is not int or threads < 1:
        raise ValueError("Allocated CPU threads must be a positive integer")
    if basis not in CHARGE_BASES:
        raise ValueError(f"Unknown center-preparation charge basis: {basis}")
    return {"gpu_h": 0. if basis == CPU_OUTSIDE_WORKER_POOL else wall_s / 3600,
            "cpu_core_h": wall_s * threads / 3600, "charge_basis": basis, "basis": CHARGE_BASES[basis]}


def _cost_receipt(entry: dict, *, wall_s: float | None, measurement: str, threads: int) -> tuple[dict, str]:
    """Write-once settlement receipt; replay reuses it byte for byte."""
    from ..af2_observation import file_sha256
    from ..identity import atomic_json
    path = entry["dir"] / "cost.json"
    if not path.exists():
        job = entry["job"]
        if wall_s is None:
            gpu, cpu = job["reservation"]["gpu_h"], job["reservation"]["cpu_core_h"]
        else:
            charge = charge_basis(wall_s, threads, basis=job["reservation"].get("charge_basis", LEGACY_GPU_INTERVAL))
            gpu, cpu = charge["gpu_h"], charge["cpu_core_h"]
        atomic_json(path, {"schema": "trex.proton-center-preparation-cost.v1", "job_id": job["job_id"],
                           "charge_id": job["charge_id"], "wall_s": wall_s, "gpu_h": gpu, "cpu_core_h": cpu,
                           "measurement": measurement, "allocated_threads": threads,
                           "charge_basis": job["reservation"].get("charge_basis", LEGACY_GPU_INTERVAL),
                           "basis": job["reservation"]["basis"] + "; CPU-only process, CUDA hidden"})
    return json.loads(path.read_text()), file_sha256(path)


def _outcome(entry: dict, finished: dict | None) -> dict:
    """Classify the runner receipt: prepared families, terminal and transient failures."""
    job = entry["job"]
    result_path = entry["dir"] / "prepared" / "run_result.json"
    result = None
    if result_path.exists():
        try:
            result = json.loads(result_path.read_text())
        except ValueError:
            result = None
    if result is not None and result.get("status") in {"prepared", "incomplete"} and isinstance(result.get("groups"), list):
        prepared = [g["family"] for g in result["groups"] if g.get("status") == "prepared"]
        failed = [{"family": g.get("family"), "reason": g.get("reason")} for g in result["groups"]
                  if g.get("status") != "prepared"]
        return {"class": "prepared" if not failed else "partial", "prepared": prepared,
                "terminal_failures": failed, "transient": False}
    transient = (finished is None or finished.get("timed_out") or finished.get("return_code") is None
                 or finished.get("return_code", 0) < 0 or result is None)
    reason = (result or {}).get("error") or ("timeout" if finished and finished.get("timed_out")
                                             else f"return_code={None if finished is None else finished.get('return_code')}")
    return {"class": "transient_failure" if transient else "terminal_failure", "prepared": [],
            "terminal_failures": [] if transient else [{"family": f, "reason": reason} for f in job["families"]],
            "transient": bool(transient), "reason": reason}


def _finish(adapter, entry: dict, *, finished: dict | None, measurement: str) -> None:
    from .registry import PlanStale, register_plan
    job = entry["job"]
    wall = None if finished is None else finished.get("wall_s")
    cost, cost_sha = _cost_receipt(entry, wall_s=wall, measurement=measurement, threads=job["cpu_threads"])
    _settle(adapter.ledger, job["charge_id"], gpu_h=cost["gpu_h"], cpu_core_h=cost["cpu_core_h"],
            receipt_sha256=cost_sha, basis=cost["measurement"])
    outcome = _outcome(entry, finished)
    registered, registration_failures = [], []
    for family in outcome["prepared"]:
        try:
            plan = register_plan(adapter, parent_id=job["parent_id"], prepared_root=entry["dir"] / "prepared",
                                 family=family)
            registered.append({"family": family, "center_plan_id": plan["center_plan_id"]})
        except PlanStale as exc:
            registration_failures.append({"family": family, "reason": f"stale_source: {exc}", "terminal": False})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            registration_failures.append({"family": family, "reason": f"{type(exc).__name__}: {exc}",
                                          "terminal": True})
    keyed = [{"parent_key": job["origin_parent_key"], "family": f["family"]}
             for f in outcome["terminal_failures"] + [r for r in registration_failures if r["terminal"]]
             if f.get("family")]
    _write_state(entry, status="settled", outcome={**outcome, "registered": registered,
                                                   "registration_failures": registration_failures,
                                                   "terminal_failures_keyed": keyed},
                 charged={"gpu_h": cost["gpu_h"], "cpu_core_h": cost["cpu_core_h"], "measurement": measurement})


def _release_unstarted(adapter, entry: dict) -> None:
    from ..identity import atomic_json
    from ..af2_observation import file_sha256
    path = entry["dir"] / "cost.json"
    if not path.exists():
        atomic_json(path, {"schema": "trex.proton-center-preparation-cost.v1", "job_id": entry["job"]["job_id"],
                           "charge_id": entry["job"]["charge_id"], "wall_s": 0., "gpu_h": 0., "cpu_core_h": 0.,
                           "measurement": "released_unstarted_no_wrapper_started"})
    _settle(adapter.ledger, entry["job"]["charge_id"], gpu_h=0., cpu_core_h=0., receipt_sha256=file_sha256(path),
            basis="released_unstarted_no_wrapper_started")
    _write_state(entry, status="settled", outcome={"class": "transient_failure", "prepared": [], "transient": True,
                                                   "terminal_failures": [], "reason": "never_started",
                                                   "registered": [], "registration_failures": [],
                                                   "terminal_failures_keyed": []},
                 charged={"gpu_h": 0., "cpu_core_h": 0., "measurement": "released_unstarted"})


def _advance(adapter, entry: dict, now: float) -> None:
    """Move one reserved/running job toward settlement; idempotent on restart."""
    job, state, directory = entry["job"], entry["state"], entry["dir"]
    _reap(job["job_id"])
    try:
        started = json.loads((directory / "started.json").read_text()) if (directory / "started.json").exists() else None
    except (OSError, ValueError):
        started = {}  # written but unreadable: it started; the launch record identifies the wrapper
    finished = json.loads((directory / "finished.json").read_text()) if (directory / "finished.json").exists() else None
    process = _recorded_process(entry, started)
    if finished is not None and _exit_proven(_PROCS.get(job["job_id"]), process):
        _finish(adapter, entry, finished=finished, measurement="wrapper_measured_runner_wall_interval")
        return
    if state["status"] == "reserved" and started is None and job["job_id"] not in _PROCS:
        if now - state.get("reserved_at", now) > LAUNCH_GRACE_S:
            _release_unstarted(adapter, entry)
        return
    liveness = _liveness(process)
    running = liveness == "running" or (job["job_id"] in _PROCS and _PROCS[job["job_id"]].poll() is None)
    if not running and liveness == "unknown":
        return  # An unreadable process record is not proof of exit: keep the reservation.
    if running:
        deadline = (state.get("launched_at") or (started or {}).get("started_at") or now) + job["timeout_s"] + KILL_GRACE_S
        if now <= deadline:
            return
        # Backstop for a hung wrapper (the wrapper itself kills the runner at its
        # timeout). Its interval is not measured: charge the full reservation, but only
        # once its exit is proven. A failed or not yet effective kill keeps the
        # reservation (the cutoff stays unresolved) and is retried on the next pass.
        own = _PROCS.get(job["job_id"])
        failure = None
        try:
            os.killpg(own.pid if own is not None else process["pid"], signal.SIGKILL)
        except (OSError, TypeError, KeyError) as exc:
            failure = f"{type(exc).__name__}: {exc}"
        if not _await_exit(own, process, KILL_CONFIRM_S):
            _write_state(entry, termination_unconfirmed={"at": now, "kill_error": failure})
            return
        measurement = "killed_by_controller_charged_reserved_cap"
    else:
        measurement = "exited_without_receipt_charged_reserved_cap"
    _reap(job["job_id"])
    if (directory / "finished.json").exists():  # finished between the two checks
        _finish(adapter, entry, finished=json.loads((directory / "finished.json").read_text()),
                measurement="wrapper_measured_runner_wall_interval")
        return
    _finish(adapter, entry, finished=None, measurement=measurement)


# ---------------------------------------------------------------------------
# Gates and selection
# ---------------------------------------------------------------------------

def _lane_gate(adapter) -> str | None:
    from ..execution.campaign_runtime import PROTON_FAMILY, capabilities
    try:
        cap = capabilities(adapter).get(PROTON_FAMILY)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return f'lane_unavailable: {type(exc).__name__}: {exc}'
    if cap is None:
        return "lane_not_configured: Proton is not an enabled campaign method"
    if not cap.get("executable"):
        return f"lane_unavailable: {cap.get('unavailable_reason')}"
    state = adapter.ledger.read()
    if not state.get("ph_limits"):
        return "pH_limits_not_configured"
    from ..execution.tranches import shared_goal_budget
    if state.get("ph_reservation_release") and not shared_goal_budget(state.get('ph_limits')):
        return "pH_reservation_returned: " + str(state["ph_reservation_release"].get("reason"))
    from ..execution.tranches import generation_block_reason
    blocked = generation_block_reason(state)
    if blocked and blocked.startswith("lease_overrun"):
        return "resource_violation: " + blocked
    return None


def _latest_admission(adapter) -> list[dict]:
    from .cache import checked_json
    root = Path(adapter.archive.root) / "proton_registry" / "admission_snapshots"
    latest = root / "latest.json"
    if not latest.exists():
        return []
    pointer = json.loads(latest.read_text())
    return checked_json(root / f"{pointer['snapshot_id']}.json", pointer["sha256"]).get("entries", [])


def _plan_inventory(adapter, state) -> dict:
    """Prepared families per parent, including Stage A blocks reserved in the ledger."""
    from .registry import _plan_parent_key_or_none, _registered_plans
    families = {}
    for plan in _registered_plans(adapter.archive.root):
        key = _plan_parent_key_or_none(adapter, plan)
        families.setdefault(key, set()).add(plan.get("family"))
    for batch in state["batches"].values():
        contract = batch.get("paired_contract") or {}
        if batch.get("admission_mode") == "paired_block" and contract.get("stage", "A") == "A":
            families.setdefault(contract.get("origin_parent_key") or f"unknown:{batch['candidate_id']}",
                                set()).add(contract.get("family"))
    families.pop(None, None)
    return {"families": families}


def terminal_family_failures(adapter) -> set:
    """(origin parent key, family) pairs whose preparation failed terminally under the current
    Proton source revision; ``_select``/``_select_stage_b`` never prepare them again."""
    from .registry import source_revision
    revision = source_revision()
    return {(f["parent_key"], f["family"]) for j in _load_jobs(adapter) if j["job"]["source_revision"] == revision
            for f in ((j["state"].get("outcome") or {}).get("terminal_failures_keyed") or [])}


def _select(adapter, jobs, state, revision) -> dict:
    from .cache import result_index
    from .registry import load_parent
    from .profiles import campaign_profile, configured_families
    families = configured_families(campaign_profile(getattr(adapter, "observation_profile", "canonical_af2_target_aligned"), adapter.config.get("proton")))
    inventory = _plan_inventory(adapter, state)
    entries = {e["parent_key"]: e for e in _latest_admission(adapter)
               if e.get("status") == "admissible" and e.get("registration_id")}
    order = {rid: i for i, rid in enumerate(result_index(adapter.archive))}
    terminal = {(f["parent_key"], f["family"]) for j in jobs if j["job"]["source_revision"] == revision
                for f in ((j["state"].get("outcome") or {}).get("terminal_failures_keyed") or [])}
    skipped, choices = [], []
    for key, entry in sorted(entries.items(), key=lambda kv: (TIER_ORDER.get(kv[1].get("tier"), 9),
                                                              order.get(kv[1]["local_ref"]["local_id"], 1 << 30), kv[0])):
        done = inventory["families"].get(key, set())
        missing = [f for f in families if f not in done and (key, f) not in terminal]
        if not missing:
            continue
        try:
            parent = load_parent(adapter, entry["registration_id"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            skipped.append({"parent_key": key, "reason": f"registration_unavailable: {exc}"})
            continue
        if parent["admission"]["status"] != "admissible" or parent["origin_parent_key"] != key:
            skipped.append({"parent_key": key, "reason": "registration_not_admissible"})
            continue
        same = [j for j in jobs if j["job"]["parent_id"] == parent["registration_id"]
                and j["job"]["families"] == missing and j["job"]["source_revision"] == revision]
        used = sum(j["state"]["status"] != "abandoned_unreserved" for j in same)
        # A never-reserved (abandoned) attempt is reused, not counted.
        choices.append({"parent": parent, "families": missing, "attempt": used + 1, "skipped": skipped,
                        "inventory": inventory})
    if choices:
        # A transiently failing parent never prevents untried parents from preparing.
        return min(choices, key=lambda choice: choice['attempt'])
    return {"parent": None, "skipped": skipped, "inventory": inventory}


def _budget_reason(adapter, state, cfg, *, new_blocks: int = 0,
                   parent_key=None, stage="A") -> str | None:
    """Reserve actual preparation work; hypothetical future designs reserve separately.

    The block-count, parent and stage arguments are accepted but impose no prerequisite.
    """
    from ..execution.tranches import _ph_usage, _budget_view, shared_goal_budget
    need_gpu, need_cpu = cfg["reservation"]["gpu_h"], cfg["reservation"]["cpu_core_h"]
    usage = _ph_usage(state)
    if shared_goal_budget(state.get("ph_limits")):
        if need_gpu > state["total_gpu_h"] - _budget_view(state)["real"] + 1e-10:
            return "campaign GPU budget cannot cover center preparation"
    if need_gpu > state["ph_limits"]["gpu_h"] - usage["gpu_h"] + 1e-10:
        return "pH GPU budget cannot cover center preparation"
    if need_cpu > state["ph_limits"]["cpu_core_h"] - usage["cpu_core_h"] + 1e-10:
        return "campaign CPU budget cannot cover center preparation"
    return None

# ---------------------------------------------------------------------------
# Controller service (one call per controller loop iteration)
# ---------------------------------------------------------------------------

def _launch(adapter, cfg, selection, revision) -> dict:
    from ..af2_observation import file_sha256
    from ..identity import atomic_json, digest, exclusive_lock
    from .encoding import request_fields as encoding_request_fields
    from .profiles import profile_digest, campaign_profile, request_fields
    parent, families, attempt = selection["parent"], selection["families"], selection["attempt"]
    profile = campaign_profile(getattr(adapter, "observation_profile", "canonical_af2_target_aligned"), adapter.config.get("proton"))
    identity = {"schema": JOB_SCHEMA, "parent_id": parent["registration_id"],
                "origin_parent_key": parent["origin_parent_key"], "families": families,
                "source_revision": revision, "solver_profile_sha256": profile_digest(profile),
                "runtime_manifest_sha256": cfg["runtime_manifest_sha256"], "attempt": attempt}
    job_id = digest(identity)
    directory = _jobs_root(adapter) / job_id
    request = {"mode": "prepare_centers", "runtime_manifest": cfg["runtime_manifest"],
               "runtime_manifest_sha256": cfg["runtime_manifest_sha256"],
               "parent_pdb": parent["frozen_parent"]["path"], "parent_sha256": parent["frozen_parent"]["sha256"],
               "parent_registration": parent["path"], "parent_registration_sha256": parent["sha256"],
               "binder_chain": parent["chain_map"]["binder_chain"],
               **request_fields(profile, parent["chain_map"]["target_chains"]),
               **encoding_request_fields(parent.get("encoding_context")),  # none for the design pose
               "cpu_threads": cfg["cpu_threads"], "families": families}
    job = {**identity, "job_id": job_id, "charge_id": f"center_preparation:{job_id}",
           "cpu_threads": cfg["cpu_threads"], "timeout_s": cfg["timeout_s"], "reservation": cfg["reservation"],
           "python": cfg["python"], "python_sha256": cfg["python_sha256"],
           "source_root": str(Path(__file__).resolve().parents[2]),
           "request_sha256": digest(request)}
    directory.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(_jobs_root(adapter) / ".lock"):
        if (directory / "job.json").exists():
            if json.loads((directory / "job.json").read_text()) != job:
                raise ValueError("Preparation job identity collision")
        else:
            atomic_json(directory / "request.json", request)
            atomic_json(directory / "job.json", job)
        if not (directory / "state.json").exists():
            atomic_json(directory / "state.json", {"status": "reserving", "reserved_at": time.time()})
    entry = {"dir": directory, "job": job, "state": json.loads((directory / "state.json").read_text())}
    if entry["state"]["status"] == "abandoned_unreserved":
        # Nothing was reserved for it (checked against the ledger when abandoned).
        _write_state(entry, status="reserving", reserved_at=time.time(), outcome=None)
    elif entry["state"]["status"] != "reserving":
        return {"job_id": job_id, "job_status": entry["state"]["status"]}
    try:
        _reserve(adapter.ledger, job, file_sha256(directory / "job.json"))
    except ValueError:
        _write_state(entry, status="abandoned_unreserved",
                     outcome={"class": "never_reserved", "prepared": [], "terminal_failures": [],
                              "terminal_failures_keyed": [], "registered": [], "transient": True})
        raise
    _write_state(entry, status="reserved", reserved_at=entry["state"].get("reserved_at", time.time()))
    from ..backends.process_management import worker_environment
    env = worker_environment({"PYTHONPATH": job["source_root"]})  # No credentials
    log = (directory / "wrapper.log").open("ab")
    try:
        proc = subprocess.Popen([sys.executable, "-m", "trex.proton.preparation", "--job", str(directory)],
                                cwd=job["source_root"], env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    finally:
        log.close()
    _PROCS[job_id] = proc
    _write_state(entry, status="running", launched_at=time.time(), process=_process_identity(proc.pid))
    return {"job_id": job_id, "job_status": "running", "parent_key": parent["origin_parent_key"],
            "families": families, "attempt": attempt}


def _matches(path: Path, sha: str) -> bool:
    from .cache import matches
    try:
        return matches(path, sha)
    except OSError:
        return False


def service(adapter, *, now: float | None = None) -> dict:
    """Advance the running preparation, or start the next one when allowed.

    Never raises for lane-level reasons: the returned status names why nothing
    started. The caller isolates unexpected exceptions from the core loop.
    """
    from ..execution.tranches import ReservationRejected
    from .registry import retire_unusable_plans, source_revision
    now = time.time() if now is None else now
    cfg = settings(adapter.config)
    jobs = _load_jobs(adapter)
    charges = adapter.ledger.read().get("ph_auxiliary_costs", {})
    settled = []
    for entry in jobs:
        if entry["state"]["status"] == "reserving":
            # Crash between the job record and the ledger commit: the ledger decides.
            if entry["job"]["charge_id"] in charges:
                _write_state(entry, status="reserved")
            else:
                _write_state(entry, status="abandoned_unreserved",
                             outcome={"class": "never_reserved", "prepared": [], "terminal_failures": [],
                                      "terminal_failures_keyed": [], "registered": [], "transient": True})
        if entry["state"]["status"] in {"reserved", "running"}:
            _advance(adapter, entry, now)
            if entry["state"]["status"] == "settled":
                settled.append(entry["job"]["job_id"])
    status = {"enabled": cfg["enabled"], "reason": cfg["reason"]}
    if settled:
        # One step per pass: the next projection shows the new plans before
        # anything else is prepared.
        return {**status, "status": "settled", "job_ids": settled}
    active = [e for e in jobs if e["state"]["status"] in {"reserved", "running"}]
    if active:
        return {**status, "status": "job_running", "job_id": active[0]["job"]["job_id"],
                "process_liveness": _observed_liveness(active[0])}
    if not cfg["enabled"]:
        return {**status, "status": "disabled"}
    reason = _lane_gate(adapter)
    if reason is None and not _matches(Path(cfg["runtime_manifest"]), cfg["runtime_manifest_sha256"]):
        reason = "center_preparation_runtime_manifest_changed"
    if reason is None and not _matches(Path(cfg["python"]), cfg["python_sha256"]):
        reason = "proton_python_changed"
    if reason:
        return {**status, "status": "blocked", "blocked_reason": reason}
    retired = [r["center_plan_id"] for r in retire_unusable_plans(adapter)]
    revision = source_revision()
    state = adapter.ledger.read()
    selection = _select(adapter, jobs, state, revision)
    if selection["parent"] is None:
        return {**status, "status": "idle", "idle_reason": "no_admitted_parent_needs_center_plans",
                "skipped": selection.get("skipped", []), "retired": retired}
    budget = _budget_reason(adapter, state, cfg)
    if budget:
        return {**status, "status": "blocked", "blocked_reason": budget,
                "parent_key": selection["parent"]["origin_parent_key"], "retired": retired}
    try:
        launched = _launch(adapter, cfg, selection, revision)
    except ReservationRejected as exc:
        return {**status, "status": "blocked", "blocked_reason": f"reservation_rejected: {exc}", "retired": retired}
    return {**status, "status": "launched", **launched, "skipped": selection["skipped"], "retired": retired}


def shutdown(adapter, *, deadline: float) -> dict:
    """Stop owned CPU preparation writers and settle before freezing the cutoff.

    An unverifiable process or failed settlement stays reserved, so cutoff reports
    unresolved work; a record from another node follows ``_liveness`` (exited). No new preparation or GPU work is admitted here.
    """
    errors = []
    for entry in _load_jobs(adapter):
        if entry["state"]["status"] not in {"reserving", "reserved", "running"}:
            continue
        job_id = entry["job"]["job_id"]
        proc = _PROCS.get(job_id)
        try:
            if entry["state"]["status"] == "reserving":
                if entry["job"]["charge_id"] not in adapter.ledger.read().get("ph_auxiliary_costs", {}):
                    _write_state(entry, status="abandoned_unreserved")
                    continue
                _write_state(entry, status="reserved")
            process = _recorded_process(entry)
            # Signal only our own handle or a verified identity: an unverifiable pid may be reused.
            def live():
                return (proc is not None and proc.poll() is None) or _liveness(process) == "running"
            if live():
                pid = proc.pid if proc is not None else process["pid"]
                try:
                    os.killpg(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                until = min(deadline, time.time() + KILL_GRACE_S)
                while time.time() < until and live():
                    time.sleep(min(.05, max(0., until - time.time())))
                if live():
                    os.killpg(pid, signal.SIGKILL)
                if proc is not None:
                    proc.wait(timeout=max(.1, min(2., deadline - time.time())))
            # Settle only a proven exit (our handle or the recorded identity).
            if not _exit_proven(proc, process):
                errors.append({"job_id": job_id, "reason": "process_liveness_unverified"
                               if _liveness(process) == "unknown" else "process_not_settled"})
                continue
            # No live owned writer remains. Recovery keeps the existing conservative
            # reserved-cap charge if the runner produced no measured receipt.
            _advance(adapter, entry, time.time() + LAUNCH_GRACE_S + 1)
        except (OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as exc:
            errors.append({"job_id": job_id, "reason": f"{type(exc).__name__}: {exc}"})
    return {"errors": errors}


def status_view(adapter) -> dict:
    """Compact, read-only view for the evidence context (no file writes)."""
    cfg = settings(adapter.config)
    jobs = []
    for entry in _load_jobs(adapter):
        outcome = entry["state"].get("outcome") or {}
        jobs.append({"job_id": entry["job"]["job_id"], "parent_key": entry["job"]["origin_parent_key"],
                     "families": entry["job"]["families"], "attempt": entry["job"]["attempt"],
                     "source_revision": entry["job"]["source_revision"], "status": entry["state"]["status"],
                     "outcome": outcome.get("class"),
                     "registered": [r["center_plan_id"] for r in outcome.get("registered", [])],
                     "terminal_failures": outcome.get("terminal_failures", []),
                     "charged": entry["state"].get("charged"),
                     **({"process_liveness": live} if (live := _observed_liveness(entry)) else {})})
    return {"enabled": cfg["enabled"], "reason": cfg["reason"],
            "decision": "proton.auto_prepare_stage_a (the configuration chooses automatic or requested preparation)",
            "stage_B_preparation": stage_b_mode(adapter.config),
            "jobs": jobs[-12:], "jobs_total": len(jobs),
            "meaning": ("Preparation freezes center plans only; the LLM chooses which prepared matched block to "
                        "launch. Experimental pH selectivity is unmeasured.")}


# ---------------------------------------------------------------------------
# Wrapper process (controller interpreter; the runner uses the Proton one)
# ---------------------------------------------------------------------------

def wrapper_main(directory: Path) -> int:
    from ..backends.process_management import isolated_subprocess_environment
    from ..identity import atomic_json
    job = json.loads((directory / "job.json").read_text())
    atomic_json(directory / "started.json", {"process": _process_identity(os.getpid()), "started_at": time.time()})
    env = isolated_subprocess_environment(Path(job["python"]).parent.parent)
    env.update(PYTHONPATH=job["source_root"], OMP_NUM_THREADS=str(job["cpu_threads"]), CUDA_VISIBLE_DEVICES="")
    timed_out, code, error = False, None, None
    def interrupted(signum, frame):
        raise InterruptedError("allocation_shutdown")
    signal.signal(signal.SIGTERM, interrupted)
    start = time.monotonic()
    try:
        with (directory / "runner.log").open("ab") as log:
            proc = subprocess.Popen([job["python"], "-m", "trex.proton.runner", "--request",
                                     str(directory / "request.json"), "--output", str(directory / "prepared")],
                                    cwd=job["source_root"], env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                code = proc.wait(timeout=job["timeout_s"])
            except (subprocess.TimeoutExpired, InterruptedError) as exc:
                timed_out = isinstance(exc, subprocess.TimeoutExpired)
                error = "allocation_shutdown" if not timed_out else None
                proc.kill()
                code = proc.wait()
    except OSError as exc:
        error = f"{type(exc).__name__}: {exc}"
    wall = time.monotonic() - start
    atomic_json(directory / "finished.json", {"return_code": code, "timed_out": timed_out, "wall_s": wall,
                                              "error": error, "finished_at": time.time()})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Native center preparation wrapper (controller-launched)")
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    return wrapper_main(args.job)


if __name__ == "__main__":
    sys.exit(main())

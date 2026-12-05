#!/usr/bin/env python3
"""Operator commands for a sequence-tranche ledger (never an LLM action).

  status                     barrier, evaluator health, queue, incompletes, overruns, wait state, pH reservation
  quarantine                 quarantine_and_continue for settled terminal incompletes; a queued
                             obligation that can never be claimed is closed (input_invalid) and quarantined
  release-ph                 return the unused pH reservation with a reason
  resolve-held               close a held *or running* L attempt once process absence is proven by fencing
  resolve-observation-held   close a held or running advisory observation attempt (same fencing)
  release-claimed            close a claimed generation launch whose process is proven absent
  stop-generation            stop new generation; admitted L still drains
  ack-overrun                acknowledge per-lease overruns; measured cost stays charged, new
                             generation is unblocked
  reset-canary               allow further evaluator canaries in the current outage

Fencing: a recorded process identity on this node and boot must not be alive
(pid + /proc start ticks); a different boot ID proves absence; a process on
another node needs explicit --remote-fence evidence (e.g. the ended Slurm job).

Every mutation writes an operator receipt under <archive>/operator_receipts/ and
passes its SHA256 to the ledger. The ledger flock makes this safe beside a live
controller; it still re-checks evaluator health and reservations itself.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trex.worker_process import view as worker_process_view  # noqa: E402
from trex.af2_observation import file_sha256  # noqa: E402
from trex.execution.tranches import PH_RELEASE_REASONS, TRANSIENT_FAILURES, TERMINAL_FAILURES, TrancheLedger  # noqa: E402
from trex.identity import atomic_json, digest  # noqa: E402
from trex.observations import ledger as observation_ledger  # noqa: E402
from trex.observations.ledger import records  # noqa: E402


def receipt(root: Path, command: str, body: dict) -> str:
    row = {"schema": "trex.tranche-operator-receipt.v1", "command": command, "body": body,
           "operator": os.environ.get("USER"), "host": socket.gethostname(), "time": time.time(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    directory = root / "operator_receipts"
    directory.mkdir(exist_ok=True)
    path = directory / f"{command}_{digest(row)[:16]}.json"
    atomic_json(path, row)
    return file_sha256(path)


def fenced_absent(process: dict | None, remote_fence: str | None) -> str:
    """Return the absence basis, or raise SystemExit when the process may still run."""
    if not process:
        return "no_process_identity_recorded (claim without an acknowledged process)"
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        boot = None
    if process.get("node") != socket.gethostname():
        if not remote_fence:
            raise SystemExit(f"Process {process} ran on another node; pass --remote-fence with the fencing evidence")
        return f"remote_fence: {remote_fence}"
    if boot is not None and process.get("boot_id") is not None and process.get("boot_id") != boot:
        return "node_rebooted_since_launch"
    try:
        fields = Path(f"/proc/{process['pid']}/stat").read_text().rsplit(")", 1)[1].split()
        alive = fields[0] != "Z" and int(fields[19]) == process.get("start_ticks")
    except (OSError, IndexError, ValueError, KeyError):
        alive = False
    if alive:
        raise SystemExit(f"Process {process} is still alive; stop it before resolving")
    return "same_node_proc_absent"


# The operator's basis for releasing a *claimed* launch, checked against the archive's
# started dispatch records. A claimed launch was dispatched, so neither value is a never-started
# basis (tranches.NEVER_STARTED_ABSENCE): a release never frees a paired comparison group.
CLAIMED_RELEASE_ABSENCE = {
    "no_started_dispatch_record": "the archive records no started worker for this launch",
    "started_worker_fenced": "every started worker of this launch is proven absent by fencing",
}


def started_dispatches(root: Path, batch_id: str) -> list:
    from trex.archive import Archive
    from trex.schemas import DispatchRecord
    return [record for record in Archive(root).iter_records(DispatchRecord)
            if record.candidate_id == batch_id and record.status == "started"]


def fenced_dispatch_absent(record, remote_fence: str | None) -> str:
    """Fencing for a started generation worker (its DispatchRecord identity has no boot ID)."""
    identity = worker_process_view(record)
    if identity["pid"] is None or identity["start_ticks"] is None or not identity["host"]:
        if not remote_fence:
            raise SystemExit(f"Started dispatch {record.dispatch_id} has no recorded process identity; "
                             "pass --remote-fence with the fencing evidence")
        return f"remote_fence: {remote_fence}"
    return fenced_absent({"pid": identity["pid"], "start_ticks": identity["start_ticks"],
                          "node": identity["host"], "boot_id": None}, remote_fence)


def status(ledger: TrancheLedger) -> dict:
    state = ledger.read()
    summary = ledger.summary()
    return {"revision": state["revision"], "barrier": summary["barrier"], "evaluator": summary["evaluator"],
            "evaluation_queue": summary["evaluation_queue"],
            "incomplete": {oid: {k: o.get(k) for k in ("failure_class", "failure_reason", "quarantined", "terminal_basis")}
                           for oid, o in state["obligations"].items() if o["status"] == "incomplete"},
            "held": [oid for oid, o in state["obligations"].items() if o["status"] == "held"],
            "running": [oid for oid, o in state["obligations"].items() if o["status"] == "running"],
            "claimed_generation": [b for b, x in state["batches"].items()
                                   if x["dispatch_state"] == "claimed" and not x["batch_sealed"]],
            "lease_overruns": summary["lease_overruns"],
            "observations_held_or_running": {oid: o["status"] for oid, o in records(state).items()
                                             if o["status"] in {"held", "running"}},
            "wait_state": (json.loads((ledger.root / "tranche_wait_state.json").read_text())
                           if (ledger.root / "tranche_wait_state.json").exists() else None),
            "ph_reservation_release": state.get("ph_reservation_release"),
            "generation_stopped": bool(state.get("scientific_stop_requested"))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive-root", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    q = sub.add_parser("quarantine")
    q.add_argument("--obligation-id", action="append", default=[])
    q.add_argument("--all-incomplete", action="store_true")
    q.add_argument("--reason", required=True)
    r = sub.add_parser("release-ph")
    r.add_argument("--reason", required=True, choices=sorted(PH_RELEASE_REASONS))
    r.add_argument("--note", required=True)
    h = sub.add_parser("resolve-held")
    h.add_argument("--obligation-id", required=True)
    h.add_argument("--charged-gpu-h", type=float, required=True, help="measured or worst-case attempt cost")
    h.add_argument("--failure-class", required=True, choices=sorted(TRANSIENT_FAILURES | TERMINAL_FAILURES))
    h.add_argument("--process-absence", required=True, help="basis proving no process is still running")
    h.add_argument("--remote-fence", help="fencing evidence for a process recorded on another node")
    o = sub.add_parser("resolve-observation-held")
    o.add_argument("--observation-id", required=True)
    o.add_argument("--charged-gpu-h", type=float, required=True, help="measured or worst-case attempt cost")
    o.add_argument("--failure-class", required=True, choices=sorted(TRANSIENT_FAILURES | TERMINAL_FAILURES))
    o.add_argument("--process-absence", required=True, help="basis proving no process is still running")
    o.add_argument("--remote-fence", help="fencing evidence for a process recorded on another node")
    a = sub.add_parser("ack-overrun", help="acknowledge per-lease overruns (resource_violation)")
    a.add_argument("--key", action="append", default=[])
    a.add_argument("--all", action="store_true")
    a.add_argument("--note", required=True)
    k = sub.add_parser("reset-canary")
    k.add_argument("--extra", type=int, default=1)
    k.add_argument("--note", required=True)
    c = sub.add_parser("release-claimed")
    c.add_argument("--batch-id", required=True)
    charge = c.add_mutually_exclusive_group(required=True)
    charge.add_argument("--charged-gpu-h", type=float, help="measured or worst-case native GPU-hours (GPU launch)")
    charge.add_argument("--charged-cpu-core-h", type=float,
                        help="measured or worst-case allocated CPU core-hours (CPU launch)")
    c.add_argument("--process-absence", required=True, choices=sorted(CLAIMED_RELEASE_ABSENCE),
                   help="; ".join(f"{k}: {v}" for k, v in sorted(CLAIMED_RELEASE_ABSENCE.items())))
    c.add_argument("--remote-fence", help="fencing evidence for a worker recorded on another node")
    g = sub.add_parser("stop-generation")
    g.add_argument("--note", required=True, help="why generation stops (e.g. end of the campaign before export)")
    args = parser.parse_args(argv)
    root = args.archive_root.resolve()
    if not (root / "sequence_tranches.json").is_file():
        raise SystemExit(f"No tranche ledger under {root}")
    ledger = TrancheLedger(root)
    if args.command == "status":
        print(json.dumps(status(ledger), indent=2, sort_keys=True))
        return 0
    state = ledger.read()
    if args.command == "quarantine":
        oids = sorted(args.obligation_id or [oid for oid, o in state["obligations"].items()
                                             if args.all_incomplete and o["status"] == "incomplete" and not o["quarantined"]])
        if not oids:
            raise SystemExit("No obligations selected")
        evidence = receipt(root, "quarantine", {"obligation_ids": oids, "reason": args.reason,
            "failures": {oid: state["obligations"][oid].get("failure_reason") for oid in oids}})
        ledger.quarantine_and_continue(request_id=f"operator_quarantine:{evidence}", obligation_ids=oids,
                                       evidence_sha256=evidence, mode="operator")
    elif args.command == "release-ph":
        evidence = receipt(root, "release_ph", {"reason": args.reason, "note": args.note})
        ledger.release_ph_reservation(request_id=f"operator_ph_release:{evidence}", reason=args.reason,
                                      evidence_sha256=evidence)
    elif args.command == "resolve-held":
        obs = state["obligations"][args.obligation_id]
        if obs["status"] not in {"held", "running"}:
            raise SystemExit("Only a held or running attempt can be resolved here")
        attempt = obs["attempts"][-1]
        fence = fenced_absent(attempt.get("process"), args.remote_fence)
        token = attempt["token"]
        evidence = receipt(root, "resolve_held", {"obligation_id": args.obligation_id, "token": token,
            "status": obs["status"], "charged_gpu_h": args.charged_gpu_h, "failure_class": args.failure_class,
            "process_absence": args.process_absence, "fencing": fence})
        ledger.finish_evaluation(args.obligation_id, token=token, cumulative_gpu_h=args.charged_gpu_h,
                                 failure_reason=f"operator_resolved_{obs['status']}:{evidence}",
                                 failure_class=args.failure_class)
    elif args.command == "resolve-observation-held":
        record = records(state).get(args.observation_id)
        if record is None or record["status"] not in {"held", "running"} or not record["attempts"]:
            raise SystemExit("Only a held or running observation attempt can be resolved here")
        attempt = record["attempts"][-1]
        fence = fenced_absent(attempt.get("process"), args.remote_fence)
        evidence = receipt(root, "resolve_observation_held", {"observation_id": args.observation_id,
            "token": attempt["token"], "status": record["status"], "charged_gpu_h": args.charged_gpu_h,
            "failure_class": args.failure_class, "process_absence": args.process_absence, "fencing": fence})
        observation_ledger.finish(ledger, args.observation_id, token=attempt["token"],
                                  cumulative_gpu_h=args.charged_gpu_h,
                                  failure_reason=f"operator_resolved_{record['status']}:{evidence}",
                                  failure_class=args.failure_class)
    elif args.command == "ack-overrun":
        pending = sorted(k for k, v in (state.get("lease_overruns") or {}).items() if not v.get("acknowledged"))
        keys = sorted(set(args.key)) or (pending if args.all else [])
        if not keys:
            raise SystemExit("No overrun selected (--key or --all)")
        evidence = receipt(root, "ack_overrun", {"keys": keys, "note": args.note,
            "overruns": {k: state["lease_overruns"].get(k) for k in keys}})
        ledger.acknowledge_overrun(keys=keys, evidence_sha256=evidence, request_id=f"operator_ack_overrun:{evidence}")
    elif args.command == "reset-canary":
        evidence = receipt(root, "reset_canary", {"extra": args.extra, "note": args.note,
            "evaluator_degraded": state.get("evaluator_degraded")})
        ledger.reset_canary_allowance(evidence_sha256=evidence, request_id=f"operator_reset_canary:{evidence}",
                                      extra=args.extra)
    elif args.command == "release-claimed":
        # Only an unsealed claimed launch; a started worker must be fenced; the basis is an
        # enum checked against the archive; charge and release are one ledger mutation.
        batch = state["batches"].get(args.batch_id)
        if batch is None or batch["dispatch_state"] != "claimed" or batch["batch_sealed"]:
            raise SystemExit("Only an unsealed claimed generation launch can be released here (state: "
                             f"{'unknown batch' if batch is None else batch['dispatch_state']})")
        started = started_dispatches(root, args.batch_id)
        expected = "started_worker_fenced" if started else "no_started_dispatch_record"
        if args.process_absence != expected:
            raise SystemExit(f"{len(started)} started dispatch record(s) exist for {args.batch_id}; "
                             f"the process-absence basis is {expected}")
        fencing = {record.dispatch_id: fenced_dispatch_absent(record, args.remote_fence) for record in started}
        cpu = batch.get("native_resource") == "cpu"
        if cpu != (args.charged_cpu_core_h is not None):
            raise SystemExit("CPU launches require --charged-cpu-core-h; GPU launches require --charged-gpu-h")
        gpu_h = 0. if cpu else args.charged_gpu_h
        cpu_h = (args.charged_cpu_core_h if cpu else
                 gpu_h * batch["native_cpu_threads"] if "native_cpu_threads" in batch else None)
        evidence = receipt(root, "release_claimed", {"batch_id": args.batch_id, "token": batch["dispatch_token"],
            "native_resource": "cpu" if cpu else "gpu", "charged_gpu_h": gpu_h,
            **({"charged_cpu_core_h": cpu_h} if cpu_h is not None else {}),
            "process_absence": args.process_absence, "fencing": fencing})
        ledger.release_unstarted(args.batch_id, token=batch["dispatch_token"], reason=f"operator_release:{evidence}",
                                 process_absence=args.process_absence, cumulative_gpu_h=gpu_h,
                                 cumulative_cpu_core_h=cpu_h)
    elif args.command == "stop-generation":
        if state.get("scientific_stop_requested"):
            print("[tranche_operator] generation already stopped; admitted L drain unaffected", flush=True)
        else:
            evidence = receipt(root, "stop_generation", {"note": args.note,
                "reserved_unstarted": sorted(b for b, x in state["batches"].items() if x["dispatch_state"] == "reserved")})
            ledger.stop_generation(request_id=f"operator_stop_generation:{evidence}", evidence_sha256=evidence)
    print(json.dumps(status(ledger), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

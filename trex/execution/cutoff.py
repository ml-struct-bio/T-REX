"""Campaign terminal cutoff and resumable allocation interruption."""
from collections import Counter
import json
from pathlib import Path
import time

from ..identity import digest
from .tranches import atomic_json

POLICY = "allocation_cutoff"
FILE = "campaign_cutoff.json"
SCHEMA = "trex.campaign-cutoff.v1"
# Mutable scientific inputs of readout/export. Native artifact hashes are checked
# by their existing readers, not replaced by this file-level cutoff.
INPUTS = ("archive_identity.json", "result_records.jsonl", "action_candidates.jsonl",
          "sequence_tranches.json", "controller_checkpoint.json", "run_provenance.json",
          "tranche_controller_config.json", "operator_interruptions.json", "../target_constraint.json",
          "../controller_config.json", "../runtime_executables.json")


def enabled(config):
    return config.get("completion_policy") == POLICY


def inputs(root):
    """Content hashes of the inputs; the ledger's is the digest of its committed state (snapshot +
    journal), which equals the file's own SHA256 for a snapshot-only ledger."""
    from ..af2_observation import file_sha256
    from .tranches import load_state
    root = Path(root)
    return {name: (digest(load_state(root)) if name == "sequence_tranches.json" else file_sha256(root / name))
            if (root / name).is_file() else None for name in INPUTS}


def drained(adapter, state=None, unresolved_decision=None):
    """Whether all admitted work and decision writers have settled."""
    if unresolved_decision is not None:
        return False
    state = adapter.ledger._read_view() if state is None else state
    if any(not batch["batch_sealed"] or batch["dispatch_state"] == "claimed"
           for batch in state["batches"].values()):
        return False
    from .tranches import TrancheLedger, drain_complete
    if not drain_complete(TrancheLedger._barrier(state)):
        return False
    from ..observations.ledger import records
    if any(record["status"] not in {"complete", "incomplete"}
           for record in records(state).values()):
        return False
    # Measured auxiliary charges carry no status; reservations do.
    if any(record.get("status") not in {None, "charged"}
           for record in state.get("ph_auxiliary_costs", {}).values()):
        return False
    if any(record["status"] not in {"succeeded", "failed"}
           for record in state.get("evaluator_canaries", {}).values()):
        return False
    return not adapter.calibration_outstanding(state)


def pause(adapter, *, deadline, reason, unresolved_decision=None):
    """End this allocation without cancelling the campaign's pending work."""
    from . import allocation_accounting
    allocation = allocation_accounting.pause(adapter, reason=reason)
    return {
        "status": "paused", "archive_id": adapter.origin,
        "deadline": deadline, "reason": reason,
        "unresolved_decision": unresolved_decision,
        "allocation_accounting": allocation,
        "ledger_summary": adapter.ledger.summary(),
        "meaning": "Resumable allocation interruption; pending work and campaign budget remain.",
    }


def finish(adapter, *, deadline, reason, budget_exhausted=False, unresolved_decision=None):
    """Choose terminal completion or pause from existing campaign authority."""
    state = adapter.ledger.read()
    if state.get("allocation_closed_at") is not None:
        return read(adapter.archive.root)
    if "allocation_accounting" not in state:
        # A ledger without allocation accounting never authorized continuation across allocations.
        return close(adapter, deadline=deadline, reason=reason,
                     unresolved_decision=unresolved_decision)
    terminal = budget_exhausted
    finite_intent = adapter.config.get("mode") == "fixed_qualification" and bool(state["batches"])
    if not terminal and (state.get("scientific_stop_requested") or finite_intent):
        terminal = drained(adapter, state, unresolved_decision)
    if terminal:
        return close(adapter, deadline=deadline, reason=reason,
                     unresolved_decision=unresolved_decision)
    return pause(adapter, deadline=deadline, reason=reason,
                 unresolved_decision=unresolved_decision)


def close(adapter, *, deadline, reason, unresolved_decision=None):
    """After writers settle: cancel unstarted generation; retain true pending work."""
    now = time.time()
    def finish(state):
        if state.get("allocation_closed_at") is None:
            adapter.ledger._campaign_stop(state, request_id="allocation_cutoff", evidence_sha256=digest(
                {"deadline": deadline, "reason": reason}))
            state.update(allocation_closed_at=now, allocation_close_reason=reason)
    adapter.ledger._mutate("allocation_closed", {"deadline": deadline, "reason": reason}, finish)
    state = adapter.ledger.read()
    from ..observations.ledger import records
    observations = records(state)
    active = {"batches": [k for k, b in state["batches"].items() if b["dispatch_state"] == "claimed"],
              "canonical": [k for k, o in state["obligations"].items() if o["status"] in {"running", "held"}],
              "observations": [k for k, o in observations.items() if o["status"] in {"running", "held"}],
              "auxiliary": [k for k, o in state.get("ph_auxiliary_costs", {}).items() if o.get("status") == "reserved"],
              "canaries": [k for k, o in state.get("evaluator_canaries", {}).items()
                           if o["status"] in {"running", "held"}]}
    receipt = {"schema": SCHEMA, "status": ("unresolved_workers" if any(active.values()) else
                          "unresolved_decision" if unresolved_decision is not None else "closed"),
               "archive_id": adapter.origin, "deadline": deadline, "closed_at": state["allocation_closed_at"],
               "reason": reason, "unresolved_workers": active, "unresolved_decision": unresolved_decision,
               "canonical_statuses": dict(Counter(o["status"] for o in state["obligations"].values())),
               "observation_statuses": dict(Counter(o["status"] for o in observations.values())),
               "ledger_summary": adapter.ledger.summary(), "inputs": inputs(adapter.archive.root),
               "meaning": "Operational cutoff, not drained or all measurements complete. Pending work is unmeasured; no extra GPU allocation."}
    receipt["sha256"] = digest(receipt)
    atomic_json(adapter.archive.root / FILE, receipt)
    return receipt


def read(root):
    """Validate the recorded cutoff against current inputs; never silently refresh it."""
    root = Path(root)
    try:
        value = json.loads((root / FILE).read_text())
        body = {k: v for k, v in value.items() if k != "sha256"}
        if value.get("schema") != SCHEMA or value.get("sha256") != digest(body):
            return {"status": "invalid_cutoff"}
        if value.get("inputs") != inputs(root):
            return {"status": "inputs_changed_after_cutoff", "recorded": value}
        return value
    except (OSError, ValueError, TypeError) as exc:
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}

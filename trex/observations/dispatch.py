"""Materialize queued advisory observations as worker candidates (durable outbox replay).

Candidate IDs are deterministic (``tranche_obs_<id>_a<attempt>``); a controller
restart rebuilds the same candidate/launch rows, never a duplicate observation.
The candidate carries only the compact frozen payload the adapter re-hashes.
"""
from __future__ import annotations

from ..identity import RecordRef
from ..schemas import ActionCandidate
from . import ledger as observation_ledger

PREFIX = "tranche_obs_"
PAYLOAD_KEYS = ("path", "file_sha256", "reference_path", "reference_sha256", "target_chains", "binder_chain",
                # Campaign chain -> positional R input label map.
                "chain_labels", "target_panel",
                "axes_profile", "sequence_input", "sample_seeds", "sample_models", "r_evaluator", "predictor_runtime",
                # Advisory evaluator-seed repeats of the tau calibration panel (and the model of the
                # member's canonical L under the drawing rule).
                "evaluator_seed", "af2_model")


def candidate_id(observation_id: str, attempt: int) -> str:
    return f"{PREFIX}{observation_id}_a{attempt}"


def payload(record: dict, attempt: int) -> dict:
    frozen = record["frozen_input"]
    out = {k: frozen[k] for k in PAYLOAD_KEYS if k in frozen}
    # The predictor runtime is stored once, in the request identity; some records also keep
    # an identical copy in the frozen input.
    runtime = ((record.get("request_identity") or {}).get("extra") or {}).get("predictor_runtime")
    if runtime is not None and "predictor_runtime" not in out:
        out["predictor_runtime"] = runtime
    return {"observation_id": record["observation_id"], "attempt": attempt, "kind": record["kind"],
            "protocol_id": record["protocol_id"], "protocol_spec_sha256": record["protocol_spec_sha256"],
            "frozen": out}


def _hypothesis_sources(record):
    refs = {}
    for request in record["requests"]:
        source = request.get("hypothesis_ref")
        if source is None:
            if request.get("hypothesis_id"):
                raise ValueError("Observation request requires an exact hypothesis_ref")
            continue
        ref = RecordRef.from_json(source)
        if ref.kind != "hypothesis" or (request.get("hypothesis_id") and request["hypothesis_id"] != ref.local_id):
            raise ValueError("Observation hypothesis source differs from its admitted request")
        refs[(ref.archive_id, ref.local_id, ref.row_sha256)] = ref
    return [refs[key] for key in sorted(refs)]


def candidates(state) -> list[ActionCandidate]:
    out = []
    for oid, record in sorted(observation_ledger.records(state).items()):
        if record["status"] != "queued" or record["execution_family"] is None:
            continue
        attempt = len(record["attempts"]) + 1
        out.append(ActionCandidate(candidate_id=candidate_id(oid, attempt),
            hypothesis_refs=_hypothesis_sources(record),
            parent_result_id=record["frozen_input"]["source_ref"]["local_id"],
            method_family=record["execution_family"], config_delta=payload(record, attempt)))
    return out


def check_candidate(state, candidate) -> dict:
    """The candidate must be the next attempt of a queued record with an unchanged payload."""
    oid = candidate.config_delta["observation_id"]
    record = observation_ledger.records(state).get(oid)
    if record is None or record["execution_family"] != candidate.method_family:
        raise ValueError("Observation candidate has no matching ledger record")
    attempt = len(record["attempts"]) + (1 if record["status"] == "queued" else 0)
    if candidate.config_delta.get("attempt") != attempt:
        raise ValueError("Observation candidate belongs to a different attempt")
    if candidate.config_delta != payload(record, attempt):
        raise ValueError("Observation candidate payload differs from its frozen ledger record")
    return record

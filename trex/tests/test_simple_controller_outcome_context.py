from copy import deepcopy
from dataclasses import replace

from trex.decision_memory import outcome_contexts
from trex.decision_context import batch_conditions, compact_episode, compact_group, group_stub, row_stub
from trex.identity import RecordRef, digest

ORIGIN = "11111111-1111-4111-8111-111111111111"


def fixture():
    input_ref = RecordRef(ORIGIN, "result", "parent", "a" * 64).to_dict()
    action = {"action": "evaluate_more", "request_id": "outer", "reason": "Test the species question. If the mouse observation is unfavorable, reconsider spending on this backbone.", "reason_refs": [input_ref],
              "subject_ref": {"archive_id": ORIGIN, "kind": "batch", "local_id": "batch"},
              "observation_requests": [{"request_id": "inner", "input_ref": input_ref,
                                        "kind": 'mouse_refold', "protocol_id": "mouse_af2_refold"}]}
    decision = {"snapshot_id": "prior", "actions": [action], "approved_candidate_ids": []}
    row = {"decision_id": "old-control", "source_decision": decision}
    ref = RecordRef(ORIGIN, "receipt", "episode:old-control", digest(row))
    state = {"advisory_observations": {"key": {"observation_id": "obs", "kind": 'mouse_refold',
             "protocol_id": "mouse_af2_refold", "requests": [{"request_id": "inner", "input_ref": deepcopy(input_ref),
                                                        "decision_id": "old-control"}]}}}
    return state, [(ref, row)]


def test_exact_request_links_old_public_conditions_not_latest_decision():
    state, sources = fixture()
    original = deepcopy((state, sources))
    batches, observations = outcome_contexts(state, sources)
    item = observations["obs"][0]
    assert batches == {}
    assert item["reason"] == sources[0][1]["source_decision"]["actions"][0]["reason"]
    assert item["detail_ref"] == sources[0][0].to_dict()
    assert item["source_snapshot_id"] == "prior"
    assert (state, sources) == original
    # Same local ID under a different revision is not the requested observation.
    state["advisory_observations"]["key"]["requests"][0]["input_ref"]["row_sha256"] = "b" * 64
    assert outcome_contexts(state, sources)[1]["obs"] == []


def test_protocol_mismatch_or_ambiguous_request_never_guesses():
    state, sources = fixture()
    state["advisory_observations"]["key"]["protocol_id"] = "other"
    assert outcome_contexts(state, sources)[1]["obs"] == []
    state, sources = fixture()
    sources[0][1]["source_decision"]["actions"] *= 2
    assert outcome_contexts(state, sources)[1]["obs"] == []


def test_only_approved_launch_has_batch_conditions_and_views_preserve_them():
    state, sources = fixture()
    decision = sources[0][1]["source_decision"]
    action = decision["actions"][0]
    action.update(action="continue", subject_ref={"kind": "candidate", "local_id": "batch"})
    assert outcome_contexts(state, sources)[0] == {}
    decision["approved_candidate_ids"] = ["batch"]
    conditions = outcome_contexts(state, sources)[0]["batch"]
    row = {"ref": RecordRef(ORIGIN, "result", "new", "b" * 64).to_dict(), "batch_id": "batch",
           "family": "proteinmpnn_redesign", "metrics": {}, "bins": {},
           "requested_interpretation": conditions}
    # Rows cite their batch; the conditions travel once per batch (batch_conditions).
    assert "requested_interpretation" not in row_stub(row) and row_stub(row)["batch_id"] == "batch"
    assert batch_conditions([row_stub(row)], {"batch": conditions}) == {"batch": conditions}
    group = {"comparison_group_id": "group", "requested_interpretation": conditions}
    assert group_stub(compact_group(group, []))["requested_interpretation"] == conditions

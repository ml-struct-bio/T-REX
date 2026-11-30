"""Current protocol/kind identities preserve frozen requests and actual ledger work."""
from trex.tests.fixtures.goal_patch import patch_configured
from copy import deepcopy
from types import SimpleNamespace

import pytest

from trex.execution.control_actions import apply_actions, semantic_action
from trex.identity import digest
from trex.observations import protocols, requests
from trex.observations import ledger as observation_ledger
from trex.observations.identity import request_identity, request_key
from trex.tests.fixtures.observations_keys_and_chain_labels import TARGET_PROFILE, EVALUATOR
from trex.tests.fixtures.observations_request_lifecycle import (
    obs, campaign, bridge, admit, item, ref_of, reproject, request, qualify, R_ID,
)  # noqa: F401 - imported fixture dependencies

CURRENT_PROTOCOLS = sorted(protocols.bundle()["protocols"])


@pytest.mark.parametrize("protocol_id", CURRENT_PROTOCOLS)
def test_current_spec_keeps_exact_frozen_body_and_spec_hash(protocol_id):
    before = deepcopy(protocols.bundle())
    expected = digest({"protocol_id": protocol_id, "spec": before["protocols"][protocol_id]})
    assert protocols.spec(protocol_id) == before["protocols"][protocol_id]
    assert protocols.spec_sha256(protocol_id) == expected
    assert protocols.bundle() == before


def test_current_configured_protocol_is_private_without_rewriting_source(monkeypatch):
    from trex import campaign_objective
    patch_configured(monkeypatch, lambda *a: {"secondary_goals": [{
        "id": "ortholog", "description": "Compare the ortholog.", "tools": ["mouse_af2_refold"]}]})
    source = {"campaign": {"observation_protocols": {
        "mouse_af2_refold": {"kind": "mouse_refold", "attempt_cap_s": 100}}}}
    raw = deepcopy(source)
    result = protocols.configured(SimpleNamespace(config=source))
    assert result == {"mouse_af2_refold": {"kind": "mouse_refold", "attempt_cap_s": 100}}
    assert source == raw
    result["mouse_af2_refold"]["attempt_cap_s"] = 200
    assert source == raw


def test_canonical_entry_accepts_public_profile_and_kind_without_new_contract():
    adapter = SimpleNamespace(config={}, observation_profile="canonical_af2_binder_aligned")
    row = protocols.entry(adapter, "canonical_af2_binder_aligned", {"kind": "af2_refold", "qualified": True, "executable": True})
    assert row["kind"] == "af2_refold" and row["registered"] is True
    assert row["executable"] is True and row.get("unavailable_reason") is None


@pytest.mark.parametrize("protocol_id", CURRENT_PROTOCOLS)
def test_request_builder_preserves_exact_current_identity_and_raw_digest(protocol_id):
    kind = protocols.spec(protocol_id)["kind"]
    common = {"protocol_spec_sha256": protocols.spec_sha256(protocol_id), "molecule_key": digest("molecule"),
        "target": {**TARGET_PROFILE, "labels": {"L": "R"}},
        "input_pose": {"pose_sha256": digest("pose"), "atom_map_sha256": digest("map")},
        "metric_reference": {"pose_sha256": digest("reference"), "atom_map_sha256": digest("ref-map")},
        "evaluator": {**EVALUATOR, "official_model": "protenix-v2"},
        "seeds": [0], "preparation": "fixture"}
    raw = deepcopy(common)
    original = request_identity(kind=kind, protocol_id=protocol_id, **common)
    repeated = request_identity(kind=kind, protocol_id=protocol_id, **deepcopy(common))
    assert repeated == original
    assert original["kind"] == kind and original["protocol_id"] == protocol_id
    assert request_key(repeated) == request_key(original) == digest(original)
    assert common == raw


@pytest.mark.parametrize("protocol_id", CURRENT_PROTOCOLS)
def test_request_copy_preserves_current_protocol_and_exact_ref(protocol_id):
    source = {"request_id": "o", "kind": "complex_prediction", "protocol_id": protocol_id,
              "input_ref": {"archive_id": "L", "kind": "result", "local_id": "R", "row_sha256": "hash"}}
    raw = deepcopy(source)
    normalized = requests.normalize_item(source)
    assert normalized["kind"] == "complex_prediction" and normalized["protocol_id"] == protocol_id
    assert normalized["input_ref"] == raw["input_ref"] and source == raw
    assert requests._alias(source) == requests._alias(normalized)


def test_public_canonical_kind_cannot_be_misclassified_as_advisory():
    action = {"observation_requests": [{"kind": "af2_refold"}]}
    assert requests.advisory_only(action) is False
    assert requests.advisory_only({"observation_requests": [{"kind": "complex_prediction"}]}) is True


@pytest.mark.parametrize("public_first", [False, True])
def test_equivalent_current_requests_reuse_one_actual_observation_and_exact_action_replay(obs, public_first):
    adapter, evidence = obs
    old = item(ref_of(evidence), pid=R_ID, kind="complex_prediction")
    friendly = {**deepcopy(old), "kind": "complex_prediction",
                "protocol_id": (R_ID)}
    first_item, second_item = (friendly, old) if public_first else (old, friendly)
    first_action = request(evidence, [first_item], "first-alias-request")
    same_action = request(evidence, [second_item], "first-alias-request")
    assert semantic_action(first_action, adapter.config) == semantic_action(same_action, adapter.config)
    frozen_context = deepcopy(evidence.task_context)
    source_digest = digest(evidence.task_context)
    one = apply_actions(adapter, evidence.task_context, [first_action], [], decision_id="alias-d1")
    first = one.responses["first-alias-request"]["observation_requests"][0]
    assert first["created"] and not first["reused"]
    stored = deepcopy(observation_ledger.records(adapter.ledger.read())[first["observation_id"]]["request_identity"])
    assert stored["protocol_id"] == R_ID and stored["kind"] == "complex_prediction"
    assert digest(evidence.task_context) == source_digest
    assert evidence.task_context == frozen_context
    replay = apply_actions(adapter, evidence.task_context, [same_action], [], decision_id="alias-replay")
    assert replay.responses["first-alias-request"]["observation_requests"][0]["observation_id"] == first["observation_id"]
    evidence = reproject(adapter, evidence)
    second_item = {**second_item, "input_ref": ref_of(evidence), "request_id": "second-item"}
    second = admit(adapter, evidence, [second_item], "second-alias-request", "alias-d2")["observation_requests"][0]
    assert second["reused"] and not second["created"] and second["reserved_gpu_h"] == 0
    assert second["observation_id"] == first["observation_id"]
    records = observation_ledger.records(adapter.ledger.read())
    assert len(records) == 1
    assert records[first["observation_id"]]["request_identity"] == stored
    assert records[first["observation_id"]]["request_key"] == digest(stored)


def test_current_source_drift_invalidates_required_receipt_without_changing_optional_mode(tmp_path, monkeypatch):
    from trex.qualification import policy
    pid = "proton_energy_decomposition"
    assert "trex/observations/protocols.py" in protocols.DEFAULT_SOURCES[pid]
    source_root, frozen_root = protocols.REPOSITORY_ROOT, tmp_path / "frozen-source"
    for relative in protocols.DEFAULT_SOURCES[pid]:
        target = frozen_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source_root / relative).read_bytes())
    monkeypatch.setattr(protocols, "REPOSITORY_ROOT", frozen_root)
    monkeypatch.setattr(policy, "required", lambda config=None: True)
    adapter = SimpleNamespace(config={}, target_profile=TARGET_PROFILE, evaluator=EVALUATOR)
    config = qualify(adapter, tmp_path, pid)
    original = protocols.entry(adapter, "proton_energy_decomposition", config)
    assert original["qualified"] is True and original["executable"] is True
    names = frozen_root / "trex/observations/protocols.py"
    names.write_text(names.read_text() + "\n# changed current protocol source fixture\n")
    drifted = protocols.entry(adapter, "proton_energy_decomposition", config)
    assert drifted["qualified"] is False and drifted["executable"] is False
    assert "source differs from qualification" in drifted["unavailable_reason"]
    monkeypatch.setattr(policy, "required", lambda config=None: False)
    optional = protocols.entry(adapter, "proton_energy_decomposition", config)
    assert optional["qualification_status"] == "not_requested"
    assert optional["qualified"] is False and optional["executable"] is True


def test_request_schema_points_to_the_protocol_table_actually_published():
    import re
    pass
    published = deepcopy({"observation_protocols": {
        "mouse_af2_refold": {"kind": 'mouse_refold', "executable": False}}})
    declaration = requests.ITEM_SCHEMA["fields"]["protocol_id"]
    path = re.search(r"task_context\.([a-z_]+)", declaration)
    assert path is not None and path.group(1) in published
    assert "mouse_af2_refold" in published[path.group(1)]

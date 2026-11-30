"""Minimal output contract across proposal, Build, approval and readers."""
import copy
import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from trex import campaign_contract, planner, supervisor
from trex.archive import Archive
from trex.llm.base import LLMResponse
from trex.schemas import HypothesisCard, to_jsonable
from trex.tests.fixtures.decision_views import decision_reason
from trex.tests.fixtures.campaign_control import bridge, campaign, card, action


def test_minimal_output_preserves_execution_and_reason(campaign, monkeypatch):
    adapter, evidence = campaign
    proposal = card(evidence)
    assert "mode_affinity" not in proposal
    obj = {"abstain": False, "confidence": .7, "cards": [proposal], "rationale": ""}
    assert planner._validate_schema(obj, allowed_evidence_refs={"evidence"}) == (True, "")
    hypothesis = planner._materialize_cards(obj, target_id=evidence.target_id, tick_id=1)[0]
    assert not hasattr(hypothesis, "mode_affinity")
    assert "mode_affinity" not in to_jsonable(hypothesis)
    adapter.archive.append(hypothesis)
    assert list(Archive(adapter.archive.root).iter_records(HypothesisCard))[-1] == hypothesis
    candidate = campaign_contract.build_candidates([hypothesis], evidence)[0]
    assert not hasattr(candidate, "estimated_cost_class")
    decision = {"candidate_id": candidate.candidate_id, "mode": "explore", "global_rank": 1,
                "evidence_refs": ["evidence"],
                "reasoning_trace": "Parent pose exists; retention remains unmeasured. Measure canonical L for this redesign."}
    approval = action(evidence, candidate)
    approval["resource_increment"]["next_review_after_s"] = 2.5
    raw = json.dumps({"abstain": False, "confidence": .7, "candidate_decisions": [decision],
                      "actions": [approval], "rationale": ""})
    client = Mock()
    client.chat.return_value = LLMResponse(text=raw, usage={"resolved_model_status": "verified"})
    monkeypatch.setattr(supervisor, "create_client", lambda *a, **kw: client)
    out = supervisor.call_supervisor(evidence, [hypothesis], [candidate])
    assert out.valid, out.fail_reason
    assert out.raw_text == raw and client.chat.call_count == 1
    assert out.mode_mixture == {} and not hasattr(out.candidate_decisions[0], "why")
    assert not hasattr(out.candidate_decisions[0], "resource_class")
    assert decision_reason(out.candidate_decisions[0]) == decision["reasoning_trace"]
    payload = json.loads(supervisor.build_user_prompt(evidence, [hypothesis], [candidate]))
    assert "mode_affinity" not in payload["hypotheses"][0]
    assert "estimated_cost_class" not in payload["candidates"][0]
    launches, debug = campaign_contract.select_launches(evidence, [candidate], out, slots=1, tick_id="minimal", fallback_reason=None)
    assert len(launches) == 1 and launches[0].system_reason is None
    assert not hasattr(launches[0], "resource_class_concrete") and "raw_mixture" not in debug
    from trex.execution.control_actions import apply_actions
    apply_actions(adapter, evidence.task_context, out.actions, [candidate], decision_id="minimal", selected_launches=launches)
    assert adapter.ledger.read()["batches"][candidate.candidate_id]["cap_gpu_h"] == .1
    ranked_only = replace(out, actions=[])
    assert campaign_contract.select_launches(evidence, [candidate], ranked_only, slots=1, tick_id="ranked", fallback_reason=None)[0] == []
    for prompt in (planner.planner_system_prompt(), supervisor.supervisor_system_prompt()):
        assert "mode_affinity" not in prompt and "mode_mixture" not in prompt and "rank_in_mode" not in prompt


@pytest.mark.parametrize("duration", [0, -1, float("nan"), float("inf"), True])
def test_review_time_remains_finite_positive(campaign, duration):
    from trex.execution.control_actions import validate_shape
    from trex.tests.fixtures.campaign_control import built
    _, evidence = campaign
    _, candidate = built(evidence)
    value = action(evidence, candidate)
    value["resource_increment"]["next_review_after_s"] = duration
    with pytest.raises(ValueError):
        validate_shape(value)


def test_missing_trace_is_not_filled_from_legacy_why(campaign):
    from trex.tests.fixtures.output_compaction import compact_output
    _, evidence = campaign
    obj = compact_output()
    obj["candidate_decisions"][0].pop("reasoning_trace")
    obj["candidate_decisions"][0]["why"] = "Legacy explanation cannot invent an observed signal"
    saved = copy.deepcopy(obj)
    ok, why = supervisor._validate_schema(obj, {"c1"})
    assert not ok and "explicit_reasoning_trace_required" in why
    assert obj == saved


def test_native_method_registration_does_not_require_cost_label(tmp_path):
    from trex.methods.catalog import definition_for
    from trex.methods.adapters import create_adapter
    from trex.backend_extensions import validate_backend_adapter
    definition = definition_for("esmfold2_full")
    manifest = json.loads(definition.manifest.read_text())
    manifest.pop("cost_class")
    path = tmp_path / "method.json"
    path.write_text(json.dumps(manifest))
    adapter = create_adapter(replace(definition, manifest=path))
    validate_backend_adapter(adapter)
    assert adapter.capability.default_cost_class is None
    assert adapter.capability.runtime_bucket_id == manifest["runtime_bucket_id"]

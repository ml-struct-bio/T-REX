"""A transport change must not become a new scientific policy or confidence gate.

Mock providers exercise actual Planner parsing and Build. These fixtures establish
permitted choices, not that any claim or proposed experiment is scientifically good.
"""
import copy
from unittest.mock import MagicMock

import pytest

from trex import campaign_contract, planner
from trex.output_compaction import adapt_supervisor
from trex.tests.fixtures.campaign_control import bridge, campaign, card, action  # noqa: F401
from trex.tests.fixtures.output_compaction import candidate, compact_output
from trex.tests.fixtures.output_contract_v2 import profile, response


@pytest.mark.parametrize("mode", ["exploit", "rescue", "explore"])
@pytest.mark.parametrize("compact", [False, True])
def test_existing_method_can_serve_each_mode_without_forced_metric_gain(campaign, monkeypatch, mode, compact):
    _, evidence = campaign
    if compact:
        evidence = profile(evidence)
    value = card(evidence)
    value["description"] = "Repeat this route to investigate uncertainty. Is the previous observation reproducible? An independent repeat and absence of improvement are informative."
    original = copy.deepcopy(value)
    client = MagicMock()
    client.chat.side_effect = [response({"abstain": False, "confidence": .01, "cards": [value],
                                       "rationale": ""}) for _ in range(2)]
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    candidates = []
    for tick in (1, 2):
        out = planner.call_planner(evidence, [], [], tick_id_int=tick,
            cfg=planner.PlannerCallConfig())
        assert out.valid and not out.abstain and len(out.cards) == 1, out.fail_reason
        stored = out.cards[0]
        assert not hasattr(stored, "mode_affinity")
        assert not hasattr(stored, "predicted_metric_changes")
        assert stored.description == original["description"]
        assert not hasattr(stored, "claim") and not hasattr(stored, "rationale")
        assert stored.requested_observations == original["requested_observations"]
        built = campaign_contract.build_candidates(out.cards, evidence)
        assert len(built) == 1 and built[0].parent_result_id == "r"
        assert built[0].method_family == "proteinmpnn_redesign"
        assert built[0].config_delta["num_sequences"] == 2
        from trex.schemas import CandidateDecision,SupervisorOutput
        decision=CandidateDecision(candidate_id=built[0].candidate_id, mode=mode, global_rank=1, evidence_refs=['evidence'], reasoning_trace='Use the existing method in the selected scientific mode.')
        review=SupervisorOutput(True,False,None,{m:float(m==mode) for m in ('exploit','rescue','explore')},[decision],'Current mode choice','{}',{'resolved_model_status':'verified'},[action(evidence,built[0])])
        launches,_=campaign_contract.select_launches(evidence,built,review,slots=1,tick_id=f'fixture-{tick}',fallback_reason=None)
        assert len(launches)==1 and launches[0].mode==mode, {"debug": _, "decision": decision, "actions": review.actions}
        candidates.extend(built)
    assert candidates[0].candidate_id != candidates[1].candidate_id
    assert client.chat.call_count == 2  # no extra model/scientific-approval call


@pytest.mark.parametrize("rank,mode,budget", [(1, "explore", .1), (9, "rescue", 2.)])
def test_display_adapter_preserves_explicit_control_choices(rank, mode, budget):
    raw = compact_output()
    raw["candidate_decisions"][0].update(global_rank=rank,mode=mode,reasoning_trace="Reduce uncertainty, with no promised metric gain. Reassess after the observation.")
    raw["actions"] = [{"action": "continue", "resource_increment": {"gpu_h": budget},
                       "reason": "Explicit model allocation choice"}]
    adapted, receipt = adapt_supervisor(raw, {"c1": candidate()})
    assert adapted["actions"] == raw["actions"]
    restored = copy.deepcopy(adapted)
    assert restored == raw
    assert receipt["derived_fields"] == []
    # These partial action objects test adapter preservation, not dispatch authority.

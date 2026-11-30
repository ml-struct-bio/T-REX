"""Replay is deterministic and cannot grant execution or repair historical facts."""
import copy
import importlib.util
import os
from pathlib import Path

import pytest

from trex.schemas import to_jsonable
from trex.tests.fixtures.campaign_control import campaign, bridge, built  # noqa: F401

spec = importlib.util.spec_from_file_location('replay_handoff', Path(__file__).resolve().parents[2]/'scripts/replay_campaign_decisions.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_saved_card_replay_preserves_inputs_and_rejects_changed_context(campaign):
    _, evidence = campaign
    hypothesis, candidate = built(evidence)
    context = evidence.task_context
    case = {'evidence':to_jsonable(evidence),'hypotheses':[to_jsonable(hypothesis)],
            'recorded_candidates':[to_jsonable(candidate)],'recorded_valid':True,'abstain':True,
            'usage':{'resolved_model_status':'verified'},'provenance':{'fixture':'synthetic'},
            'response':{'abstain':True,'mode_mixture':{'exploit':0.,'rescue':.5,'explore':.5},
                        'candidate_decisions':[],'rationale':'No new action','actions':[]}}
    before = copy.deepcopy(case)
    prior = os.environ.get('TREX_CAMPAIGN_GOAL_PROFILE')
    first = module.replay(case)
    assert first == module.replay(case)
    assert case == before and os.environ.get('TREX_CAMPAIGN_GOAL_PROFILE') == prior
    assert first['selection'] == first['queue_material'] == []
    assert first['recorded_candidate_matches'] == {candidate.candidate_id:True}
    assert first['built'] and not first['rejections']
    case['evidence']['task_context']['dispatch_slots'] = context['dispatch_slots']+1
    with pytest.raises(ValueError,match='hash mismatch'):
        module.replay(case)
    assert os.environ.get('TREX_CAMPAIGN_GOAL_PROFILE') == prior

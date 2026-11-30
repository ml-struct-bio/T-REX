"""Boolean ranks cannot authorize a candidate or discard unrelated valid choices."""
from copy import deepcopy
from dataclasses import replace
import json
from unittest.mock import MagicMock

import pytest

from trex import campaign_contract, supervisor
from trex.execution.control_actions import ActionRejected, apply_actions
from trex.schemas import to_jsonable
from trex.tests.fixtures.candidate_decision_rank_schema import current
from trex.tests.fixtures.campaign_control import campaign, bridge, built, action  # noqa: F401
from trex.tests.fixtures.output_contract_v2 import response


def payload(*decisions):
    return {'abstain':False,'confidence':.8,'candidate_decisions':list(decisions),
            'actions':[],'rationale':''}


@pytest.mark.parametrize('profile',['structural_campaign', 'target_frame_campaign'])
@pytest.mark.parametrize('rank',[True,False,0,-1,1.0,'1',None,[],{}])
def test_invalid_json_rank_is_rejected_without_coercion_or_payload_mutation(monkeypatch,profile,rank):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE',profile)
    raw=to_jsonable(current());raw['global_rank']=rank
    obj=payload(raw);before=deepcopy(obj)
    assert supervisor._validate_schema(obj,{'C1'},allowed_evidence_refs={'evidence'})==(
        False,'dec[0]:bad_global_rank')
    assert obj==before


@pytest.mark.parametrize('good_rank',[1,2])
@pytest.mark.parametrize('bad_rank',[True,False])
def test_independent_filter_preserves_valid_rank_and_records_only_bad_entry(monkeypatch,good_rank,bad_rank):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE','structural_campaign')
    good=to_jsonable(current('good',global_rank=good_rank))
    bad=to_jsonable(current('bad'));bad['global_rank']=bad_rank
    obj=payload(bad,good);before=deepcopy(obj)
    kept,audit,status=supervisor._independent_decisions(obj,{'good','bad'},
        payload=json.dumps({'evidence':{}}),allowed_refs={'evidence'},
        candidate_by_id={},hypothesis_by_id={})
    assert status==(True,'')
    assert kept['candidate_decisions']==[good] and kept['actions']==[]
    assert audit['decision_unit_rejections']==[{
        'decision_index':0,'candidate_id':'bad','reason':'dec[0]:bad_global_rank'}]
    assert kept['candidate_decisions'][0]['global_rank']==good_rank
    assert obj==before


def test_integer_ranking_keeps_current_order_and_contiguity_checks(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE','structural_campaign')
    a=to_jsonable(current('A',global_rank=2));b=to_jsonable(current('B',global_rank=1))
    obj=payload(a,b);before=deepcopy(obj)
    assert supervisor._validate_schema(obj,{'A','B'},allowed_evidence_refs={'evidence'})==(True,'')
    assert obj==before
    duplicate=deepcopy(obj);duplicate['candidate_decisions'][1]['global_rank']=2
    assert supervisor._validate_schema(duplicate,{'A','B'})==(False,'dup_global_rank')
    gap=deepcopy(obj);gap['candidate_decisions'][0]['global_rank']=3
    assert supervisor._validate_schema(gap,{'A','B'})==(False,'noncontiguous_global_rank')


@pytest.mark.parametrize('good_rank',[1,2])
@pytest.mark.parametrize('partial_commit',[False,True])
def test_real_call_filters_boolean_without_reask_and_keeps_existing_action_policy(campaign,monkeypatch,good_rank,partial_commit):
    from trex import decision_rule_profiles
    # The shared fixture uses single-chain target-frame data. Exercise both existing commit policies;
    # current structural campaigns use the selective per-action policy.
    monkeypatch.setattr(decision_rule_profiles,'a5x_decision_rules',lambda:partial_commit)
    adapter,evidence=campaign
    h1,c1=built(evidence);h2=replace(h1,hypothesis_id='rank-valid-other')
    c2=campaign_contract.build_candidates([h2],evidence)[0]
    assert c1.candidate_id!=c2.candidate_id
    for record in (h1,h2,c1,c2):adapter.archive.append(record)
    bad=to_jsonable(current(c1.candidate_id));bad['global_rank']=True
    good=to_jsonable(current(c2.candidate_id,global_rank=good_rank))
    obj=payload(bad,good);obj['actions']=[action(evidence,c1),action(evidence,c2)]
    before=deepcopy(obj)
    client=MagicMock();client.chat.return_value=response(obj)
    monkeypatch.setattr(supervisor,'create_client',lambda *a,**k:client)
    out=supervisor.call_supervisor(evidence,[h1,h2],[c1,c2])
    assert out.valid,out.fail_reason
    assert [d.candidate_id for d in out.candidate_decisions]==[c2.candidate_id]
    assert out.candidate_decisions[0].global_rank==good_rank
    assert out.usage['decision_unit_rejections']==[{
        'decision_index':0,'candidate_id':c1.candidate_id,'reason':'dec[0]:bad_global_rank'}]
    assert out.actions==obj['actions'] and json.loads(out.raw_text)==before and obj==before
    assert client.chat.call_count==1 and 'schema_repair' not in out.usage
    launches,_=campaign_contract.select_launches(evidence,[c1,c2],out,slots=2,tick_id='rank-guard',fallback_reason=None)
    assert [x.candidate_id for x in launches]==[c2.candidate_id]
    arguments=dict(selected_launches=launches,decision_id='rank-guard',
        candidate_decisions=out.candidate_decisions,ranked_candidate_ids=[c2.candidate_id])
    if partial_commit:
        approved=apply_actions(adapter,evidence.task_context,out.actions,[c2],**arguments)
        assert list(approved)==[c2.candidate_id]
        assert len(approved.rejected)==1 and approved.rejected[0].code=='unselected_candidate'
        state=adapter.ledger.read()
        assert c2.candidate_id in state['batches'] and c1.candidate_id not in state['batches']
        assert state['batches'][c2.candidate_id]['cap_gpu_h']==obj['actions'][1]['resource_increment']['gpu_h']
    else:
        with pytest.raises(ActionRejected,match='not selected/ranked'):
            apply_actions(adapter,evidence.task_context,out.actions,[c2],**arguments)
        state=adapter.ledger.read()
        assert c1.candidate_id not in state['batches'] and c2.candidate_id not in state['batches']

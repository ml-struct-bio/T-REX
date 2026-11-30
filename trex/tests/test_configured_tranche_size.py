"""Real ledger/action/prepare contracts for the configured tranche size; CPU only."""
from trex.decision_rule_profiles import a5x_decision_rules
import json
from dataclasses import replace
import pytest
from trex.execution.tranches import TrancheLedger, ReservationRejected
from trex.execution.control_actions import action_schema, semantic_action, apply_actions
from trex.execution.campaign_runtime import observation_action_schema
from trex.identity import digest
from trex.methods.resolve import initial_l_quota
from trex.planner import planner_system_prompt
from trex.supervisor import supervisor_system_prompt
from trex.tests.fixtures.sequence_tranches import reserve, row, drain
from trex.tests.fixtures.campaign_control import campaign, action, built, launch
from trex.tests.fixtures.tranche_controller import bridge


def ledger_at(path, size=8, total=10):
    ledger = TrancheLedger(path)
    ledger.initialize(total_gpu_h=total, L_cap_gpu_h=.01, target_profile_sha256=digest('target'),
                      evaluator_profile_sha256=digest('L'), evaluation_tranche_size=size)
    ledger.qualify_evaluator(receipt_sha256=digest('fixture only'), healthy=True)
    return ledger


@pytest.mark.parametrize('count', [1, 7, 8, 9, 32])
def test_initial_admission_readiness_tail_and_replay(tmp_path, count):
    ledger = ledger_at(tmp_path)
    reserve(ledger)
    assert ledger.summary()['reserved_gpu_h'] == pytest.approx(.1 + 8 * .01 * 2)
    rows = [row(ledger, n) for n in range(count)]
    ledger.offer('g', rows=rows)
    ledger.offer('g', rows=rows)  # resume/collector replay must not create duplicate obligations
    ledger.charge_generation('g', cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    assert len(ledger.read()['obligations']) == min(8, count)
    drain(ledger)
    assert ledger._launch_evidence(ledger.read(), 'g')['evidence_ready']
    assert ledger._launch_evidence(ledger.read(), 'g')['required_canonical_evaluations'] == min(8, count)
    if count == 32:
        rid = ledger.evaluate_more('g', request_id='more')
        assert len(ledger.read()['obligations']) == 16
        assert ledger.evaluate_more('g', request_id='more', additional_unique=8) == rid
        with pytest.raises(ValueError, match='reused'):
            ledger.evaluate_more('g', request_id='more', additional_unique=16)
        drain(ledger)
        ledger.evaluate_more('g', request_id='explicit', additional_unique=12)
        assert len(ledger.read()['obligations']) == 28
        drain(ledger)
        ledger.evaluate_more('g', request_id='last')
        assert len(ledger.read()['obligations']) == 32


@pytest.mark.parametrize('old,new', [(8,16),(16,8)])
def test_resume_cannot_change_size(tmp_path,old,new):
    ledger=ledger_at(tmp_path,old)
    kwargs=dict(total_gpu_h=10,L_cap_gpu_h=.01,target_profile_sha256=digest('target'),evaluator_profile_sha256=digest('L'))
    with pytest.raises(ValueError,match='resume'):
        ledger.initialize(**kwargs,evaluation_tranche_size=new)
    ledger.initialize(**kwargs,evaluation_tranche_size=old)
    if old==16:
        state=json.loads(ledger.path.read_text()); state.pop('evaluation_tranche_size')
        ledger.path.write_text(json.dumps(state))  # simulate a real pre-field historical ledger
        before=ledger.path.read_bytes()
        with pytest.raises(ValueError,match='frozen quota'):
            ledger.initialize(**kwargs)
        with pytest.raises(ValueError,match='frozen quota'):
            ledger.initialize(**kwargs,evaluation_tranche_size=8)
        assert ledger.path.read_bytes()==before


def test_reservation_and_explicit_count_still_checked(tmp_path):
    ledger=ledger_at(tmp_path, total=.25)
    with pytest.raises(ReservationRejected): reserve(ledger)
    reserve(ledger,native_max_outputs=4)
    assert ledger.summary()['reserved_gpu_h']==pytest.approx(.18)
    bound={'kind':'qualified_exact_parameter_bound','parameter':'num_sequences','default':32}
    assert initial_l_quota(bound,{},tranche_size=8)==8
    assert initial_l_quota(bound,{'num_sequences':4},tranche_size=8)==4
    assert initial_l_quota({}, {},tranche_size=8)==8
    assert initial_l_quota(bound,{})==16


@pytest.mark.parametrize('goal',['target_frame_campaign'])
def test_role_text_and_action_defaults_agree(monkeypatch,goal):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE',goal)
    config={'evaluation_tranche_size':8}
    context={'evaluation_state':config}
    for render in (planner_system_prompt,supervisor_system_prompt):
        original=render()
        text=render(campaign_context=context)
        tail = 'normally +{}'
        assert 'min(8,' in text and tail.format(8) in text and 'up to 8 unique sequences' in text
        assert 'min(16,' not in text and tail.format(16) not in text
        assert render()==original  # shared spec/static-prefix cache is not mutated
    assert '8 when omitted' in action_schema(config)['evaluate_more']
    assert 'min(8,' in action_schema(config)['initial_canonical_evaluation_reservation']
    assert '8 when omitted' in observation_action_schema({},config)['evaluate_more']
    a={'action':'evaluate_more'}
    assert semantic_action(a,config)==semantic_action({**a,'additional_unique_sequences':8},config)
    assert semantic_action(a,config)!=semantic_action({**a,'additional_unique_sequences':16},config)


from trex.tests.fixtures.configured_tranche_size import eight_campaign  # noqa: F401


def test_actual_controller_context_and_scientific_admission(eight_campaign):
    adapter,evidence=eight_campaign
    context=evidence.task_context
    assert adapter.ledger.read()['evaluation_tranche_size']==8
    assert context['evaluation_state']['evaluation_tranche_size']==8
    assert context['decision_focus']['affordable_options']['initial_tranche_max_unique_sequences']==8
    assert '8 when omitted' in context['action_schema']['evaluate_more']
    from trex.decision_context import core_view
    core=core_view(context,supervisor=True)
    assert core['evaluation_state']['evaluation_tranche_size']==8
    assert 'min(8,' in core['decision_focus']['evidence_readiness']['rule']
    _,candidate=built(evidence)
    candidate=replace(candidate, config_delta={**candidate.config_delta,'num_sequences':32})
    adapter.archive.append(candidate)
    result=apply_actions(adapter,context=context,actions=[action(evidence,candidate)],selected_candidates=[candidate],
                         selected_launches=[launch(candidate)],decision_id='eight')
    state=adapter.ledger.read()
    batch=state['batches'][candidate.candidate_id]
    assert state['rounds'][batch['round_ids'][0]]['quota']==8
    assert list(result)==[candidate.candidate_id]


@pytest.mark.parametrize('value',[0,-1,True,1.5,'8',1025])
def test_invalid_authored_size_rejected(value):
    from trex.campaign.execution_policy import ExecutionConfig
    with pytest.raises(ValueError,match='positive integer'):
        ExecutionConfig.parse({'evaluation_tranche_size':value})


def test_frozen_controller_disagreement_fails_preflight(tmp_path):
    from trex.campaign.preflight import _tranche_config_check
    p=tmp_path/'controller.json'
    p.write_text(json.dumps({'schema':'trex.tranche-controller','mode':'fixed_qualification','evaluation_tranche_size':8}))
    assert _tranche_config_check(str(p),8).status=='ok'
    assert _tranche_config_check(str(p),16).status=='fail'

@pytest.mark.parametrize('requested,admitted',[(None,8),(5,5),(40,24)])
def test_scientific_tail_default_explicit_and_request_replay(eight_campaign,requested,admitted):
    from trex.execution import campaign_runtime as runtime
    adapter,evidence=eight_campaign
    _,candidate=built(evidence)
    candidate=replace(candidate,config_delta={'num_sequences':100})
    apply_actions(adapter,evidence.task_context,[action(evidence,candidate,budget=.01)],[candidate],
                  decision_id='g',selected_launches=[launch(candidate)])
    ledger,cid=adapter.ledger,candidate.candidate_id
    ledger.offer(cid,rows=[row(ledger,n) for n in range(32)])
    ledger.charge_generation(cid,cumulative_gpu_h=.001,final=True, full_launch_evaluation=a5x_decision_rules())
    drain(ledger)
    current=replace(evidence,task_context=runtime.project(adapter,replace(evidence,task_context={})))
    proposal=action(current,None,verb='evaluate_more',kind='batch',local=cid)
    if requested is not None: proposal['additional_unique_sequences']=requested
    result=apply_actions(adapter,current.task_context,[proposal],[],decision_id='more')
    response=result.responses[proposal['request_id']]
    assert response['admitted']==admitted and response['requested']==(requested or 8)
    assert len(ledger.read()['obligations'])==8+admitted
    fresh=replace(evidence,task_context=runtime.project(adapter,replace(evidence,task_context={})))
    again={**proposal,'snapshot_id':fresh.task_context['snapshot_id'],
           'reason_refs':[fresh.task_context['summary_ref']],'additional_unique_sequences':requested or 8}
    replay=apply_actions(adapter,fresh.task_context,[again],[],decision_id='more-replay')
    assert replay.responses[again['request_id']]['idempotent_replay_of_decision']=='more'
    assert len(ledger.read()['obligations'])==8+admitted


@pytest.mark.parametrize('role',['planner','supervisor'])
def test_real_role_call_receives_configured_prompt(eight_campaign,monkeypatch,role):
    from trex import planner, supervisor
    from trex.llm import lookup_dialogue
    from trex.llm.base import LLMResponse
    _,evidence=eight_campaign
    calls=[]
    def chat(**kwargs):
        calls.append(kwargs['system_prompt'])
        return LLMResponse(text=json.dumps({'abstain':True,'confidence':.4,'rationale':'fixture',
            'cards':[],'candidate_decisions':[],'mode_mixture':{'exploit':1.,'rescue':0.,'explore':0.}}),usage={}),kwargs['user_payload']
    monkeypatch.setattr(lookup_dialogue,'chat',chat)
    if role=='planner': planner.call_planner(evidence,[],[],tick_id_int=1)
    else: supervisor.call_supervisor(evidence,[],[])
    assert calls and all('min(8,' in s and 'normally +8' in s for s in calls)


def test_pxdesign_initial_quota_respects_raw_samples_returned_ranks_and_tranche():
    bound = {"kind": "qualified_exact_parameter_bound", "parameter": "return_topk", "default": 5}
    def quota(**settings):
        return initial_l_quota(bound, settings, family="pxdesign", tranche_size=8)
    assert quota(num_samples=1, return_topk=16) == 1
    assert quota(num_samples=2) == 2
    assert quota(num_samples=40, return_topk=2) == 2
    assert quota(return_topk=16) == 8
    assert quota() == 5

"""Common initial delivery, exact archived diagnostics, and config-owned goals."""
from copy import deepcopy
from dataclasses import replace
from importlib.resources import files
import json
import pytest

from trex import campaign_contract
from trex.campaign_profiles import GOAL_PROFILES
from trex.identity import digest
from trex.prompt_resources import text
from trex.schemas import DiagnosticMetricStat, to_jsonable
from trex.decision_context import evidence_view
from trex.execution import campaign_runtime as runtime
from trex.tests.fixtures.campaign_control import campaign, bridge  # noqa: F401


@pytest.mark.parametrize('profile', sorted(GOAL_PROFILES))
def test_full_diagnostics_are_not_an_initial_profile_specific_suffix(profile,monkeypatch):
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE',profile)
    stats={f'custom_metric_{i:02}':DiagnosticMetricStat(float(i),None,None,{'custom':1}) for i in range(25)}
    evidence=replace(_empty_evidence(),diagnostic_metric_stats=stats)
    before=deepcopy(to_jsonable(evidence))
    assert 'diagnostic_metric_stats' not in evidence_view(evidence)
    assert to_jsonable(evidence)==before and len(evidence.diagnostic_metric_stats)==25


@pytest.mark.parametrize('bridge',['canonical_af2_target_aligned','canonical_af2_binder_aligned'],indirect=True)
def test_more_than_sixteen_stats_survive_in_the_frozen_summary(campaign):
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    from trex.tests.fixtures.diagnostic_flow_e2e import _prepared_diagnostics
    stats={f'custom_metric_{i:02}':DiagnosticMetricStat(float(i),None,None,{'custom':1}) for i in range(25)}
    base=replace(_empty_evidence(),diagnostic_metric_stats=stats)
    adapter,evidence,_=_prepared_diagnostics(campaign,[], 'twenty-five-diagnostic-metrics', evidence=base)
    context=evidence.task_context;ref=context['summary_ref']
    row=runtime.load_snapshot(adapter,context['snapshot_id']).resolve(runtime.RecordRef(**ref))
    assert row['diagnostic_metric_stats']==to_jsonable(stats)
    # What each role is actually sent: in the modern (structural_campaign) view every frozen metric
    # appears in the compact table with the frozen row's exact values (no cap); the target-frame
    # view carries no diagnostic distribution in either form.
    from unittest.mock import Mock
    from trex import planner, supervisor
    from trex.campaign_profiles import modern_reasoning
    from trex.evidence.diagnostic_summary import table_metrics
    from trex.tests.fixtures.planner_reply import planner_reply
    from trex.tests.fixtures.role_dialogue import reply
    frozen=row['diagnostic_metric_stats']
    for role,module in (('planner',planner),('supervisor',supervisor)):
        sent=[]
        def respond(messages,**kwargs):
            sent.append(json.loads(messages[0]['content'])['evidence'])
            decision={'abstain':True,'confidence':.7,'rationale':'Read the presented diagnostic facts.'}
            if role=='planner':
                return reply(planner_reply(**decision))
            return reply({**decision,'mode_mixture':{'exploit':0,'rescue':0,'explore':1},
                          'candidate_decisions':[],'actions':[]})
        client=Mock();client.chat.side_effect=respond
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(module,'create_client',lambda *a,**kw:client)
            out=(planner.call_planner(evidence,[],[],tick_id_int=1) if role=='planner'
                 else supervisor.call_supervisor(evidence,[],[]))
        assert out.valid,out.fail_reason
        shown,=sent
        assert 'diagnostic_metric_stats' not in shown
        if not modern_reasoning():
            assert 'diagnostic_metric_table' not in shown
            continue
        table=shown['diagnostic_metric_table']
        assert table_metrics(table)=={name:[stat['p25_raw'],stat['median_raw'],stat['p75_raw']]
                                      for name,stat in frozen.items()}
        group,=table['groups']
        assert group['source_families']=={'custom':1} and group['n']==1


@pytest.mark.parametrize('role',['planner','supervisor'])
@pytest.mark.parametrize('profile',['target_frame_campaign', 'structural_campaign'])
def test_shared_diagnostic_hint_is_present_once(role,profile,monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE',profile)
    prompt=campaign_contract.system_prompt(role)
    hint=text('evidence.diagnostic_guidance').strip()
    assert prompt.count(hint)==1
    assert text('evidence.target_diagnostic_guidance').strip() not in prompt
    assert text('evidence.ph_diagnostics').strip() not in prompt
    assert text('evidence.mouse_diagnostics').strip() not in prompt
    assert 'Independent evaluations are sequence- and protocol-specific diagnostics' in hint
    assert 'outer_loop_selection permits optional next-action guidance' in hint
    assert 'other usages remain\ndiagnostic comparisons' in hint
    assert 'Failed/missing evaluations are unknown.' in hint
    assert 'without a shared cross-model threshold' in hint
    assert 'held-out validation' in hint and 'numeric reward or SU' in hint


@pytest.mark.parametrize('role',['planner','supervisor'])
def test_neutral_target_frame_prompt_has_no_implicit_target_goals_or_residue_scope(role,monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE','target_frame_campaign')
    for key in ['TREX_TARGET_CONTEXT','TREX_TARGET_CONTEXT_SHA256','TREX_TARGET_CONTEXT_TARGET_ID']:
        monkeypatch.delenv(key,raising=False)
    prompt=campaign_contract.system_prompt(role)
    assert 'pH 6.5 ON' not in prompt
    assert 'task_context.goal' in prompt and 'task_context.target' in prompt
    spec=campaign_contract.specification()
    assert spec['campaign_goal']['secondary_goals']==[]
    assert spec['campaign_goal']['profile']=='su_per_worker_gpu_hour'


def test_bound_target_goals_keep_authored_description_conditions_and_source_hash(monkeypatch):
    from trex import target_context
    from trex.campaign_objective import target_frame_goal
    data={'objectives':{'secondary_goals':[{'id':'operator_endpoint','description':
        'Prefer the declared ON condition and compare the configured species.',
        'criteria':{'on_ph':7.2,'off_ph':5.8,'species':['species_A','species_B']}}]}}
    original=deepcopy(data);sha=digest(data)
    monkeypatch.setattr(target_context,'active_context',lambda target_id=None:(data,sha))
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE','target_frame_campaign')
    goal=target_frame_goal()
    assert goal['secondary_goals']==data['objectives']['secondary_goals']
    assert goal['source_sha256']==sha and data==original
    assert campaign_contract.specification()['campaign_goal']==goal




@pytest.mark.parametrize('objectives',[None,[],"not an object"])
def test_target_objective_type_error_is_explicit_not_an_attribute_failure(monkeypatch,objectives):
    from trex import target_context
    from trex.campaign_objective import target_frame_goal
    data={'objectives':objectives}
    monkeypatch.setattr(target_context,'active_context',lambda target_id=None:(data,digest(data)))
    with pytest.raises(ValueError,match='Target objectives must be an object'):
        target_frame_goal()


@pytest.mark.parametrize('data',[{}, {'objectives':{}}])
def test_missing_goals_default_to_su_only_without_mutating_source(monkeypatch,data):
    from trex import target_context
    from trex.campaign_objective import target_frame_goal
    before=deepcopy(data);sha=digest(data)
    monkeypatch.setattr(target_context,'active_context',lambda target_id=None:(data,sha))
    goal=target_frame_goal()
    assert goal['secondary_goals']==[] and goal['source_sha256']==sha
    assert data==before


def test_unknown_authored_allocation_is_not_silently_replaced_by_su_default(monkeypatch):
    from trex import target_context
    from trex.campaign_objective import target_frame_goal
    data={'objectives':{'allocation':{'profile':'unsupported_authored_choice'},'secondary_goals':[]}}
    monkeypatch.setattr(target_context,'active_context',lambda target_id=None:(data,digest(data)))
    with pytest.raises(ValueError,match='Unsupported typed campaign allocation profile'):
        target_frame_goal()

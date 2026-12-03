"""CPU diagnostic reducer, frozen evidence snapshot and existing
standalone display contracts. Synthetic measurements and mocked provider replies;
no native prediction, model reasoning quality or scientific performance claim.
"""
from __future__ import annotations
from trex.tests.fixtures.archive_views import append_all
import json
from dataclasses import replace
from functools import partial
from unittest.mock import Mock
import pytest
from trex import planner, supervisor
from trex.execution import campaign_runtime as runtime
from trex.identity import RecordRef, digest
from trex.tests.fixtures.campaign_control import campaign, bridge  # noqa: F401
from trex.tests.fixtures.role_dialogue import reply
import types
from trex.critic import build_critic_payload
from trex.evidence_reducer import reduce_evidence
from trex.planner import build_evidence_for_prompt
from trex.schemas import ResultRecord, to_jsonable
from trex.success_criteria import is_strict_success
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401
from trex.tests.fixtures.planner_reply import planner_reply

from trex.tests.fixtures.diagnostic_flow_e2e import (  # noqa: F401
    _complexa,
    _reduce,
    _prepared_diagnostics,
)


def _mcts(rid: str, *, strict: bool=True) -> ResultRecord:
    return ResultRecord(result_id=rid, parent_ids=[], target_id='t1', method_family='complexa_mcts',  metrics={'pLDDT': 93.0 if strict else 80.0, 'iPAE': 0.18 if strict else 0.4, 'binder_scRMSD': 1.0, 'complexa_native_ipTM': 0.8, 'complexa_native_min_ipae': 0.06, 'complexa_native_avg_ipsae': 0.58, 'complexa_native_max_ipsae': 0.62, 'complexa_native_interface_contact_loss': 0.4, 'complexa_native_fape': 1.2},   gpu_h=0.3, exit_status='ok', bins={'foldseek_su': rid} if strict else {})

def _plugin(rid: str, *, dG: float=-60.0, strict: bool=True) -> ResultRecord:
    """A plugin generator row (test fake_generator) with native diagnostics in its ``<family>_`` namespace."""
    return ResultRecord(result_id=rid, parent_ids=[], target_id='t1', method_family='fake_generator',  metrics={'pLDDT': 93.0 if strict else 80.0, 'iPAE': 0.18 if strict else 0.4, 'binder_scRMSD': 1.0, 'fake_generator_interface_dG': dG, 'fake_generator_shape_complementarity': 0.63, 'fake_generator_interface_hbonds': 6.0, 'fake_generator_interface_unsat_hbonds': 2.0, 'fake_generator_buried_sasa': 1700.0, 'fake_generator_binder_pLDDT_avg': 0.92, 'fake_generator_binder_pTM_avg': 0.8, 'fake_generator_hotspot_rmsd': 1.8},   gpu_h=0.3, exit_status='ok', bins={'foldseek_su': rid} if strict else {})


def _archive() -> list[ResultRecord]:
    recs: list[ResultRecord] = []
    recs.append(_complexa('cx_blocked', iptm=0.65, strict=True, su_bin='b1', ipae=0.15))
    for i in range(3):
        recs.append(_complexa(f'cx{i}', iptm=0.85, strict=True, su_bin=f'b{i + 2}'))
    for i in range(2):
        recs.append(_complexa(f'cxnm{i}', iptm=0.7, strict=False, su_bin=f'nm{i}'))
    for i in range(5):
        recs.append(_mcts(f'mc{i}', strict=i % 2 == 0))
    return recs

# REWRITE alternative of (4)-26: the diagnostics each role is sent in its one input.
@pytest.mark.parametrize('bridge', ['canonical_af2_binder_aligned', 'canonical_af2_target_aligned'], indirect=True)
@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_both_roles_are_sent_all_diagnostics_in_compact_form(campaign, monkeypatch, role):
    from trex.campaign_profiles import modern_reasoning
    from trex.decision_context import DESIGN_INDEX_MEANING
    from trex.design_examples import index_view
    from trex.evidence.diagnostic_summary import table_metrics
    adapter, evidence, _ = _prepared_diagnostics(campaign, _archive(), 'diagnostic-summary')
    exemplars = to_jsonable(evidence.design_examples)
    assert any(e.get('diagnostic_blocking_axis') == 'ipTM' for e in exemplars)
    expected_stats = to_jsonable(evidence.diagnostic_metric_stats)
    assert expected_stats and expected_stats['complexa_native_ipTM']['p25_raw'] is not None
    context = evidence.task_context
    summary = runtime.load_snapshot(adapter, context['snapshot_id']).resolve(RecordRef(**context['summary_ref']))
    assert summary['diagnostic_metric_stats'] == expected_stats and summary['design_examples'] == exemplars
    assert 'diagnostic_alt_model_scores' not in summary
    sent = []
    def respond(messages, **kwargs):
        sent.append(json.loads(messages[0]['content'])['evidence'])
        decision = {'abstain': True, 'confidence': .7, 'rationale': 'Read the presented diagnostic facts.'}
        if role == 'planner':
            return reply(planner_reply(**decision))
        return reply({**decision, 'mode_mixture': {'exploit': 0, 'rescue': 0, 'explore': 1},
                      'candidate_decisions': [], 'actions': []})
    client = Mock(); client.chat.side_effect = respond
    module = planner if role == 'planner' else supervisor
    monkeypatch.setattr(module, 'create_client', lambda *a, **kw: client)
    out = (planner.call_planner(evidence, [], [], tick_id_int=1) if role == 'planner'
           else supervisor.call_supervisor(evidence, [], []))
    assert out.valid, out.fail_reason
    shown, = sent
    assert 'diagnostic_metric_stats' not in shown and 'design_examples' not in shown
    assert 'diagnostic_alt_model_scores' not in shown
    assert shown['presentation']['full_summary_ref'] == context['summary_ref']
    if not modern_reasoning():  # target_frame_campaign: no compact forms (unchanged view)
        assert 'diagnostic_metric_table' not in shown and 'design_example_index' not in shown
        return
    assert table_metrics(shown['diagnostic_metric_table']) == {
        name: [stat['p25_raw'], stat['median_raw'], stat['p75_raw']] for name, stat in expected_stats.items()}
    assert shown['design_example_index'] == {**index_view(evidence.design_examples), 'meaning': DESIGN_INDEX_MEANING}


def test_strict_criterion_unchanged_by_diagnostics(fake_generator):
    great_diag_bad_strict = _plugin('x', dG=-79.0, strict=False)
    assert not is_strict_success(great_diag_bad_strict.metrics)
    assert is_strict_success(_complexa('y', iptm=0.1, strict=True, su_bin='z').metrics)

def test_all_diagnostic_axes_reach_the_reducer(fake_generator):
    ev = _reduce([*_archive(), *(_plugin(f'bc{i}', strict=i % 2 == 0) for i in range(5))])
    das = ev.diagnostic_metric_stats
    for axis in ('fake_generator_interface_dG', 'fake_generator_shape_complementarity', 'complexa_native_ipTM', 'complexa_native_min_ipae'):
        assert axis in das, f'{axis} missing from diagnostic_metric_stats'
    iptm = das['complexa_native_ipTM']
    assert iptm.p25_raw <= iptm.median_raw <= iptm.p75_raw
    assert set(to_jsonable(iptm)) == {'median_raw','p25_raw','p75_raw','source_families'}
    assert not hasattr(ev, "diagnostic_alt_model_scores")

def test_per_design_diagnostic_blocker_on_exemplars():
    from trex.evidence_reducer import DIAGNOSTIC_AXIS_REMEDIATION
    CORROBORATION_ONLY_AXES = frozenset(a for a, lever in DIAGNOSTIC_AXIS_REMEDIATION.items() if lever is None)
    ev = _reduce(_archive())
    blockers = {e.result_id: e.diagnostic_blocking_axis for e in ev.design_examples}
    assert blockers.get('cx_blocked') == 'ipTM'
    assert not set(blockers.values()) & CORROBORATION_ONLY_AXES
    assert any((v is None for v in blockers.values()))

def test_diagnostics_are_family_balanced_not_just_recent(fake_generator):
    recs = []
    for i in range(80):
        recs.append(_complexa(f'cx{i}', iptm=0.85, strict=i % 2 == 0, su_bin=f'b{i % 20}'))
    for i in range(80):
        recs.append(_plugin(f'bc{i}', strict=i % 2 == 0))
    ev = reduce_evidence(tick_id='t1', target_id='t1', target_class='test', elapsed_wall_h=24.0, remaining_wall_h=24.0, pending_children=0, recorded_gpu_h_total=100.0, all_results=recs, window_results=recs[-60:], run_su_count=20, run_su_count_delta=1, duplicate_fraction=0.2, near_miss_count=4, top_bin_share=0.3,    near_miss_cluster_by_result_id={})
    das = set(ev.diagnostic_metric_stats)
    assert 'complexa_native_ipTM' in das
    assert 'fake_generator_interface_dG' in das

@pytest.mark.parametrize('bridge', ['canonical_af2_binder_aligned', 'canonical_af2_target_aligned'], indirect=True)
def test_diagnosis_outcomes_wired_into_evidence(campaign):
    recs = [ResultRecord(result_id='p', parent_ids=[], target_id='t1', method_family='complexa_beam',  metrics={'pLDDT': 92.0, 'iPAE': 0.2, 'binder_scRMSD': 1.2, 'complexa_native_ipTM': 0.65},   gpu_h=0.1, exit_status='ok', bins={}), ResultRecord(result_id='c', parent_ids=['p'], target_id='t1', method_family='complexa_beam',  metrics={'pLDDT': 93.0, 'iPAE': 0.18, 'binder_scRMSD': 1.1, 'complexa_native_ipTM': 0.85},   gpu_h=0.1, exit_status='ok', bins={})]
    ev = reduce_evidence(tick_id='t', target_id='t1', target_class='c', elapsed_wall_h=1.0, remaining_wall_h=47.0, pending_children=0, recorded_gpu_h_total=1.0, all_results=recs, window_results=recs, run_su_count=1, run_su_count_delta=1, duplicate_fraction=0.0, near_miss_count=0, top_bin_share=0.0,    near_miss_cluster_by_result_id={})
    adapter, evidence, records = _prepared_diagnostics(campaign, recs, 'diagnostic-improvement', evidence=ev)
    assert 'ipTM' in evidence.diagnosis_outcomes
    assert evidence.diagnosis_outcomes['ipTM']['improved'] == 1
    by_id = {row['ref']['local_id']: row['ref'] for row in evidence.task_context['input_rows']}
    parent_ref, child_ref = by_id['p'], by_id['c']
    assert parent_ref['row_sha256'] == digest(to_jsonable(records[0]))
    assert child_ref['row_sha256'] == digest(to_jsonable(records[1]))
    def verify(rows):
        assert rows[evidence.tick_id]['diagnosis_outcomes'] == to_jsonable(evidence.diagnosis_outcomes)
        assert rows['p']['metrics']['complexa_native_ipTM'] == .65
        assert rows['c']['metrics']['complexa_native_ipTM'] == .85
        assert rows['c']['parent_ids'] == ['p']
    snapshot = runtime.load_snapshot(adapter, evidence.task_context['snapshot_id'])
    verify({ref['local_id']: snapshot.resolve(RecordRef(**ref))
            for ref in (evidence.task_context['summary_ref'], parent_ref, child_ref)})

def test_unified_reasoner_flag_default_off():
    from trex.live_tick import LiveTickConfig
    assert LiveTickConfig().unified_reasoner is False




def test_evidence_noise_helpers_preserve_diagnostic_fields_and_round_precision():
    ev = _reduce(_archive())
    view = to_jsonable(ev)
    assert ev.recent_allocated_worker_gpu_h is None
    assert ev.su_per_gpu_h_recent == pytest.approx(2/sum(r.gpu_h for r in _archive()))
    for s in view['diagnostic_metric_stats'].values():
        assert set(s) == {'median_raw','p25_raw','p75_raw','source_families'}


def test_advisory_critic_payload_preserves_native_distributions():
    ev = _reduce(_archive())
    planner_stub = types.SimpleNamespace(valid=True, abstain=False, rationale='r', cards=[])
    payload = build_critic_payload(ev, planner_stub)
    das = payload['diagnostic_metric_stats']
    assert 'complexa_native_ipTM' in das
    assert das == to_jsonable(ev.diagnostic_metric_stats)
    assert 'diagnostic_alt_model_scores' not in payload
    blocked = {b['result_id']: b['diagnostic_blocking_axis'] for b in payload['design_diagnostic_blockers']}
    assert blocked.get('cx_blocked') == 'ipTM'

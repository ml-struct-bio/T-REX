"""Parent-child diagnosis outcomes, and the card, action and result stubs other modules import."""
from __future__ import annotations
from trex.schemas import ActionCandidate
from dataclasses import replace
from trex.candidate_hypotheses import hypothesis_ref
from trex.candidate_comparisons import result_ref
from trex.diagnosis_outcome import compute_diagnosis_outcomes, format_diagnosis_outcomes_tldr
from trex.schemas import ActionCandidate, HypothesisCard, PlannerOutput, ResultRecord

from trex.tests.fixtures.prototypes import _card, ORIGIN, _action, _rec  # noqa: F401


def test_diagnosis_outcome_tracks_remediation_improvement_and_su():
    parent = _rec('p', [], pLDDT=92.0, iPAE=0.2, binder_scRMSD=1.2, complexa_native_ipTM=0.65)
    child = _rec('c', ['p'], pLDDT=93.0, iPAE=0.18, binder_scRMSD=1.1, complexa_native_ipTM=0.85)
    out = compute_diagnosis_outcomes([parent, child])
    assert 'ipTM' in out
    o = out['ipTM']
    assert o['attempts'] == 1 and o['improved'] == 1 and (o['strict'] == 1)
    assert o['improve_rate'] == 1.0 and o['strict_rate'] == 1.0
    assert o['unique_su'] == 1 and o['unique_su_rate'] == 1.0
    assert o['provisional'] is True and o['prefer_key'] == 'unique_su_rate'
    assert 'reward_i_ptm_weight' in (o['lever'] or '')
    tldr = format_diagnosis_outcomes_tldr(out)
    assert 'ipTM' in tldr and 'strict' in tldr and ('1 SU' in tldr)

def test_diagnosis_outcome_credits_generator_via_auto_refilter_lineage():
    parent = _rec('p', [], pLDDT=92.0, iPAE=0.2, binder_scRMSD=1.2, complexa_native_ipTM=0.65)
    gen = ResultRecord(result_id='g', parent_ids=['bc_cand'], target_id='t', method_family='complexa_mcts',  metrics={},   gpu_h=1.0, exit_status='ok', bins={}, artifacts={'pdb_path': '/tmp/g.pdb'})
    scored = ResultRecord(result_id='r', parent_ids=['chain_cand', 'g'], target_id='t', method_family='structure_refilter',  metrics={'pLDDT': 94.0, 'iPAE': 0.18, 'binder_scRMSD': 1.0, 'ipTM': 0.85},   gpu_h=0.05, exit_status='ok', bins={'refilter_source': 'g'})
    spawning = {'g': _action('bc_cand', 'complexa_mcts', comparison_result=parent), 'r': _action('chain_cand', 'structure_refilter', parent_result_id='g')}
    out = compute_diagnosis_outcomes([parent, gen, scored], spawning_actions=spawning, archive_id=ORIGIN)
    assert out['ipTM']['attempts'] == 1
    assert out['ipTM']['improved'] == 1
    assert out['ipTM']['strict'] == 1
    assert out['ipTM']['unique_su'] == 1

def test_diagnosis_outcome_separates_raw_strict_from_unique_su():
    parent = _rec('p', [], pLDDT=92.0, iPAE=0.2, binder_scRMSD=1.2, complexa_native_ipTM=0.65)
    c1 = _rec('c1', ['p'], pLDDT=93.0, iPAE=0.18, binder_scRMSD=1.1, complexa_native_ipTM=0.85)
    c2 = _rec('c2', ['p'], pLDDT=94.0, iPAE=0.17, binder_scRMSD=1.0, complexa_native_ipTM=0.86)
    c1.bins['foldseek_su'] = 'cluster_A'
    c2.bins['foldseek_su'] = 'cluster_A'
    out = compute_diagnosis_outcomes([parent, c1, c2])
    o = out['ipTM']
    assert o['attempts'] == 2
    assert o['strict'] == 2
    assert o['unique_su'] == 1
    assert o['strict_rate'] == 1.0
    assert o['unique_su_rate'] == 0.5

def test_unstructured_current_description_does_not_invent_a_removed_axis_prediction():
    parent = _rec('p', [], pLDDT=92.0, iPAE=0.3, binder_scRMSD=1.2, complexa_native_ipTM=0.9)
    hyp = HypothesisCard(hypothesis_id='h1', tick_created=0, evidence_refs=['p'], description='lower iPAE on the near miss', proposals=[{'method_family': family, 'config_delta': {}.get(family, {})} for family in ['complexa_mcts']])
    gen = ResultRecord(result_id='g', parent_ids=['bc_cand'], target_id='t', method_family='complexa_mcts',  metrics={},   gpu_h=1.0, exit_status='ok', bins={}, artifacts={'pdb_path': '/tmp/g.pdb'})
    scored = ResultRecord(result_id='r', parent_ids=['chain_cand', 'g'], target_id='t', method_family='structure_refilter',  metrics={'pLDDT': 94.0, 'iPAE': 0.18, 'binder_scRMSD': 1.0},   gpu_h=0.05, exit_status='ok', bins={'refilter_source': 'g'})
    spawning = {'g': _action('bc_cand', 'complexa_mcts', comparison_result=parent), 'r': _action('chain_cand', 'structure_refilter', parent_result_id='g')}
    spawning['g'] = replace(spawning['g'], hypothesis_refs=[hypothesis_ref(hyp, archive_id=ORIGIN)])
    out = compute_diagnosis_outcomes([parent, gen, scored], spawning_actions=spawning, hypotheses=[hyp], archive_id=ORIGIN)
    assert out == {}
    assert scored.metrics['iPAE'] < parent.metrics['iPAE']
    from trex.success_criteria import is_strict_success
    assert is_strict_success(scored.metrics)
    assert not hasattr(hyp, 'predicted_metric_changes')

def test_diagnosis_outcome_counts_non_improvement():
    parent = _rec('p', [], pLDDT=92.0, iPAE=0.2, binder_scRMSD=1.2, complexa_native_ipTM=0.65)
    child = _rec('c', ['p'], pLDDT=70.0, iPAE=0.4, binder_scRMSD=2.0, complexa_native_ipTM=0.6)
    out = compute_diagnosis_outcomes([parent, child])
    o = out['ipTM']
    assert o['attempts'] == 1 and o['improved'] == 0 and (o['strict'] == 0)

def test_diagnosis_outcome_ignores_sub_margin_jitter():
    parent = _rec('p', [], pLDDT=92.0, iPAE=0.2, binder_scRMSD=1.2, complexa_native_ipTM=0.65)
    child = _rec('c', ['p'], pLDDT=70.0, iPAE=0.4, binder_scRMSD=2.0, complexa_native_ipTM=0.651)
    out = compute_diagnosis_outcomes([parent, child])
    o = out['ipTM']
    assert o['attempts'] == 1 and o['improved'] == 0
    assert o['improve_rate'] == 0.0

def test_diagnosis_outcome_ignores_unblocked_parents():
    parent = _rec('p', [], pLDDT=92.0, iPAE=0.2, binder_scRMSD=1.2, complexa_native_ipTM=0.9)
    child = _rec('c', ['p'], pLDDT=93.0, iPAE=0.18, binder_scRMSD=1.1, complexa_native_ipTM=0.95)
    assert compute_diagnosis_outcomes([parent, child]) == {}

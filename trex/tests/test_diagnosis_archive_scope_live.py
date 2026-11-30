"""Known archive scope reaches both diagnosis readers through the real live tick.

Providers and native work are forbidden by the shared evidence-only fixture. The
actual archive, evidence assembly and reducer run; expected outcomes below are
asserted independently of the diagnosis function under test.
"""

from trex.tests.fixtures.diagnosis_source_live_tick import isolated_noncampaign_tick
from dataclasses import replace
import pytest
from trex.candidate_hypotheses import hypothesis_ref
from trex.identity import digest
from trex.schemas import ActionCandidate, HypothesisCard, ResultRecord, to_jsonable
from trex.tests.fixtures.diagnosis_source_live_tick import new_archive, run_actual_tick
from trex.tests.fixtures.prototypes import _card, _rec
FOREIGN = '22222222-2222-4222-8222-222222222222'
pytestmark = pytest.mark.usefixtures('isolated_noncampaign_tick', 'structural_campaign_profile')


def canonical_L(scored):
    """The complete, primary canonical L row scoring ``scored``: under the structural campaign pair the
    strict count comes from these rows, not from the generator's own (native) measurements."""
    from trex.success_criteria import is_strict_success
    metrics = {k: scored.metrics[k] for k in ('pLDDT', 'iPAE', 'binder_scRMSD')}
    return ResultRecord(f'L-{scored.result_id}', [f'tranche_L_{scored.result_id}', scored.result_id], scored.target_id,
                        'structure_refilter', metrics, 0.05, 'ok', bins={
                            'observation_profile': 'canonical_af2_binder_aligned', 'evaluation_status': 'complete',
                            'canonical_primary': 'true', 'refilter_role': 'canonical_score_conversion',
                            'refilter_source': scored.result_id,
                            'canonical_evaluation_class': 'strict' if is_strict_success(metrics) else 'valid_nonstrict'})

def action_for(source, origin, *, foreign, parent=None):
    return ActionCandidate('scope-action', [hypothesis_ref(source, archive_id=FOREIGN if foreign else origin)], parent, 'complexa_beam', {}, intent_contract={'snapshot_id': 'b' * 64, 'execution_parent_ref': None, 'primary_comparison_ref': None})

@pytest.mark.parametrize('foreign', [False, True], ids=['local-exact-history', 'foreign-equal-local-content'])
def test_live_tick_source_evidence_keeps_origin_scope(tmp_path, monkeypatch, foreign):
    (archive, origin) = new_archive(tmp_path)
    source = HypothesisCard('same-H', 1, "Improve the previous design's interface confidence.", ['baseline-p'], proposals=[{'method_family': 'complexa_beam', 'config_delta': {}}])
    action = action_for(source, origin, foreign=foreign)
    parent = _rec('baseline-p', [], pLDDT=92.0, iPAE=0.2, binder_scRMSD=1.2, complexa_native_ipTM=0.65)
    child = _rec('child-c', [action.candidate_id], pLDDT=93.0, iPAE=0.18, binder_scRMSD=1.1, complexa_native_ipTM=0.85)
    archive.append(source)
    if not foreign:
        archive.append(replace(source, description='A newer revision has different evidence.', evidence_refs=[]))
    for row in (action, parent, child, canonical_L(parent), canonical_L(child)):
        archive.append(row)
    captured = run_actual_tick(archive, monkeypatch)
    assert captured.assembly.archive_id == origin
    source_hash = digest(to_jsonable(source))
    assert any((digest(to_jsonable(card)) == source_hash for card in captured.assembly.hypotheses))
    outcomes = captured.evidence.diagnosis_outcomes
    if foreign:
        assert outcomes == {}, 'A foreign Hypothesis must not invent a local evidence baseline'
    else:
        assert set(outcomes) == {'ipTM'}
        assert outcomes['ipTM']['attempts'] == outcomes['ipTM']['improved'] == 1
    assert captured.summary['evidence']['n_all_results'] == 4
    assert captured.summary['evidence']['strict_total'] == 2

@pytest.mark.parametrize('foreign', [False, True], ids=['local-exact-history', 'foreign-prediction-valid-parent'])
def test_live_tick_foreign_source_keeps_the_real_parent_feedback(tmp_path, monkeypatch, foreign):
    (archive, origin) = new_archive(tmp_path)
    parent = _rec('baseline-p', [], pLDDT=70.0, iPAE=0.2, binder_scRMSD=1.0, complexa_native_ipTM=0.65)
    source = HypothesisCard('same-H',1,'Compare the real parent interface after redesign.',[],proposals=[{'method_family':'complexa_beam','config_delta':{}}])
    action = action_for(source, origin, foreign=foreign, parent=parent.result_id)
    child = _rec('child-c', [action.candidate_id], pLDDT=95.0, iPAE=0.18, binder_scRMSD=1.0, complexa_native_ipTM=0.85)
    archive.append(source)
    if not foreign:
        archive.append(replace(source, description='A newer current hypothesis revision.'))
    for row in (action, parent, child, canonical_L(parent), canonical_L(child)):
        archive.append(row)
    captured = run_actual_tick(archive, monkeypatch)
    assert captured.assembly.archive_id == origin
    assert any((digest(to_jsonable(card)) == digest(to_jsonable(source)) for card in captured.assembly.hypotheses))
    outcomes = captured.evidence.diagnosis_outcomes
    assert set(outcomes) == {'ipTM'}
    assert outcomes['ipTM']['attempts'] == outcomes['ipTM']['improved'] == 1
    assert captured.summary['evidence']['n_all_results'] == 4
    assert captured.summary['evidence']['strict_total'] == 1

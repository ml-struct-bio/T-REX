"""Real producer boundaries preserve each comparison choice with one current owner.

These are orchestration tests; they do not qualify a predictor or native method.
"""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from trex import controller
from trex.candidate_comparisons import local_baseline_id, result_ref
from trex.execution.result_processing import ProcessedWorkerOutput
from trex.refilter_roles import CANONICAL_SCORE_CONVERSION
from trex.schemas import ActionCandidate, to_jsonable
from trex.tests.fixtures.candidate_replay import _admit_fixture_parent
from trex.tests.fixtures.tranche_controller import bridge
from trex.tests.fixtures.score_conversion_records import _result
FOREIGN = '11111111-1111-4111-8111-111111111111'

def source(**changes):
    return replace(ActionCandidate('source-candidate', [], None, 'boltzgen', {}), **changes)


def test_tranche_child_keeps_none_instead_of_inheriting_the_source_comparator(bridge, monkeypatch):
    (adapter, generator) = _admit_fixture_parent(bridge)
    candidate = source(intent_contract={'primary_comparison_ref': result_ref(_result('comparison-only', bridge[2]), archive_id=adapter.origin).to_dict()})
    state = deepcopy(adapter.ledger._read_view())
    for batch in state['batches'].values():
        batch['approved_candidate'] = to_jsonable(candidate)
    monkeypatch.setattr(adapter.ledger, '_read_view', lambda : state)
    (child,) = adapter.evaluation_candidates()
    assert type(child) is ActionCandidate
    assert child.intent_contract == {} and local_baseline_id(child, archive_id=adapter.origin) is None
    assert child.refilter_role == CANONICAL_SCORE_CONVERSION

def test_required_esm_child_keeps_none_and_availability_policy(tmp_path, monkeypatch):
    from trex.methods import scheduling
    candidate = source(intent_contract={'primary_comparison_ref': result_ref(_result('comparison-only', tmp_path / 'baseline.pdb'), archive_id=FOREIGN).to_dict()})
    cap = SimpleNamespace(family='esmfold2_full', availability='available', runtime_bucket_id='rb_esm', default_operator_id='esm', default_lane_id='esm', default_cost_class='diagnostic')
    monkeypatch.setattr(scheduling, 'default_registry', lambda : SimpleNamespace(get=lambda _: cap))
    parent = replace(_result('canonical', tmp_path / 'canonical.pdb'), method_family='structure_refilter', metrics={'pLDDT': 95.0, 'iPAE': 3.0, 'binder_scRMSD': 1.0})
    (child,) = scheduling.required_esm_candidates([parent], source=candidate)
    assert type(child) is ActionCandidate
    assert child.intent_contract == {} and local_baseline_id(child, archive_id=FOREIGN) is None
    cap.availability = 'unavailable'
    rejected = []
    assert scheduling.required_esm_candidates([parent], source=candidate, rejections=rejected) == []
    assert len(rejected) == 1 and 'unavailable' in rejected[0]['reason']

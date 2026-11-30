"""Current defaults freeze once; exact binding survives restart and worker delivery."""
from copy import deepcopy
import json
import pytest
from trex.archive import Archive
from trex.evaluation_policy import (baseline, from_document, record_binding, record_policy,
    resolve, validate_binding, validate_worker_binding)
from trex.execution.tranche_controller import TrancheController
from trex.success_criteria import is_near_miss, is_strict_success
from trex.tests.fixtures.tranche_controller import bridge


def test_authored_omission_uses_current_default_without_changing_input():
    authored = {}; before = deepcopy(authored)
    selected = validate_binding(authored, 'canonical_af2_target_aligned')
    assert selected == resolve('canonical_af2_target_aligned')
    assert selected.values == baseline()
    assert selected.values.near_miss_max_hard_fail_margin_multiplier == 1.
    assert authored == before
    assert from_document(selected.document()) == selected


def test_current_binding_preserves_strict_axes_and_mild_near_miss_rule():
    selected = resolve('canonical_af2_binder_aligned')
    binding = record_binding(selected)
    assert binding and json.loads(binding['evaluation_policy']) == selected.document()
    severe = {'pLDDT': 50., 'iPAE': 6/31, 'binder_scRMSD': 1.2}
    mild = {'pLDDT': 85., 'iPAE': 8/31, 'binder_scRMSD': 1.7}
    strict = {'pLDDT': 90., 'iPAE': 7/31, 'binder_scRMSD': 1.49}
    assert is_near_miss(severe, policy=record_policy({'metrics': severe, 'bins': {}}))
    assert not is_near_miss(severe, policy=record_policy({'metrics': severe, 'bins': binding}))
    assert is_near_miss(mild, policy=record_policy({'metrics': mild, 'bins': binding}))
    assert is_strict_success(strict, policy=selected.values)
    assert not is_strict_success({**strict, 'binder_scRMSD': 1.5}, policy=selected.values)


@pytest.mark.parametrize('metrics', [{}, {'complexa_native_ipTM': .9}, None])
def test_unmeasured_policy_absence_is_not_fabricated(metrics):
    assert record_binding(None) == {}
    row = {'metrics': metrics, 'bins': {}, 'gpu_h': None}
    before = deepcopy(row)
    selected = record_policy(row)
    assert selected.axes == baseline().axes
    assert selected.near_miss_max_hard_fail_margin_multiplier == 10.
    assert row['bins'] == {}
    assert row == before


def test_cold_create_freezes_actual_policy_and_reopen_preserves_ids_hash_and_cost(bridge, monkeypatch):
    adapter, candidate, pdb = bridge
    path = adapter.archive.root / 'tranche_controller_config.json'
    original_bytes = path.read_bytes(); frozen = json.loads(original_bytes)
    assert frozen['resolved_evaluation_policy'] == adapter.evaluation_policy.document()
    assert frozen['observation_profile'] == adapter.observation_profile
    before = adapter.ledger.read()
    from trex import evaluation_policy as policies
    original_resolve = policies.resolve
    def no_new_default(profile, strict_thresholds=None):
        if strict_thresholds is None:
            raise AssertionError('A current resume must not resolve new authoring defaults')
        return original_resolve(profile, strict_thresholds)
    monkeypatch.setattr(policies, 'resolve', no_new_default)
    authored = {k:v for k,v in frozen.items() if k not in ('resolved_evaluation_policy', 'observation_profile')}
    restarted = TrancheController(Archive(adapter.archive.root), target=adapter.target,
        target_pdb=adapter.target_pdb, config=authored)
    assert restarted.origin == adapter.origin
    assert restarted.evaluation_policy == adapter.evaluation_policy
    assert path.read_bytes() == original_bytes
    after = restarted.ledger.read()
    for key in ('total_gpu_h', 'spent_gpu_h', 'target_profile_sha256', 'evaluator_profile_sha256', 'evaluation_policy_sha256'):
        assert after.get(key) == before.get(key)
    assert {row.candidate_id for row in restarted.archive.iter_records(type(candidate))} == {candidate.candidate_id}


def test_saved_current_config_without_required_binding_is_rejected(bridge):
    adapter, _, _ = bridge
    path = adapter.archive.root / 'tranche_controller_config.json'
    frozen = json.loads(path.read_bytes()); frozen.pop('resolved_evaluation_policy')
    path.write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match='current evaluation policy binding'):
        TrancheController(Archive(adapter.archive.root), target=adapter.target,
            target_pdb=adapter.target_pdb, config=frozen)


def test_worker_binding_uses_exact_current_frozen_document(tmp_path):
    selected = resolve('canonical_af2_binder_aligned', {'pLDDT': 93.})
    config = {'observation_profile': selected.observation_profile,
              'resolved_evaluation_policy': selected.document()}
    path = tmp_path / 'controller.json'; path.write_text(json.dumps(config))
    assert validate_worker_binding(selected.observation_profile, str(path)) == selected
    damaged = deepcopy(config); damaged['resolved_evaluation_policy']['axes']['pLDDT']['threshold'] = 92.
    path.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match='Frozen evaluation policy'):
        validate_worker_binding(selected.observation_profile, str(path))
    path.write_text(json.dumps({'observation_profile': selected.observation_profile}))
    with pytest.raises(ValueError, match='current evaluation policy binding'):
        validate_worker_binding(selected.observation_profile, str(path))


def test_canonical_report_must_match_current_spawning_policy(bridge, monkeypatch):
    from trex.af2_protocol import refilter_protocol
    from trex.execution import tranche_controller as module
    adapter, _, _ = bridge
    # Isolate policy delivery; evaluator byte checks remain covered separately.
    monkeypatch.setattr(module, 'evaluator_profile', lambda report: adapter.evaluator)
    report = {'scoring_protocol': refilter_protocol('af2_refold', model_names=['model_1_multimer_v3'],
        num_recycles=3, use_initial_guess=True), 'execution_input': {'seed': 0},
        'observation_profile': adapter.observation_profile,
        'resolved_evaluation_policy': adapter.evaluation_policy.document()}
    adapter._verify_evaluator(report)
    with pytest.raises(ValueError, match='current evaluation policy binding'):
        adapter._verify_evaluator({k:v for k,v in report.items() if k != 'resolved_evaluation_policy'})
    changed = resolve(adapter.observation_profile, {'pLDDT': 93.})
    with pytest.raises(ValueError, match='strict policy differs'):
        adapter._verify_evaluator({**report, 'resolved_evaluation_policy': changed.document()})


def test_frozen_current_custom_policy_remains_exact():
    selected = resolve('canonical_af2_target_aligned', {'pLDDT': 93., 'iPAE': 6./31})
    declaration = {'observation_profile': selected.observation_profile,
                   'resolved_evaluation_policy': selected.document()}
    before = deepcopy(declaration)
    assert validate_binding(declaration, selected.observation_profile) == selected
    assert record_policy({'bins': record_binding(selected)}) == selected.values
    assert declaration == before


def test_unbound_measured_policy_keeps_original_classification_without_adding_a_binding():
    from trex.evaluation_policy import records_policy
    metrics = {'pLDDT': 50., 'iPAE': 6/31, 'binder_scRMSD': 1.2}
    row = {'metrics': metrics, 'bins': {}, 'gpu_h': .5}
    before = deepcopy(row)
    selected = record_policy(row)
    assert selected.axes == baseline().axes
    assert selected.near_miss_max_hard_fail_margin_multiplier == 10.
    assert is_near_miss(metrics, policy=selected)
    assert records_policy([row]) == selected
    assert records_policy([]) == baseline()
    assert row == before
    with pytest.raises(ValueError, match='different evaluation policies'):
        records_policy([row], resolve('canonical_af2_target_aligned'))


def test_current_frozen_numerical_policy_is_not_replaced_by_the_unbound_rule():
    from dataclasses import replace
    selected = resolve('canonical_af2_target_aligned')
    explicitly_selected = replace(selected, values=replace(selected.values,
        near_miss_max_hard_fail_margin_multiplier=3.))
    row = {'metrics': {'pLDDT': 50., 'iPAE': 6/31, 'binder_scRMSD': 1.2},
           'bins': record_binding(explicitly_selected)}
    before = deepcopy(row)
    assert from_document(explicitly_selected.document()) == explicitly_selected
    assert record_policy(row) == explicitly_selected.values
    assert row == before


@pytest.mark.native_library  # the standalone native_af2 reducer branch, which no campaign selects
def test_standalone_unbound_native_reducer_preserves_original_near_miss_feedback(monkeypatch):
    from trex.evidence_reducer import reduce_evidence
    from trex.schemas import ResultRecord, to_jsonable
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'native_af2')
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    row = ResultRecord('R-unbound', ['C-unbound'], 'target', 'complexa_beam', 
        {'pLDDT': 50., 'iPAE': 6/31, 'binder_scRMSD': 1.2},   .5, 'ok')
    before = deepcopy(to_jsonable(row))
    signals = {}
    summary = reduce_evidence(_family_signals_out=signals, tick_id='T-unbound', target_id='target', target_class='generic',
        elapsed_wall_h=1., remaining_wall_h=11., pending_children=0, recorded_gpu_h_total=.5,
        all_results=[row], window_results=[row], run_su_count=0, run_su_count_delta=0,
        duplicate_fraction=0., near_miss_count=1, top_bin_share=0.)
    assert summary.near_miss_count == 1
    assert signals['complexa_beam'].near_miss_yield == 1
    assert summary.resolved_evaluation_policy is None
    assert to_jsonable(row) == before

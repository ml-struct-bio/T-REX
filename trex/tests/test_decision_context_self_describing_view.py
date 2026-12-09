"""Evidence interpretability of the modern-reasoning (structural) LLM view.

The view says what each statistic is computed over and over which window, without new prompt
rules: self-describing field names plus short legend entries. Target-frame keeps its presentation
unless a test below says the behaviour is profile-independent.
"""
from __future__ import annotations
from unittest.mock import patch
from trex.schemas import ActionCandidate
import re
from dataclasses import replace
import pytest
from trex.tests.fixtures.selector import _evidence

@pytest.fixture
def modern(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')

@pytest.fixture
def target_frame(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')

from trex.tests.fixtures.decision_context_self_describing_view import (  # noqa: F401
    _windowed,
    _cand,
    STRICT,
    NEAR,
    _rec,
    _canonical_L,
    _ledger_campaign,
    _final_requests,
)


def test_modern_window_names_say_the_window(modern):
    from trex.decision_context import evidence_view
    ev = _windowed()
    view = evidence_view(ev)
    for old in ('near_miss_count', 'duplicate_fraction', 'top_bin_share', 'run_su_count_delta', 'su_per_gpu_h_recent', 'recent_allocated_worker_gpu_h', 'global_new_strict', 'top_bin_sample_count', 'strict_su_sample_count'):
        assert old not in view, old
    assert view['allocated_worker_gpu_h_last60_records'] == ev.recent_allocated_worker_gpu_h
    assert view['structure_duplicate_fraction_last60_records'] == ev.duplicate_fraction
    assert view['new_su_clusters_last60_records'] == ev.run_su_count_delta
    assert view['near_miss_rows_last60_records'] == 7
    assert view['near_miss_rows_cumulative'] == 40
    assert view['near_miss_clusters_cumulative'] == 9
    assert view['records_in_last60_records'] == 60
    scope = view['presentation']['statistics_scope']
    assert '60 result records, any family; not ticks, not GPU-h' in scope['recent_record_window']
    assert 'axis_stats' not in view

def test_window_size_comes_from_the_record(modern):
    from trex.decision_context import evidence_view
    view = evidence_view(_windowed(recent_window_size=40))
    assert 'allocated_worker_gpu_h_last40_records' in view and 'allocated_worker_gpu_h_last60_records' not in view

def test_target_frame_view_unchanged(target_frame):
    from trex.decision_context import evidence_view
    view = evidence_view(_windowed())
    assert 'near_miss_count' in view and 'run_su_count' in view and ('recent_allocated_worker_gpu_h' in view)
    assert 'global_new_strict' not in view
    assert 'recent_record_window' not in view['presentation']['statistics_scope']
    assert not any((k.endswith('_last60_records') or k.endswith('_cumulative') for k in view))

def test_cumulative_near_miss_counted_from_every_result():
    from trex.schemas import EvidenceSummary
    for name in ('recent_window_size', 'recent_window_records', 'near_miss_rows_recent', 'near_miss_rows_total', 'near_miss_clusters_total'):
        assert EvidenceSummary.__dataclass_fields__[name].default is None

def test_untrusted_near_miss_clusters_match_the_classifier(modern):
    from trex.decision_context import evidence_view
    ev = _windowed(near_miss_count=5, near_miss_dedup_status='failed', near_miss_dedup_coverage=0.4)
    view = evidence_view(ev)
    assert view['near_miss_clusters_last60_records'] is None
    assert view['near_miss_clusters_cumulative'] is None
    assert view['near_miss_rows_last60_records'] == 7
    assert 'untrusted near-miss dedup (failed' in view['near_miss_clusters_status']
    trusted = evidence_view(_windowed(near_miss_count=5, near_miss_dedup_status='ok', near_miss_dedup_coverage=1.0))
    assert trusted['near_miss_clusters_last60_records'] == 5 and 'near_miss_clusters_status' not in trusted

def test_mouse_metric_names_carry_definition_and_units():
    from trex.observations.memory import mouse_metrics_view
    body = {'metrics': {'pLDDT': 88.0, 'iPAE': 0.2, 'RMSD_A': 1.2, 'target_frame_RMSD_A': 49.869, 'ipTM': 0.7}, 'metric_units': {'pLDDT': '0-100', 'iPAE': 'normalized /31', 'RMSD_A': 'Angstrom'}, 'rmsd_definition': 'binder_cofold_self_aligned_CA_RMSD_A'}
    view = mouse_metrics_view(body)
    assert 'RMSD_A' not in view['metrics'] and 'target_frame_RMSD_A' not in view['metrics']
    assert view['metrics']['binder_scRMSD_binder_aligned_A'] == 1.2
    assert view['metrics']['native_fixed_chain_RMSD_A_diagnostic'] == 49.869
    assert view['metric_units']['binder_scRMSD_binder_aligned_A'] == 'Angstrom'
    assert view['metric_units']['native_fixed_chain_RMSD_A_diagnostic'] == 'Angstrom'
    assert view['metric_definitions']['binder_scRMSD_binder_aligned_A'] == 'binder_cofold_self_aligned_CA_RMSD_A'
    assert 'no C3 minimum' in view['metric_definitions']['native_fixed_chain_RMSD_A_diagnostic']
    assert body['metrics']['RMSD_A'] == 1.2

def test_task_context_observation_items_use_the_mouse_names():
    """Mouse-refold metrics inside task-context observation items get the self-describing mouse names."""
    from trex.execution.campaign_runtime import name_mouse_item_metrics
    view = {'items': [{'kind': 'mouse_refold', 'protocol_id': 'mouse_af2_refold', 'metrics': {'pLDDT': 80.1, 'RMSD_A': 22.251, 'target_frame_RMSD_A': 49.869}}, {'kind': 'complex_prediction', 'metrics': None}, {'kind': 'af2_refold', 'metrics': {'binder_scRMSD': 1.1}}]}
    items = name_mouse_item_metrics(view)['items']
    assert items[0]['metrics'] == {'pLDDT': 80.1, 'binder_scRMSD_binder_aligned_A': 22.251, 'native_fixed_chain_RMSD_A_diagnostic': 49.869}
    assert items[1]['metrics'] is None and items[2]['metrics'] == {'binder_scRMSD': 1.1}

def test_strict_rmsd_key_names_its_definition(modern):
    from trex.decision_context import progress_legend
    assert progress_legend('structural_campaign')['axes']['binder_scRMSD']['definition'] == 'binder_cofold_self_aligned_CA_RMSD_A'
    assert 'definition' not in progress_legend('target_frame_campaign')['axes']['binder_scRMSD']

def test_planner_owns_state_while_progress_facts_remain(modern):
    from trex.decision_context import evidence_view
    view = evidence_view(_windowed(gpu_h_since_last_su=3.5))
    assert 'state_label' not in view and 'state_label_basis' not in view
    assert view['gpu_h_since_last_su'] == 3.5

def test_target_frame_has_no_state_label_basis(target_frame):
    from trex.decision_context import evidence_view
    assert 'state_label_basis' not in evidence_view(_windowed())

def test_modern_view_drops_metric_availability(modern):
    from trex.decision_context import evidence_view
    assert 'metric_availability' not in evidence_view(_windowed())

def test_target_frame_has_no_family_metric_availability_copy(target_frame):
    from trex.decision_context import evidence_view
    assert 'metric_availability' not in evidence_view(_windowed())


def test_modern_view_drops_legacy_and_names_cumulative_denominator(modern):
    from trex.decision_context import evidence_view
    ev = _windowed(recorded_gpu_h_total=20.0, run_su_per_recorded_gpu_h_total=0.1)
    view = evidence_view(ev)
    assert 'panel_ready_count' not in view and 'panel_ready_bins_covered' not in view
    assert view['recorded_gpu_h_total'] == 20.0 and view['run_su_per_recorded_gpu_h_total'] == 0.1
    assert 'recorded_gpu_h_total' in view['presentation']['statistics_scope']['run_su_per_recorded_gpu_h_total']


def test_reducer_counts_generating_families_per_axis():
    from trex.schemas import EvidenceSummary
    assert EvidenceSummary.__dataclass_fields__['axis_generating_families'].default_factory() == {}

def test_route_ledger_rows_and_family_accounting(structural_campaign_profile):
    from trex.evidence import route_ledger as rl
    (results, spawning, candidates, batches, leases, fk) = _ledger_campaign(canonical='canonical_af2_binder_aligned')
    built = rl.build(results, spawning, candidates, batches, leases)
    (ledger, acc) = (built['route_ledger'], built['family_route_accounting'])
    px_id = rl.route_id('pxdesign', fk)
    px = rl.ledger_row(ledger, px_id)
    assert px['config'] == fk
    assert px['launches'] == {'closed': 1, 'running': 1}
    assert px['finals'] == 2 and (px['canonical_evaluation_admitted'], px['canonical_evaluation_complete_valid'], px['canonical_evaluation_incomplete']) == (2, 2, 0)
    assert px['strict_rows'] == 1 and px['owned_su'] == 1 and (px['near_miss_rows'] == 1)
    assert px['near_miss_clusters'] == 1 and px['root_family'] == 'pxdesign'
    assert px['native_gpu_h'] == 2.0 and px['canonical_evaluation_gpu_h'] == 0.5
    rf = rl.ledger_row(ledger, rl.route_id('rfdiffusion3', {'num_samples': 16}))
    assert rf['launches'] == {'queued': 1} and rf['finals'] == 0
    mp = rl.ledger_row(ledger, rl.candidate_route_id(candidates['candidate_mp1']))
    assert mp['strict_rows'] == 1 and mp['owned_su'] == 0 and (mp['root_family'] == 'pxdesign')
    assert acc['pxdesign']['su_per_route_gpu_h'] == 1 / 2.5
    assert acc['proteinmpnn_redesign']['su_per_route_gpu_h'] is None
    assert acc['pxdesign']['canonical_L_evaluated'] == 2 and acc['pxdesign']['canonical_L_valid'] == 2
    assert acc['pxdesign']['root_credit'] == {'strict_rows': 2, 'su': 1, 'near_miss_rows': 1}
    signals = acc['pxdesign']['advisory_runtime_signals']
    assert signals['max_launch_charged_gpu_h'] == 2.0 and signals['circuit_breaker_would_trip'] is False

def test_route_ledger_hard_ceiling_uses_the_plugin_ceiling(monkeypatch):
    import types
    import trex.backend_extensions as be
    from trex.evidence import route_ledger as rl
    plugin = types.SimpleNamespace(hard_ceiling_seconds=86400)
    monkeypatch.setattr(be, 'get_backend_adapter', lambda family: plugin if family == 'pxdesign' else None)
    acc = rl.build(*_ledger_campaign(canonical='canonical_af2_binder_aligned')[:5])['family_route_accounting']
    assert acc['pxdesign']['advisory_runtime_signals']['hard_ceiling_s'] == 86400

def test_route_ledger_excludes_observation_routes_and_paths():
    from trex.evidence import route_ledger as rl
    (results, spawning, candidates, batches, leases, _) = _ledger_campaign()
    obs = _cand('obs1', 'observation_af2', {'kind': 'mouse_refold', 'frozen': {'path': '/abs/x.pdb', 'file_sha256': 'ab'}})
    results.append(_rec('o1', 'observation_af2', 0.2, {'pLDDT': 80.0}))
    spawning['o1'] = obs
    built = rl.build(results, spawning, candidates, batches, leases)
    assert all((not r[0].startswith('observation_') for r in built['route_ledger']['routes'].values()))
    assert '/abs/' not in str(built['route_ledger'])


def test_route_ledger_retention_keep_and_core():
    from trex.llm import retention_policy as rp
    import inspect
    from trex.llm import context_packing as cp
    assert rp.classify('evidence.route_ledger').disposition == rp.KEEP
    assert '"route_ledger"' in inspect.getsource(cp._core_evidence)

def test_signature_lists_every_non_default_key_and_no_paths():
    from trex.evidence.route_identity import canonical_config_signature
    config = {f'k{i:02d}': i for i in range(12)}
    (config['sc_scale_noise'], config['temperature']) = (0.5, 0.05)
    sig = canonical_config_signature(config)
    assert 'sc_scale_noise=0.5' in sig and 'temperature=0.05' in sig and (',...' not in sig)
    assert 'k11=11' in sig
    assert 'k00=' not in canonical_config_signature(config, {'k00': 0})
    assert canonical_config_signature(config, {'k00': 0}).split('#')[1] == sig.split('#')[1]
    obs = {'kind': 'mouse_refold', 'protocol_id': 'p', 'frozen': {'path': '/abs/in.pdb', 'file_sha256': 'ab', 'reference_path': '/abs/ref.pdb'}}
    text = canonical_config_signature(obs)
    assert '/abs/' not in text and 'file_sha256=ab' in text and ('kind=mouse' in text) and ('protocol_id=p' in text)


def test_size_all_pass_axes_sent_once_by_name_and_shared_batch_counts(modern):
    from trex.decision_context import ALL_AXES_MET, compact_progress, share_closed_batch_counts
    passing = {'status': 'strict', 'structural_strict_hit': True, 'axes': {a: {'meets_target': True, 'gap_to_boundary': 0.0} for a in ('pLDDT', 'iPAE', 'binder_scRMSD')}}
    assert compact_progress(passing, modern=True)['axes'] == ALL_AXES_MET
    assert isinstance(compact_progress(passing)['axes'], dict)
    counts = {'dispatch_state': 'closed', 'valid_canonical_evaluation_complete': 16, 'form': 'closed_batch_counts'}
    batches = {'items': {'b1': dict(counts), 'b2': dict(counts), 'b3': {**counts, 'valid_canonical_evaluation_complete': 9}}}
    share_closed_batch_counts(batches)
    assert batches['items']['b1'] == {'form': 'closed_batch_counts', 'counts_ref': 'closed_counts_1'}
    assert batches['shared_counts']['closed_counts_1']['valid_canonical_evaluation_complete'] == 16
    assert batches['items']['b3']['valid_canonical_evaluation_complete'] == 9

def _rows_with(payload, value):
    import json
    hits = []

    def walk(o):
        if isinstance(o, dict):
            if value in json.dumps(o.get('metrics', {})) and 'structural_progress' in o:
                hits.append(o)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(payload)
    return hits

@pytest.mark.usefixtures('structural_campaign_profile')
@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_semantics_cases_on_final_packed_request(modern, monkeypatch, role):
    import json
    from trex.evidence import route_ledger as rl
    (requests, fk) = _final_requests(monkeypatch)
    request = requests[role]
    payload = json.loads(request['payload'])
    text = request['system'] + request['payload']
    assert len((request['system'] + request['payload']).encode()) <= 270000
    ev = payload['evidence']
    ledger = ev['route_ledger']
    px = rl.ledger_row(ledger, rl.route_id('pxdesign', fk))
    assert len(fk) >= 10 and px['config'] == fk and (px['config']['sc_scale_noise'] == 0.5)
    assert px['config']['temperature'] == 0.05
    assert px['launches']['running'] == 2
    rf = rl.ledger_row(ledger, rl.route_id('rfdiffusion3', {'num_samples': 16}))
    assert rf['launches'] == {'running': 1} and rf['finals'] == 0
    rv = ev.get('route_values')
    if isinstance(rv, dict) and rv.get('items'):
        assert rv['items'][0]['completed_evidence_status'] == 'untried'
        assert rv['items'][0]['execution_family_launches'] == {'running': 1}
    if role == 'planner':
        assert re.search('"reward_i_pae_weight":\\s*(\\{"[^}]*"initial":\\s*)?-1\\.0', text)
    assert 'diagnosis_outcomes' not in text and 'blocked_on' not in text and ('lever' not in request['payload'])
    assert 'exemplars' not in ev and 'parent_bound' not in request['payload']
    rows = _rows_with(payload, '88.8279')
    assert rows, 'the incident row is transmitted with its structural_progress'
    for row in rows:
        axes = row['structural_progress']['axes']
        assert axes['pLDDT']['meets_target'] is False and axes['iPAE']['meets_target'] is False

def test_wall_clock_window_names_and_scope(modern):
    """With a wall-clock window the names and the scope say hours of wall time."""
    from trex.decision_context import evidence_view
    ev = _windowed(recent_window_h=2.0, recent_allocated_worker_gpu_h=8.0)
    view = evidence_view(ev)
    assert view['allocated_worker_gpu_h_last2h'] == ev.recent_allocated_worker_gpu_h
    assert 'allocated_worker_gpu_h_last60_records' not in view
    scope = view['presentation']['statistics_scope']
    assert 'last 2 h of first collection time' in scope['recent_record_window']
    assert 'actual allocated worker GPU-h overlapping that same interval' in scope['recent_record_window']
    assert 'axis_stats' not in view

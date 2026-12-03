"""Complexa refinement cost is shown as evidence, never enforced.

Static per-family note (final-count formula, what enables refinement) in the capability notes;
measured seconds per refined final / per searched final and the lease floor at the family's initial
defaults in ``evidence.execution_realization.by_family[family].runtime_diagnostics``. Unknown values are null with a reason.
"""
from __future__ import annotations
import json
from dataclasses import replace
from pathlib import Path
import pytest
from trex.evidence import refinement_cost as rc
from trex.schemas import DispatchRecord

@pytest.fixture
def modern(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.setenv('TREX_COMPLEXA_MCTS_DEFAULT', 'paper_app_i4_v1')
    monkeypatch.setenv('TREX_COMPLEXA_REWARD_CONTRACT', 'confidence_reward')
    monkeypatch.delenv('TREX_COMPLEXA_MAX_BATCH_SIZE', raising=False)

from trex.tests.fixtures.refinement_cost_evidence import _caps, _launch  # noqa: F401


@pytest.mark.parametrize('text, expected', [('INFO Refined sample 22/32 in 121.0s\nINFO Refined sample 23/32 in 120.5s\nINFO Sample 24/32\n', [121.0, 120.5]), ('Refined sample 1/8 in sequence_hallucination.py:326\n   4967.3s\n', [4967.3]), ('Refined sample 1/12   sequence_hallucination.py:326\n   in 4932.7s\n', [4932.7]), ('\x1b[32mRefined sample 1/12\x1b[0m   sequence_hallucination.py:326\n   in 4932.7s\n', [4932.7]), ('Refined sample 3/2 in 5.0s\nRefined sample 1/4   x.py:1\n', [])])
def test_refined_sample_seconds_formats(tmp_path, text, expected):
    (tmp_path / 'worker.log').write_text(text)
    assert list(rc.refined_sample_seconds(tmp_path / 'worker.log')) == expected
    assert rc.refined_sample_seconds(tmp_path / 'missing.log') == ()

def test_static_model_and_final_count_formulas():
    assert rc.static_model('complexa_beam')['final_count_formula'] == 'nsamples * beam_width'
    assert rc.static_model('complexa_fk_steering')['final_count_formula'] == 'nsamples * beam_width'
    assert rc.static_model('complexa_best_of_n')['final_count_formula'] == 'nsamples * replicas'
    assert rc.static_model('complexa_mcts')['final_count_formula'] == 'nsamples'
    assert rc.static_model('proteinmpnn_redesign') is None
    defaults = {'nsamples': 4, 'beam_width': 4, 'replicas': 2}
    assert rc.final_count('complexa_beam', {}, defaults) == 16
    assert rc.final_count('complexa_beam', {'beam_width': 8}, defaults) == 32
    assert rc.final_count('complexa_best_of_n', {'nsamples': 16}, defaults) == 32
    assert rc.final_count('complexa_mcts', {}, defaults) == 4
    assert rc.final_count('complexa_beam', {}, {'nsamples': 4}) is None
    assert rc.final_count('proteinmpnn_redesign', {}, defaults) is None

def test_no_measurement_is_null_with_reason(modern):
    out = rc.build(_caps(evidence=False), [])
    assert set(out['families']) == set(rc.FINAL_COUNT_FACTORS)
    assert 'running_refinement_launches' not in out
    beam = out['families']['complexa_beam']
    assert beam['refinement_s_per_final'] == [] and beam['search_s_per_final'] == {'median': None, 'n': 0}
    assert 'n=0/null/[] = not measured yet' in out['meaning']
    assert 'receipt_launch_s_per_final' not in beam
    initial = beam['initial_defaults']
    assert initial['config'] == {'nsamples': 4, 'beam_width': 4} and initial['final_count'] == 16
    assert initial['refinement_enabled'] is False and initial['lease_floor_gpu_h'] is None
    assert initial['refinement_greedy'] == {'greedy_percentage': 1, 'n_greedy_iters': 15}
    assert rc.build({'proteinmpnn_redesign': {}}, []) == {}

def test_receipt_fallback_is_labelled(modern):
    out = rc.build(_caps(), [])['families']
    beam = out['complexa_beam']
    assert abs(beam['receipt_launch_s_per_final']['median'] - 1.062 * 3600 / 16) <= 0.05
    assert beam['receipt_launch_s_per_final']['n'] == 1
    assert beam['initial_defaults']['lease_floor_gpu_h'] == 1.062
    assert beam['initial_defaults']['lease_floor_gpu_h_if_refined'] == round(16 * (beam['receipt_launch_s_per_final']['median'] + 730.0) / 3600, 3)
    assert beam['initial_defaults']['refinement_basis'] == 'reference'
    mcts = out['complexa_mcts']
    assert mcts['initial_defaults']['refinement_enabled'] is True
    assert mcts['initial_defaults']['refinement_greedy'] == {'greedy_percentage': 5, 'n_greedy_iters': 15}
    assert mcts['receipt_launch_s_per_final']['n'] == 2
    assert mcts['initial_defaults']['lease_floor_gpu_h'] == round(4 * mcts['receipt_launch_s_per_final']['median'] / 3600, 3)
    assert 4.85 < mcts['initial_defaults']['lease_floor_gpu_h'] < 4.95
    assert 'refinement_basis' not in mcts['initial_defaults']

def test_campaign_measurements_by_greedy_setting(modern, tmp_path):
    records = [_launch(tmp_path, 'b1', 'complexa_beam', config={'refinement_algorithm': 'sequence_hallucination'}, gpu_h=16 * 300 / 3600, refined=[100.0] * 16), _launch(tmp_path, 'b2', 'complexa_beam', config={'beam_width': 8}, gpu_h=32 * 250 / 3600), _launch(tmp_path, 'b3', 'complexa_beam', config={}, gpu_h=9.0, rc_code=None), _launch(tmp_path, 'b4', 'complexa_beam', config={}, gpu_h=9.0, state_dispatch='other'), _launch(tmp_path, 'b5', 'complexa_beam', config={'refinement_algorithm': 'sequence_hallucination', 'greedy_percentage': 5.0}, gpu_h=3.0, refined=[3000.0, 3200.0], rc_code=-15), _launch(tmp_path, 'n1', 'complexa_best_of_n', config={}, gpu_h=8 * 25 / 3600)]
    out = rc.build(_caps(), records)
    beam = out['families']['complexa_beam']
    assert beam['refinement_s_per_final'] == [{'greedy_percentage': 1, 'n_greedy_iters': 15, 'median': 100.0, 'n': 16, 'launches': 1}, {'greedy_percentage': 5, 'n_greedy_iters': 15, 'median': 3100.0, 'n': 2, 'launches': 1}]
    assert beam['search_s_per_final']['median'] == 225.0 and beam['search_s_per_final']['n'] == 2
    assert 'receipt_launch_s_per_final' not in beam
    assert beam['initial_defaults']['lease_floor_gpu_h'] == round(16 * 225 / 3600, 3)
    assert beam['initial_defaults']['lease_floor_gpu_h_if_refined'] == round(16 * 325 / 3600, 3)
    assert beam['initial_defaults']['refinement_basis'] == 'campaign'
    bon = out['families']['complexa_best_of_n']
    assert bon['search_s_per_final']['median'] == 25.0
    assert all((g['pooled'] for g in bon['refinement_s_per_final'])) and len(bon['refinement_s_per_final']) == 2
    assert bon['initial_defaults']['lease_floor_gpu_h_if_refined'] == round(8 * 125 / 3600, 3)
    assert bon['initial_defaults']['refinement_basis'] == 'campaign_pooled'
    assert out['refinement_reference_s_per_final'][1]['greedy_percentage'] == 5
    fk = out['families']['complexa_fk_steering']
    assert fk['search_s_per_final']['median'] is None and 'receipt_launch_s_per_final' not in fk
    assert fk['initial_defaults']['lease_floor_gpu_h'] is None
    mcts = out['families']['complexa_mcts']
    assert mcts['initial_defaults']['refinement_enabled'] is True and mcts['initial_defaults']['lease_floor_gpu_h']

def _checkpoint(directory: Path, cid: str, *, planned: int, saved: int, started: float):
    phase_dir = directory / 'refinement_checkpoints' / 'p1'
    phase_dir.mkdir(parents=True)
    phase = {'candidate_id': cid, 'started_at': started, 'sample_count': planned}
    (phase_dir / 'phase.json').write_text(json.dumps(phase))
    for i in range(saved):
        (phase_dir / f'sample_{i:06d}.json').write_text(json.dumps({**phase, 'sample_index': i, 'completed_at': started + 700 * (i + 1)}))

def test_running_refinement_progress(modern, tmp_path):
    done = _launch(tmp_path, 'm0', 'complexa_mcts', config={'refinement_algorithm': 'sequence_hallucination', 'greedy_percentage': 5}, gpu_h=4 * 4000 / 3600, refined=[3000.0] * 4)
    run = _launch(tmp_path, 'm1', 'complexa_mcts', config={'refinement_algorithm': 'sequence_hallucination', 'greedy_percentage': 5}, gpu_h=1.0, rc_code=None, enabled=True, started=1000.0)
    search = _launch(tmp_path, 'b1', 'complexa_beam', config={'greedy_percentage': 1}, gpu_h=0.5, rc_code=None, enabled=True, started=1000.0)
    plain = _launch(tmp_path, 'b2', 'complexa_beam', config={}, gpu_h=0.5, rc_code=None, started=1000.0)
    _checkpoint(tmp_path / 'm1', 'm1', planned=4, saved=1, started=5000.0)
    _checkpoint(tmp_path / 'b1', 'other', planned=16, saved=16, started=5000.0)
    leases = {cid: {'dispatch_state': 'claimed', 'cap_gpu_h': 6.0, 'lease_expires_at': 30000.0} for cid in ('m1', 'b1', 'b2')}
    out = rc.build(_caps(), [done, run, search, plain], leases, now=10000.0)
    rows = {r['candidate_id']: r for r in out['running_refinement_launches']}
    assert set(rows) == {'m1', 'b1'} and out['running_refinement_launches_total'] == 2
    assert rows['m1'] == {'candidate_id': 'm1', 'family': 'complexa_mcts', 'phase': 'refinement', 'refined_finals_saved': 1, 'planned_finals': 4, 'greedy': {'greedy_percentage': 5, 'n_greedy_iters': 15}, 'elapsed_s': 9000.0, 'lease_remaining_s': 12600.0, 'est_remaining_refinement_s': 9000.0, 'est_basis': 'campaign'}
    assert rows['b1']['phase'] == 'search' and rows['b1']['refined_finals_saved'] == 0
    assert rows['b1']['planned_finals'] == 16
    assert rows['b1']['est_remaining_refinement_s'] == 16 * 730.0 and rows['b1']['est_basis'] == 'reference'
    out = rc.build(_caps(), [run], {'m1': {**leases['m1'], 'dispatch_state': 'claimed'}}, now=10000.0)
    m1 = out['running_refinement_launches'][0]
    assert m1['est_remaining_refinement_s'] == 3 * 3163.0 and m1['est_basis'] == 'reference'

def test_unknown_refinement_predicate_is_null(monkeypatch):
    monkeypatch.setenv('TREX_COMPLEXA_MCTS_DEFAULT', 'paper_app_i4_v1')
    monkeypatch.setenv('TREX_COMPLEXA_REWARD_CONTRACT', 'legacy_raw_v1')
    assert rc.refinement_enabled('complexa_mcts', {}) is None
    assert rc.refinement_enabled('complexa_beam', {'greedy_percentage': 5}) is True
    assert rc.refinement_enabled('complexa_beam', {}) is False

def test_static_note_is_modern_only(monkeypatch):
    from trex.execution.campaign_runtime import capability_notes_row, refinement_cost_model
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    assert refinement_cost_model('complexa_beam') is None
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    assert refinement_cost_model('complexa_beam')['final_count_formula'] == 'nsamples * beam_width'
    assert refinement_cost_model('proteinmpnn_redesign') is None
    row = capability_notes_row({'complexa_beam': {'refinement_cost_model': refinement_cost_model('complexa_beam')}})
    assert row['families']['complexa_beam']['refinement_cost_model']['refines']

def test_static_refinement_model_remains_a_capability_note():
    from trex.llm.context_packing import STATIC_CAPABILITY_NOTES
    assert 'refinement_cost_model' in STATIC_CAPABILITY_NOTES

def test_retired_top_level_cost_field_has_no_reader_or_stored_copy():
    from dataclasses import fields
    from trex.schemas import EvidenceSummary
    assert 'complexa_refinement_cost' not in {field.name for field in fields(EvidenceSummary)}

@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_fields_on_final_packed_request(modern, monkeypatch, tmp_path, role):
    """Both roles: the lease floors (failure summary) and the static formula (capability note) are
    transmitted in the final packed request, which stays within the 270,000 B ceiling; the summary
    keeps every measured value."""
    from trex import campaign_contract, planner, supervisor
    from trex.identity import digest
    from trex.llm.context_packing import pack_request
    from trex.tests.fixtures import prompt_growth as growth
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    context = growth.build_context(n_rows=200, n_decisions=12, n_cards=4)
    for (family, cap) in context['capabilities'].items():
        model = rc.static_model(family)
        if model is not None:
            cap['refinement_cost_model'] = model
    context['capability_snapshot_sha256'] = digest(context['capabilities'])
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    records = [_launch(tmp_path, 'b1', 'complexa_beam', config={'refinement_algorithm': 'sequence_hallucination'}, gpu_h=16 * 300 / 3600, refined=[761.3] * 16)]
    cost = rc.build(context['capabilities'], records)
    from dataclasses import fields
    from trex.schemas import EvidenceSummary
    base = growth.evidence(context)
    from trex.execution_diagnostics import with_runtime_diagnostics
    ev = replace(base, execution_realization=with_runtime_diagnostics(base.execution_realization, rc.by_family(cost)))
    if role == 'planner':
        body = json.loads(planner.build_user_prompt(ev, growth.active_cards(4), []))
    else:
        (hypotheses, cands) = growth.supervisor_inputs(context, families_per_card=2)
        body = json.loads(supervisor.build_user_prompt(ev, hypotheses, cands))
    request = pack_request(body, campaign_contract.system_prompt(role))
    text = request['system'] + request['payload']
    assert len(text.encode()) <= 270000
    payload = json.loads(request['payload'])
    assert 'complexa_refinement_cost' not in payload['evidence']
    expected = json.loads(json.dumps(rc.by_family(cost)))
    # execution_realization is report-only: the summary keeps every measured value and the
    # request carries each family's lease floor in the failure summary.
    stored = {family: ev.execution_realization['by_family'][family]['runtime_diagnostics'] for family in expected}
    assert json.loads(json.dumps(stored)) == expected
    assert stored['complexa_beam']['refinement_s_per_final'][0]['median'] == 761.3
    assert stored['complexa_beam']['meaning'] == rc.MEANING
    assert 'execution_realization' not in payload['evidence']
    floors = payload['evidence']['execution_failure_summary']['families']
    for family, entry in expected.items():
        defaults = entry.get('initial_defaults') or {}
        if defaults.get('lease_floor_gpu_h') is not None:
            assert floors[family]['lease_floor_gpu_h'] == [defaults['lease_floor_gpu_h'],
                                                           defaults.get('lease_floor_gpu_h_if_refined')], family
    assert 'lease_floor_gpu_h' in floors['complexa_beam']
    assert '"final_count_formula": "nsamples * beam_width"' in text or '"final_count_formula":"nsamples * beam_width"' in text
    assert 'nsamples * replicas' in text

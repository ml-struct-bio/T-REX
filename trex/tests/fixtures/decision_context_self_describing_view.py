"""Fixtures and helpers that ``test_decision_context_self_describing_view.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import ActionCandidate
from dataclasses import replace
from trex.tests.fixtures.selector import _evidence


def _windowed(**extra):
    fields = {'task_context': {'summary_ref': None}, 'recent_window_size': 60, 'recent_window_records': 60, 'near_miss_rows_recent': 7, 'near_miss_rows_total': 40, 'near_miss_clusters_total': 9}
    return replace(_evidence('productive'), **{**fields, **extra})


def _cand(cid, family, config=None, parent=None):
    from trex.schemas import ActionCandidate
    return ActionCandidate(candidate_id=cid, parent_result_id=parent, method_family=family, config_delta=dict(config or {}), hypothesis_refs=[])


STRICT = {'pLDDT': 92.0, 'iPAE': 0.15, 'binder_scRMSD': 1.0}


NEAR = {'pLDDT': 88.8279, 'iPAE': 0.2792, 'binder_scRMSD': 1.1836}


def _rec(rid, family, gpu_h, metrics=None, bins=None, parent_ids=None):
    from trex.schemas import ResultRecord
    return ResultRecord(result_id=rid, target_id='t', method_family=family, exit_status='ok', gpu_h=gpu_h, metrics=dict(metrics or {}),  artifacts={}, bins=dict(bins or {}), parent_ids=list(parent_ids or []))


def _canonical_L(row, profile='canonical_af2_binder_aligned'):
    """Complete a canonical score-conversion row with the bins a campaign's L evaluator writes
    (complete, primary, classified strict/valid_nonstrict from its metrics under ``profile``)."""
    from trex.success_criteria import is_strict_success
    if row.method_family != 'structure_refilter' or row.bins.get('refilter_role') != 'canonical_score_conversion':
        return row
    return replace(row, bins={**row.bins, 'observation_profile': profile, 'evaluation_status': 'complete',
                              'canonical_primary': 'true',
                              'canonical_evaluation_class': 'strict' if is_strict_success(row.metrics) else 'valid_nonstrict'})


def _ledger_campaign(canonical=None):
    """pxdesign launch (2 finals, 2 canonical L, one strict SU) + MPNN child of the strict parent (1 L, strict
    in the same SU cluster) + one running pxdesign launch with the same config + a queued RFD3 launch.

    ``canonical``: an observation profile; the L rows then carry that profile's complete canonical bins."""
    fk = {'beam_width': 4, 'n_branch': 4, 'nsamples': 4, 'nsteps': 400, 'reward_af2_model_nums': '0', 'sc_scale_noise': 0.5, 'temperature': 0.05, 'batch_size': 16, 'num_samples': 16, 'seed_offset': 3, 'step_checkpoint': 50}
    px = _cand('candidate_px1', 'pxdesign', fk)
    px2 = _cand('candidate_px2', 'pxdesign', fk)
    rfd = _cand('candidate_rf1', 'rfdiffusion3', {'num_samples': 16})
    mp = _cand('candidate_mp1', 'proteinmpnn_redesign', {'num_seqs': 8}, parent='d1')
    results = [_rec('d1', 'pxdesign', 1.0), _rec('d2', 'pxdesign', 1.0), _rec('L1', 'structure_refilter', 0.25, STRICT, {'refilter_source': 'd1', 'foldseek_su': 'c1', 'refilter_role': 'canonical_score_conversion'}), _rec('L2', 'structure_refilter', 0.25, NEAR, {'refilter_source': 'd2', 'refilter_role': 'canonical_score_conversion', 'foldseek_near_miss': 'n1'}), _rec('m1', 'proteinmpnn_redesign', 0.1, parent_ids=['d1']), _rec('L3', 'structure_refilter', 0.25, STRICT, {'refilter_source': 'm1', 'foldseek_su': 'c1', 'refilter_role': 'canonical_score_conversion'})]
    spawning = {'d1': px, 'd2': px, 'm1': mp}
    batches = {'candidate_px1': {'dispatch_state': 'closed', 'final_rows': 2, 'unique_sequences': 2, 'admitted_canonical_evaluations': 2, 'valid_canonical_evaluation_complete': 2, 'incomplete': 0}, 'candidate_px2': {'dispatch_state': 'claimed', 'final_rows': 0}, 'candidate_rf1': {'dispatch_state': 'reserved', 'final_rows': 0}, 'candidate_mp1': {'dispatch_state': 'closed', 'final_rows': 1, 'unique_sequences': 1, 'admitted_canonical_evaluations': 1, 'valid_canonical_evaluation_complete': 1, 'incomplete': 0}}
    leases = {'candidate_px1': {'charged_gpu_h': 2.0}, 'candidate_px2': {'charged_gpu_h': 0.5}}
    candidates = {c.candidate_id: c for c in (px, px2, rfd, mp)}
    if canonical is not None:
        results = [_canonical_L(row, canonical) for row in results]
    return (results, spawning, candidates, batches, leases, fk)


def _final_requests(monkeypatch):
    """Planner + Supervisor requests (pack_request: transmitted system + payload) over the synthetic structural
    growth fixture, with incident facts injected into the archived evidence and context."""
    import json
    from trex import campaign_contract, planner, supervisor
    from trex.evidence import route_ledger as rl
    from trex.llm.context_packing import pack_request
    from trex.structural_progress import progress
    from trex.tests.fixtures import prompt_growth as growth
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    context = growth.build_context(n_rows=200, n_decisions=12, n_cards=4)
    row = next((r for r in context['input_rows'] if r['metrics'].get('pLDDT') == 86.123456789))
    row['metrics'] = {**row['metrics'], **NEAR}
    row['structural_progress'] = progress(row)
    context['active_question_memory'][0]['dependencies'].append(row['ref'])
    from trex.identity import digest
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    (results, spawning, candidates, batches, leases, fk) = _ledger_campaign()
    candidates['candidate_px3'] = _cand('candidate_px3', 'pxdesign', fk)
    batches['candidate_px3'] = {'dispatch_state': 'claimed', 'final_rows': 0}
    batches['candidate_rf1'] = {'dispatch_state': 'claimed', 'final_rows': 0}
    built = rl.build(results, spawning, candidates, batches, leases)
    acc = built['family_route_accounting']
    acc['pxdesign'].update(canonical_L_evaluated=16)
    ev = growth.evidence(context)
    ev = replace(ev,  route_ledger=built['route_ledger'], family_route_accounting=acc, route_values=[{'scope': 'family', 'family': 'rfdiffusion3', 'status': 'untried', 'completions': 0}])
    out = {}
    body = json.loads(planner.build_user_prompt(ev, growth.active_cards(4), []))
    out['planner'] = pack_request(body, campaign_contract.system_prompt('planner'))
    (hypotheses, cands) = growth.supervisor_inputs(context, families_per_card=2)
    body = json.loads(supervisor.build_user_prompt(ev, hypotheses, cands))
    out['supervisor'] = pack_request(body, campaign_contract.system_prompt('supervisor'))
    return (out, fk)

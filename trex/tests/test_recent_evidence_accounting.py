"""Tests for recent-evidence reuse, route compute accounting, and normalized LLM-call
status.
"""
from __future__ import annotations
from trex.evidence.family_signals import FamilySignals
from unittest.mock import patch
from types import SimpleNamespace
from trex.evidence_reducer import _family_signals
from trex.live_tick import _llm_call_record
from trex.schemas import AxisStat, ResultRecord
from trex.tests.fixtures.recipe_extraction import _ac
import pytest
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401

# Bins of a complete, primary canonical L row under structural_campaign_profile's observation.
def _L(evaluation_class):
    return {'observation_profile': 'canonical_af2_binder_aligned', 'evaluation_status': 'complete', 'canonical_primary': 'true',
            'canonical_evaluation_class': evaluation_class, 'refilter_role': 'canonical_score_conversion'}


@pytest.mark.usefixtures('structural_campaign_profile', 'fake_generator')
def test_chained_rate_includes_failed_refold_route_cost():
    """A FAILED downstream refold still consumed GPU and is real route cost."""
    parent = ResultRecord(result_id='bc_parent', parent_ids=['bc_cand'], target_id='t', method_family='fake_generator',  metrics={},   gpu_h=2.0, exit_status='ok')
    strict_child = ResultRecord(result_id='refilter_ok', parent_ids=['chain_a', 'bc_parent'], target_id='t', method_family='structure_refilter',  metrics={'pLDDT': 95.0, 'iPAE': 0.15, 'binder_scRMSD': 0.8},   gpu_h=0.05, exit_status='ok',  bins={**_L('strict'), 'refilter_source': 'bc_parent', 'foldseek_su': 'FS_new'})
    failed_child = ResultRecord(result_id='refilter_fail', parent_ids=['chain_b', 'bc_parent'], target_id='t', method_family='structure_refilter',  metrics={'pLDDT': 70.0, 'iPAE': 0.5, 'binder_scRMSD': 3.0},   gpu_h=0.05, exit_status='ok',  bins={**_L('valid_nonstrict'), 'refilter_source': 'bc_parent', 'foldseek_su': 'FS_bad'})
    spawning = {'bc_parent': _ac('bc_cand', family='fake_generator', op='fake_generator_default', config={}), 'refilter_ok': _ac('chain_a', family='structure_refilter', op='af2_multimer', parent_result_id='bc_parent'), 'refilter_fail': _ac('chain_b', family='structure_refilter', op='af2_multimer', parent_result_id='bc_parent')}
    mh = _family_signals([parent, strict_child, failed_child], spawning)
    assert mh['fake_generator'].chained_strict_yield_su == 1
    assert mh['fake_generator'].chained_su_per_gpu_h == 1.0 / 2.1

def _call_record(fail_reason):
    return _llm_call_record('planner', tick_id='t1', cfg_model='m', prompt_text='p', raw_text='r', valid=False, fail_reason=fail_reason,  abstain=False, fallback=True, latency_s=0.1, usage={})
_PARSE_STATUS_CONTRACT = {'ok', 'parse_fail', 'schema_fail', 'timeout', 'call_error', 'no_hypotheses_or_candidates'}

def test_parse_status_producer_emits_clean_contract_tokens():
    """Each valid=False fail_reason yields a clean token in the declared set —
    split(':')[0] is sufficient (no parametrized tokens reach this path: abstain/
    low_confidence/empty_cards are returned with valid=True → 'ok')."""
    for (fr, expect) in [('call_error:TimeoutError:boom', 'call_error'), ('schema_fail:missing_field', 'schema_fail'), ('parse_fail', 'parse_fail'), ('no_hypotheses_or_candidates', 'no_hypotheses_or_candidates'), (None, 'parse_fail')]:
        rec = _call_record(fr)
        got = rec.parse_status
        assert got == expect
        assert rec.fail_reason == fr
        assert got in _PARSE_STATUS_CONTRACT, f'{got!r} drifted from schema Literal'

def test_parse_status_literal_matches_contract():
    """Resolved schema Literal must enumerate exactly the producer contract set."""
    from typing import get_args, get_type_hints
    from trex import schemas
    for record_type in (schemas.LLMCallRecord, schemas.LLMCallRecord):
        declared = set(get_args(get_type_hints(record_type)['parse_status']))
        assert declared == _PARSE_STATUS_CONTRACT, (declared, _PARSE_STATUS_CONTRACT)

def _refilter_strict(rid, parent_rid, fs, gpu_h=0.05):
    return ResultRecord(result_id=rid, parent_ids=['chain', parent_rid], target_id='t', method_family='structure_refilter',  metrics={'pLDDT': 95.0, 'iPAE': 0.15, 'binder_scRMSD': 0.8},   gpu_h=gpu_h, exit_status='ok',  bins={**_L('strict'), 'refilter_source': parent_rid, 'foldseek_su': fs})

def _bc_gen(rid, gpu_h=2.0):
    return ResultRecord(result_id=rid, parent_ids=['c'], target_id='t', method_family='fake_generator',  metrics={},   gpu_h=gpu_h, exit_status='ok')

def _reduce(all_results, window_results, spawning):
    from trex.evidence_reducer import reduce_evidence
    signals = {}
    evidence = reduce_evidence(_family_signals_out=signals, tick_id='tick005', target_id='t', target_class='tc', elapsed_wall_h=1.0, remaining_wall_h=40.0, pending_children=0, recorded_gpu_h_total=sum((r.gpu_h for r in all_results)), all_results=all_results, window_results=window_results, run_su_count=1, run_su_count_delta=1, duplicate_fraction=0.0, near_miss_count=0, top_bin_share=0.0,    spawning_actions=spawning)
    from trex.evidence.family_signals import SignalContext
    return SignalContext(evidence, signals)

@pytest.mark.usefixtures('structural_campaign_profile', 'fake_generator')
def test_chained_recent_populated_when_diagnostic_lane_productive_this_window():
    parent = _bc_gen('bc_parent', gpu_h=2.0)
    child = _refilter_strict('refilter_child', 'bc_parent', 'FS_new', gpu_h=0.05)
    spawning = {'bc_parent': _ac('c', family='fake_generator', op='fake_generator_default', config={}), 'refilter_child': _ac('chain_a', family='structure_refilter', op='af2_multimer', parent_result_id='bc_parent')}
    ev = _reduce([parent, child], [parent, child], spawning)
    mh = ev.family_signals['fake_generator']
    assert mh.chained_strict_yield_su == 1
    assert mh.chained_strict_yield_su_recent == 1
    assert mh.chained_su_per_gpu_h_recent == 1.0 / 2.05

@pytest.mark.usefixtures('structural_campaign_profile', 'fake_generator')
def test_chained_recent_is_none_when_lane_went_dry_but_lifetime_high():
    """Past chained successes need not imply recent productivity."""
    old_parent = _bc_gen('bc_old', gpu_h=2.0)
    old_chain = _refilter_strict('refilter_old', 'bc_old', 'FS_x', gpu_h=0.05)
    new_parent = _bc_gen('bc_new', gpu_h=2.0)
    spawning = {'bc_old': _ac('c0', family='fake_generator', op='fake_generator_default', config={}), 'refilter_old': _ac('chain_old', family='structure_refilter', op='af2_multimer', parent_result_id='bc_old'), 'bc_new': _ac('c1', family='fake_generator', op='fake_generator_default', config={})}
    all_results = [old_parent, old_chain, new_parent]
    window_results = [new_parent]
    ev = _reduce(all_results, window_results, spawning)
    mh = ev.family_signals['fake_generator']
    assert mh.chained_strict_yield_su == 1
    assert mh.chained_su_per_gpu_h is not None
    assert mh.chained_strict_yield_su_recent == 0
    assert mh.chained_su_per_gpu_h_recent is None


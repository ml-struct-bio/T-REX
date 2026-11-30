"""Capability whitelist for LLM-proposed config_delta values."""
from __future__ import annotations
import pytest
from trex.capability_registry import Capability, CapabilityRegistry, default_registry, validate_config_delta
from trex.schemas import AxisStat, EvidenceSummary, HypothesisCard

def _evidence(state: str='productive', *, axis_stats=None, diagnostic_metric_stats=None) -> EvidenceSummary:
    return EvidenceSummary(tick_id='t1', target_id='t', target_class='c', elapsed_wall_h=1, remaining_wall_h=10, completed_children=0, pending_children=0, recorded_gpu_h_total=1, recent_allocated_worker_gpu_h=1, strict_count=0,  run_su_count=0, run_su_count_delta=0, su_per_gpu_h_recent=None, duplicate_fraction=None, top_bin_share=None, axis_stats=axis_stats or {}, diagnostic_metric_stats=diagnostic_metric_stats or {}, joint_patterns=[], near_miss_count=0,      state_label=state, design_examples=[])

def _hyp(suggestions: dict | None=None, *, family: str='complexa_beam') -> HypothesisCard:
    return HypothesisCard(hypothesis_id='h1', tick_created=1, evidence_refs=['e1'], description='x', proposals=[{'method_family': family, 'config_delta': (suggestions or {}).get(family, {})} for family in [family]])

def test_validate_accepts_in_range_numeric():
    reg = default_registry()
    cap = reg.get('complexa_beam')
    (ok, reasons) = validate_config_delta(cap, {'beam_width': 8, 'n_branch': 4})
    assert ok, reasons

def test_validate_rejects_out_of_range():
    reg = default_registry()
    cap = reg.get('complexa_beam')
    (ok, reasons) = validate_config_delta(cap, {'beam_width': 100})
    assert not ok
    assert any(('out_of_range' in r for r in reasons))

def test_validate_rejects_unknown_param():
    reg = default_registry()
    cap = reg.get('complexa_beam')
    (ok, reasons) = validate_config_delta(cap, {'not_a_param': 0.5})
    assert not ok
    assert any(('unknown_param' in r for r in reasons))

def test_validate_empty_passes():
    reg = default_registry()
    cap = reg.get('complexa_beam')
    (ok, reasons) = validate_config_delta(cap, {})
    assert ok and (not reasons)


def _axis_stat(n: int, *, fail: int | None=None) -> AxisStat:
    fail = n if fail is None else fail
    return AxisStat(pass_count=max(0, n - fail), near_pass_count=0, fail_count=fail, median_raw=None, median_deficit=1.0 if fail else 0.0, calibration_status='provisional', n=n)


def test_default_complexa_budget_matches_executor_400_steps():
    """nsteps default aligned to the executor (400), so the prompt's default_budget
    matches what actually runs: 400*4*4*4 = 25600."""
    from trex.capability_registry import compute_eval_budget
    assert compute_eval_budget('complexa_beam', {}) == 25600

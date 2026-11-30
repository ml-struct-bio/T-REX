"""Current near-pass bounds, exact authored defaults, and explicit frozen policy overrides."""
from copy import deepcopy
from dataclasses import replace
import json
import math
import pytest

from trex.evaluation_policy import (baseline, legacy_baseline, resolve,
    from_document, validate_binding, validate_worker_binding, record_binding,
    record_policy, records_policy, is_default)
from trex.success_criteria import is_near_miss, is_strict_success


def metrics(p=85., i=8/31, r=1.7):
    return {"pLDDT": p, "iPAE": i, "binder_scRMSD": r}


@pytest.mark.parametrize("i", [7.5/31, 8/31, 8.55/31, 7/31 + .05])
def test_several_small_failures_are_current_near_misses(i):
    assert is_near_miss(metrics(i=i))
    assert not is_strict_success(metrics(i=i))


@pytest.mark.parametrize("value", [metrics(), metrics(p=85., i=7/31+.05, r=1.8),
    metrics(p=90., i=7/31, r=1.5), metrics(p=95., i=.1, r=1.8)])
def test_current_bounds_are_inclusive_without_relaxing_strict(value):
    assert is_near_miss(value)
    assert not is_strict_success(value)


@pytest.mark.parametrize("value", [metrics(p=84.999), metrics(i=(8.55+.001)/31),
    metrics(r=1.800001), metrics(p=50., i=6/31, r=1.2), metrics(p=80., i=6/31, r=1.2),
    metrics(p=95., i=.1, r=3.), metrics(p=92., i=.35, r=1.)])
def test_current_near_miss_excludes_every_out_of_margin_axis(value):
    assert not is_near_miss(value)


@pytest.mark.parametrize("value", [{}, metrics(p=True), metrics(i=math.nan),
    metrics(r=math.inf), metrics(i=6.), metrics(p=101.), metrics(r=-1.)])
def test_bad_or_wrong_unit_metrics_have_no_near_miss_credit(value):
    assert not is_near_miss(value)


def test_unbound_original_and_explicit_current_policy_keep_distinct_near_credit():
    selected=resolve('canonical_af2_binder_aligned')
    unbound={'bins':{},'metrics':metrics(p=50.,i=6/31,r=1.2)}
    bound={'bins':record_binding(selected),'metrics':deepcopy(unbound['metrics'])}
    before=deepcopy((unbound,bound))
    assert record_policy(unbound)==legacy_baseline()
    assert record_policy(bound)==baseline()
    assert baseline().near_miss_max_hard_fail_margin_multiplier==1.
    assert is_near_miss(unbound['metrics'],policy=record_policy(unbound))
    assert not is_near_miss(bound['metrics'],policy=record_policy(bound))
    assert records_policy([unbound])==legacy_baseline()
    assert records_policy([bound])==selected.values
    with pytest.raises(ValueError, match='different evaluation policies'):
        records_policy([unbound,bound])
    assert not is_default(selected) and is_default(None)
    assert record_binding(selected) and (unbound,bound)==before



@pytest.mark.parametrize("multiple", [2.,10.])
def test_frozen_multiplier_roundtrip_and_tamper_rejection(multiple):
    old=replace(resolve('canonical_af2_binder_aligned'), values=replace(baseline(),
        near_miss_max_hard_fail_margin_multiplier=multiple))
    document=old.document();before=deepcopy(document)
    parsed=from_document(document)
    assert parsed==old and parsed.document()==before and document==before
    assert parsed.values.near_miss_max_hard_fail_margin_multiplier==multiple
    damaged=deepcopy(document);damaged['near_miss_max_hard_fail_margin_multiplier']=1.
    with pytest.raises(ValueError, match='Frozen evaluation policy'):
        from_document(damaged)
    assert is_near_miss(metrics(p=80.,i=6/31,r=1.2), policy=parsed.values)
    if multiple==10.:
        assert is_near_miss(metrics(p=50.,i=6/31,r=1.2), policy=parsed.values)


def test_omitted_authored_policy_uses_current_agreed_default(tmp_path):
    config={'observation_profile':'canonical_af2_binder_aligned'}
    path=tmp_path/'controller.json'
    selected=resolve('canonical_af2_binder_aligned')
    path.write_text(json.dumps({**config, 'resolved_evaluation_policy': selected.document()}))
    assert validate_binding(config,'canonical_af2_binder_aligned')==selected
    assert validate_worker_binding('canonical_af2_binder_aligned',str(path))==selected
    assert not is_near_miss(metrics(p=50.,i=6/31,r=1.2),policy=selected.values)
    assert config=={'observation_profile':'canonical_af2_binder_aligned'}



def test_current_strict_predicates_keep_the_agreed_three_axis_gate():
    for value,expected in [(metrics(p=95.,i=6/31,r=1.2),True),(metrics(p=90.,i=7/31,r=1.5),False),(metrics(),False)]:
        assert is_strict_success(value,policy=baseline()) is expected



def test_unbound_measurements_use_current_near_rule_without_inventing_record_binding(monkeypatch):
    from trex.tests.fixtures.near_miss_generator_attribution import _live_like,_evidence
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE','structural_campaign')
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE','canonical_af2_binder_aligned')
    rows=_live_like();before=deepcopy(rows);evidence=_evidence(rows)
    assert evidence.resolved_evaluation_policy is None
    assert evidence.family_signals['pxdesign'].near_miss_yield==2
    assert rows==before



def test_current_bound_reduction_delivers_the_exact_current_policy(monkeypatch):
    from trex.tests.fixtures.near_miss_generator_attribution import _live_like, _evidence
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE','structural_campaign')
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE','canonical_af2_binder_aligned')
    selected=resolve('canonical_af2_binder_aligned')
    original=_live_like();before=deepcopy(original)
    rows=[replace(row,bins={**row.bins,**record_binding(selected)},
                  metrics={**row.metrics,'iPAE':8/31} if row.metrics.get('iPAE')==.4 else row.metrics)
          for row in original]
    frozen=deepcopy(rows)
    evidence=_evidence(rows)
    assert evidence.resolved_evaluation_policy==selected.document()
    assert evidence.family_signals['pxdesign'].near_miss_yield==2
    assert original==before and rows==frozen


def test_near_only_policy_change_preserves_official_strict_text():
    from trex.evaluation_policy import prompt_thresholds
    text='Official strict gate is pLDDT >= 90, iPAE <= 7/31, binder_scRMSD < 1.5.'
    assert prompt_thresholds(text,resolve('canonical_af2_binder_aligned'))==text


@pytest.mark.parametrize('case',['current','strict_override'])
def test_near_only_reduction_preserves_cfg_but_explicit_strict_policy_overrides(monkeypatch,case):
    from trex.tests.fixtures import near_miss_generator_attribution as fixture
    from trex.evidence_reducer import ReducerConfig, reduce_evidence
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE','structural_campaign')
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE','canonical_af2_binder_aligned')
    selected=(resolve('canonical_af2_binder_aligned',{'pLDDT':95.}) if case=='strict_override' else resolve('canonical_af2_binder_aligned'))
    rows=[replace(row,bins={**row.bins,**record_binding(selected)}) for row in fixture._live_like()]
    before=deepcopy(rows)
    cfg=ReducerConfig(pLDDT_threshold=80.)
    def configured(**kwargs):
        return reduce_evidence(**kwargs,cfg=cfg,policy=selected)
    monkeypatch.setattr(fixture,'reduce_evidence',configured)
    evidence=fixture._evidence(rows)
    # Four measured rows exceed80; none exceeds the explicit strict override95.
    assert evidence.axis_stats['pLDDT'].pass_count==(0 if case=='strict_override' else 4)
    assert cfg.pLDDT_threshold==80. and rows==before


@pytest.mark.parametrize('with_recorded_binding',[False,True])
def test_bare_current_values_reduce_without_inventing_a_profile(monkeypatch,with_recorded_binding):
    from trex.tests.fixtures import near_miss_generator_attribution as fixture
    from trex.evidence_reducer import reduce_evidence
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE','structural_campaign')
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE','canonical_af2_binder_aligned')
    selected=resolve('canonical_af2_binder_aligned')
    rows=([replace(row,bins={**row.bins,**record_binding(selected)}) for row in fixture._live_like()]
          if with_recorded_binding else [])
    before=deepcopy(rows)
    def configured(**kwargs):
        return reduce_evidence(**kwargs,policy=baseline())
    monkeypatch.setattr(fixture,'reduce_evidence',configured)
    evidence=fixture._evidence(rows)
    assert evidence.resolved_evaluation_policy==(selected.document() if with_recorded_binding else None)
    assert rows==before

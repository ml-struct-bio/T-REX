"""Resource policy preserves numeric settings and complete scheduler evidence."""

from dataclasses import replace

import pytest

from trex.archive import Archive
from trex.capability_registry import (
    default_registry,
    validate_config_delta,
)
from trex.evidence_reducer import build_route_values, route_component_key
from trex.schemas import DispatchRecord, RouteValueSummary
from trex.tests.fixtures.adaptive_timeout_and_backfill import (
    _chain_for_parent, _diagnostic_result, _generator_candidate, _route_value_evidence,
)


@pytest.mark.parametrize("key,value", [
    ("nsamples", 3.7), ("nsteps", float("nan")),
    ("reward_plddt_weight", float("nan")),
    ("reward_plddt_weight", float("inf")), ("nsamples", True),
    ("enable_greedy_optimization", 1),
])
def test_invalid_numeric_settings_never_survive_or_crash(key, value):
    cap = default_registry().get("complexa_beam")
    ok, reasons = validate_config_delta(cap, {key: value})
    assert not ok and reasons


def test_scheduler_keeps_all_routes_while_prompt_is_bounded(monkeypatch):
    results, actions = [], {}
    for i in range(40):
        action = _generator_candidate(f"gen{i}", "boltzgen", {"budget": i + 1})
        result = _diagnostic_result(f"r{i}", "boltzgen", action.candidate_id)
        actions[result.result_id] = action
        results.append(result)
    rows = build_route_values(results, results, actions)
    assert len([r for r in rows if r.scope == "route"]) == 40


@pytest.mark.parametrize("status,metrics,valid", [
    ("ok", {"pLDDT": 50.0, "iPAE": 0.8, "binder_scRMSD": 9.0}, 1),
    ("timeout", {}, 0),
    ("ok", {"pLDDT": 90.0}, 0),
    ("ok", {"pLDDT": float("nan"), "iPAE": 0.2, "binder_scRMSD": 1.0}, 0),
])
def test_canonical_sample_count_excludes_infrastructure_failure(status, metrics, valid):
    from trex.schemas import ResultRecord
    gen = _generator_candidate("g", "boltzgen", {"budget": 4})
    parent = _diagnostic_result("p", "boltzgen", gen.candidate_id)
    child = _chain_for_parent("chain_c", parent.result_id)
    result = ResultRecord(
        result_id="scored", parent_ids=[child.candidate_id, parent.result_id],
        target_id="t", method_family="structure_refilter", 
        metrics=metrics,  
        gpu_h=0.1, exit_status=status,
        bins={"refilter_role": "canonical_score_conversion", "refilter_source": parent.result_id},
    )
    rows = build_route_values([parent, result], [parent, result], {parent.result_id: gen, result.result_id: child})
    for row in (r for r in rows if r.action_family == "boltzgen"):
        assert row.canonical_score_conversion_count == 1
        assert row.canonical_score_conversion_valid_count == valid
        assert row.canonical_score_conversion_incomplete_count == 1 - valid
        assert row.canonical_refilter_gpu_h == 0.1
        assert row.new_su == 0

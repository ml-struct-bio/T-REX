"""Shared goal allocation removes pilot quotas while preserving real authority."""
import copy
import time

import pytest

from trex.execution.tranches import TrancheLedger, _protected
from trex.identity import digest
from trex.proton.budget import pilot_level_budget_receipt
from trex.proton.contracts import arm_key, paired_arms
from trex.proton.registry import stage_cap_check
from trex.tests.fixtures.sequence_tranches import make_ledger, reserve


from trex.tests.fixtures.simple_controller_goal_budget import shared_ledger  # noqa: F401


def launch(index):
    group = digest(['group', index])
    return {'candidate_id': f'goal_{index}', 'native_cap_gpu_h': .2,
            'lease_expires_at': time.time() + 3600,
            'paired_contract': {'comparison_group_id': group,
                'design_keys': [arm_key(group, a) for a in paired_arms()],
                'cpu_cap_core_h': .8, 'stage': 'A', 'family': 'H',
                'origin_parent_key': digest(['parent', index])}}


def test_shared_budget_has_no_protected_fraction_or_cumulative_pilot_quota(tmp_path):
    ledger = shared_ledger(tmp_path)
    assert _protected(ledger.read()) == 0
    ledger.reserve_wave(request_id='whole_wave', launches=[launch(i) for i in range(25)])
    state = ledger.read()
    assert len(state['batches']) == 25  # 200 arms; no parent/output quota applies
    assert ledger.summary()['ph_spent_plus_committed']['gpu_h'] > 1  # no 10% pH ceiling applies
    with pytest.raises(ValueError):
        ledger.reserve_wave(request_id='too_much', launches=[{**launch(30), 'native_cap_gpu_h': 2.}])
    assert ledger.read() == state
    with pytest.raises(ValueError):
        ledger.reserve_wave(request_id='replay_group', launches=[{**launch(0), 'candidate_id': 'duplicate'}])
    assert ledger.read() == state


def test_shared_budget_does_not_hold_unused_goal_resources_from_core(tmp_path):
    ledger = shared_ledger(tmp_path)
    reserve(ledger, 'core', native_cap_gpu_h=9., native_max_outputs=1)
    assert _protected(ledger.read()) == 0
    assert ledger.read().get('ph_reservation_release') is None
    with pytest.raises(ValueError):
        ledger.reserve_wave(request_id='extra', launches=[{**launch(1), 'native_cap_gpu_h': 2.}])
    stopped = ledger.stop_generation(request_id='stop', evidence_sha256=digest('stop'))
    assert stopped['campaign_stop_requested'] and stopped['ph_reservation_release'] is None


def test_historical_paired_contract_retains_identity_without_stage_gates(tmp_path):
    ledger = shared_ledger(tmp_path)
    bad = copy.deepcopy(launch(0))
    bad['paired_contract']['design_keys'].pop()
    with pytest.raises(ValueError, match='eight frozen arms'):
        ledger.reserve_wave(request_id='partial', launches=[bad])
    assert stage_cap_check([], parent_key='p', family='H+D')['allowed']
    registered = [{'origin_parent_key': 'p', 'family': 'H', 'stage': 'A'}]
    assert stage_cap_check(registered, parent_key='p', family='H+D')['allowed']
    assert stage_cap_check(registered, parent_key='p', family='H')['allowed']


def test_shared_preparation_forecast_has_no_parent_or_output_target(tmp_path):
    ledger = shared_ledger(tmp_path)
    receipt = pilot_level_budget_receipt(ledger.read(), parents=9, native_gpu_cap_h_per_block=.001,
                                         native_cpu_cap_core_h_per_block=.001)
    assert receipt['parents_planned'] == 9 and receipt['planned_blocks'] == 27
    assert receipt['stage_A_parent_goal'] is None and receipt['stage_A_output_cap'] is None
    assert receipt['stage_A_plus_B_output_cap'] is None and receipt['parent_shortfall'] is None
    assert receipt['admission_possible'] and receipt['arms_dropped'] == 0


def test_shared_limits_cannot_silently_change_or_add_goal_quota(tmp_path):
    ledger = shared_ledger(tmp_path)
    limits = ledger.read()['ph_limits']
    with pytest.raises(ValueError, match='whole-campaign'):
        ledger.configure_ph({**limits, 'gpu_h': 1., 'max_gpu_fraction': .1}, L_cpu_threads=4)
    with pytest.raises(ValueError, match='frozen'):
        ledger.configure_ph({k: v for k, v in limits.items() if k != 'scope'} | {
            'gpu_h': 1., 'max_gpu_fraction': .1}, L_cpu_threads=4)


@pytest.mark.parametrize("common,scope,selected", [
    (True, "campaign", True), (False, "campaign", True),
    (False, "pilot", True), (True, None, False),
])
def test_decision_input_describes_actual_goal_budget(common, scope, selected):
    from types import SimpleNamespace
    from trex.campaign_profiles import STRUCTURAL_GOAL_PROFILE
    from trex.execution.campaign_runtime import decision_focus
    limits = None if scope is None else {"scope": scope, "gpu_h": 10 if scope == "campaign" else 1}
    ledger = {"total_gpu_h": 10., "spent_gpu_h": 2., "reserved_gpu_h": 3.,
              "ph_limits": limits, "ph_spent_plus_committed": {"gpu_h": .25},
              "batches": {}, "barrier": {"blocks_planning": False}}
    context = {"profile": STRUCTURAL_GOAL_PROFILE if common else "structural_campaign",
               "detail_refs": [], "evaluation_state": ledger,
               "parent_supply": {"lane_status": "available"},
               "capabilities": {"method": {"executable": True},
                   **({"proton_pottsmpnn_redesign": {"executable": True}} if selected else {})},
               "supply_signals": {"ph": {"PH_admissible_parents": {"status": "measured"}}},
               "goal": {"secondary_goals": ([{"id": "condition", "description": "Compare the configured conditions.",
                   "tools": ["proton_pottsmpnn_redesign"]}] if selected else [])}}
    adapter = SimpleNamespace(config={"proton": {"limits": limits} if selected else None,
                                     "canonical_evaluation_attempt_cap_s": 60, "evaluation_tranche_size": 8})
    before = copy.deepcopy(context)
    focus = decision_focus(adapter, SimpleNamespace(), context, scan=False)
    protected = scope == "pilot"
    key = "remaining_gpu_h" if protected else "remaining_unreserved_GPU_h"
    assert focus["resources"][key] == 5.
    assert ("protected unused pH" in focus["affordable_options"]["reservation_rule"]) == protected
    assert ("ph_limits" in focus["resources"]) == selected
    if selected:
        assert focus["resources"]["ph_limits"] == limits
    assert context == before

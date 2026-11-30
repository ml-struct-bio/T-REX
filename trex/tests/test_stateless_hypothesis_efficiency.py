"""Hypothesis bookkeeping removal must retain actual operational cost evidence."""
from trex.tests.fixtures.goal_patch import patch_configured
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from trex import campaign_objective, planner, supervisor
from trex.identity import digest
from trex.llm.context_packing import (
    _core_task_context, _core_evidence, _core_minimum, _core_emergency, pack_request,
)
from trex.schemas import to_jsonable
from trex.tests.fixtures import prompt_growth as growth


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_real_time_idle_and_yield_evidence_survives_both_roles_and_every_core_level(monkeypatch, role):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    patch_configured(monkeypatch, lambda *args: {'profile': campaign_objective.PROFILE})
    # build_context indexes 40 canonical admissions and 8 decision rejections.
    context = growth.build_context(n_rows=80, n_decisions=8, n_failing=0, n_open=1,
        n_cards=2, n_groups=0, n_plans=0, n_admitted=0)
    active = {'items': [
        {'candidate_id': f'live-{i}', 'method_family': 'rfd4_proteina' if i < 3 else 'proton_potts_mpnn',
         'started_at': 1700000000. + i, 'elapsed_s': 900. + i,
         'elapsed_worker_gpu_h': (900. + i) / 3600. if i < 3 else 0.,
         'native_progress': {'status': 'unavailable', 'eta_s': None,
             'meaning': 'No verified native ETA is available; elapsed allocation time is recorded. ' * 2}}
        for i in range(4)]}
    utilization = {'busy_fraction': .75, 'idle_gpu_h_by_cause': {'planning': .5, 'waiting_for_evaluation': 1.}}
    context.update(active_work=active, utilization=utilization, allocation_remaining_wall_s=36000.)
    context['context_sha256'] = digest({k: v for k, v in context.items() if k != 'context_sha256'})
    family = next(iter(growth.GENERATORS))
    route = {'profile': 'route_ledger_v1',
        'columns': ['family', 'native_gpu_h', 'canonical_evaluation_gpu_h', 'owned_su'],
        'routes': {'measured-route': [family, 2.5, 1.5, 2]}}
    family_cost = {'native_gpu_h': 2.5, 'canonical_evaluation_gpu_h': 1.5, 'su_per_route_gpu_h': .5}
    evidence = replace(growth.evidence(context), elapsed_wall_h=2., remaining_wall_h=10.,
        run_su_count=12, run_su_count_delta=2, su_per_gpu_h_recent=1.25, recent_window_h=2.,
        recorded_gpu_h_total=4.5, recent_allocated_worker_gpu_h=1.6, run_su_per_recorded_gpu_h_total=12 / 4.5,
        worker_wall_gpu_count=3., allocated_worker_gpu_h_total=6., run_su_per_allocated_worker_gpu_h_total=2.,
        gpu_h_since_last_su=.75, route_ledger=route, family_route_accounting={family: family_cost})
    hypotheses, candidates = growth.supervisor_inputs(context, n_cards=1, families_per_card=1)
    if role == 'planner':
        body = json.loads(planner.build_user_prompt(evidence, [to_jsonable(hypotheses[0])], []))
        system = planner.planner_system_prompt()
    else:
        body = json.loads(supervisor.build_user_prompt(evidence, hypotheses, candidates))
        system = supervisor.supervisor_system_prompt()

    def retained(value):
        task, measured = value['task_context'], value['evidence']
        assert task['active_work'] == active
        assert task['utilization'] == utilization
        assert task['allocation_remaining_wall_s'] == 36000.
        for key, expected in {
            'elapsed_wall_h': 2., 'remaining_wall_h': 10., 'run_su_count': 12,
            'new_su_per_gpu_h_last2h': 1.25, 'allocated_worker_gpu_h_last2h': 1.6,
            'recorded_gpu_h_total': 4.5, 'run_su_per_recorded_gpu_h_total': 12 / 4.5,
            'worker_wall_gpu_count': 3., 'allocated_worker_gpu_h_total': 6.,
            'run_su_per_allocated_worker_gpu_h_total': 2., 'gpu_h_since_last_su': .75,
        }.items():
            assert measured[key] == expected
        displayed_route = {**route, 'columns': [
            'canonical_evaluation_gpu_h' if column == 'canonical_evaluation_gpu_h' else column
            for column in route['columns']]}
        assert measured['route_ledger'] == displayed_route
        assert measured['route_ledger']['routes'] == route['routes']
        for key, expected in family_cost.items():
            public_key = 'canonical_evaluation_gpu_h' if key == 'canonical_evaluation_gpu_h' else key
            assert measured['family_route_accounting'][family][public_key] == expected
        assert measured['allocation_objective'] == 'canonical_SU_per_live_worker_wall_GPUh'
        assert 'serving GPU reported separately' in measured['allocation_cost_scope']

    retained(body)
    request = pack_request(body, system)  # Production ceiling; no test budget increase.
    retained(json.loads(request['payload']))
    core = deepcopy(body)
    assert _core_task_context(core)
    assert _core_evidence(core)
    retained(core)
    assert _core_minimum(core)
    retained(core)
    assert _core_emergency(core)
    retained(core)

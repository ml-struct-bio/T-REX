"""One authored goal reaches structural roles and evidence without changing credit."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from trex import campaign_contract
pass

from trex.campaign_objective import PROFILE, configured


from trex.tests.fixtures.su_primary_goal import goal  # noqa: F401


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_both_roles_and_snapshot_share_goal(goal, role):
    prompt = campaign_contract.system_prompt(role)
    spec = campaign_contract.specification()['campaign_goal']
    assert spec['profile'] == PROFILE and spec['source_sha256'] == goal[1]
    assert not spec['beyond_threshold_bonus']
    assert 'Maximize canonical strict-and-unique structures per live worker-wall' in prompt
    assert 'not the sole allocation objective' not in prompt
    assert 'better pLDDT' in prompt


def test_exact_hash_and_target_binding(goal):
    with pytest.raises(ValueError, match='bound'):
        configured('wrong-target')
    goal[0].write_text(goal[0].read_text() + '\n')
    with pytest.raises(ValueError):
        configured()




def test_no_fallback_to_process_cost_and_core_retention(goal):
    from trex.decision_context import evidence_view
    from trex.llm.context_packing import _core_evidence
    from trex.tests.fixtures.selector import _evidence
    ev = replace(_evidence('productive'), target_id='TRIMER_SITE_LOWER',
                 run_su_count=4, recorded_gpu_h_total=2., allocated_worker_gpu_h_total=8.,
                 worker_wall_gpu_count=4, run_su_per_allocated_worker_gpu_h_total=.5)
    view = evidence_view(ev)
    assert view['allocated_worker_gpu_h_total'] == 8.
    assert view['run_su_per_allocated_worker_gpu_h_total'] == .5
    out = {'evidence': view}
    _core_evidence(out)
    assert out['evidence']['allocated_worker_gpu_h_total'] == 8.
    assert out['evidence']['allocation_objective'] == 'canonical_SU_per_live_worker_wall_GPUh'
    missing = evidence_view(replace(ev, allocated_worker_gpu_h_total=None,
                                    run_su_per_allocated_worker_gpu_h_total=None))
    assert missing['allocated_worker_gpu_h_total'] is None
    assert missing['run_su_per_allocated_worker_gpu_h_total'] is None


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_final_packed_role_goal(goal, monkeypatch, role):
    from trex.tests.fixtures.decision_context_self_describing_view import _final_requests
    requests, _ = _final_requests(monkeypatch)
    body = json.loads(requests[role]['validation_payload'])
    assert body['task_context']['goal']['profile'] == (PROFILE)
    assert 'allocated_worker_gpu_h_total' in body['evidence']
    assert 'not the sole allocation objective' not in requests[role]['system']


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
@pytest.mark.parametrize('priorities', [[], ['human binding only'],
    ['mouse cross-reactivity first', 'pH selectivity second']])
def test_changed_biological_goals_reach_final_role_input(goal, monkeypatch, role, priorities):
    """New-run guidance is authored data; no fixed pH/mouse priorities are added."""
    from trex.tests.fixtures.decision_context_self_describing_view import _final_requests
    data = json.loads(goal[0].read_text())
    goals = [{'id': f'endpoint_{i}', 'description': text} for i, text in enumerate(priorities)]
    data['objectives']['secondary_goals'] = goals
    goal[0].write_text(json.dumps(data))
    sha = hashlib.sha256(goal[0].read_bytes()).hexdigest()
    monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256', sha)
    requests, _ = _final_requests(monkeypatch)
    body = json.loads(requests[role]['validation_payload'])
    actual = body['task_context']['goal']
    assert actual['secondary_goals'] == goals
    assert actual['source_sha256'] == sha
    assert actual['profile'] == (PROFILE)
    assert actual['beyond_threshold_bonus'] is False


@pytest.mark.parametrize('values', [(90., 7/31, 1.49), (99., .01, .1)])
def test_modern_strict_saturates_without_discarding_metrics(values, structural_campaign_profile):
    from trex.structural_progress import progress
    from trex.tests.fixtures.structural_progress import canonical
    row = canonical(*values)
    row['bins']['observation_profile'] = 'canonical_af2_binder_aligned'
    view = progress(row)
    assert view['structural_strict_hit'] and not view['beyond_threshold_bonus']
    assert all(x['gap_to_boundary'] == 0 for x in view['axes'].values())
    assert tuple(row['metrics'].values()) == values

"""Read-only cost arithmetic; no scheduling, success or method preference policy."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from trex.evidence.route_ledger import _recorded_unit_costs, build
from trex.identity import digest
from trex.tests.fixtures.decision_context_self_describing_view import _ledger_campaign, _rec
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401


def test_observed_batch_vs_output_cost_error():
    records = ([_rec(f'r{i}', 'rfdiffusion3', .0414 / 8) for i in range(8)]
               + [_rec(f'e{i}', 'esmfold2_design', .4863 / 4) for i in range(4)])
    accounting = build(records, {}, {}, {})['family_route_accounting']
    r = accounting['rfdiffusion3']['recorded_unit_costs']
    e = accounting['esmfold2_design']['recorded_unit_costs']
    assert r['native_ok_records'] == 8 and e['native_ok_records'] == 4
    assert r['native_gpu_h_per_ok_record'] == pytest.approx(.005175)
    assert e['native_gpu_h_per_ok_record'] == pytest.approx(.121575)
    assert e['native_gpu_h_per_ok_record'] / r['native_gpu_h_per_ok_record'] == pytest.approx(23.492753623)


@pytest.mark.parametrize('bad_cost', [None, True, '0.1', -1, float('nan'), float('inf')])
@pytest.mark.parametrize('bad_is_l', [False, True])
def test_missing_invalid_cost_blocks_only_affected_ratio(bad_cost, bad_is_l):
    rows = [(_rec('native', 'rfdiffusion3', .2), False),
            (_rec('L', 'structure_refilter', .3), True),
            (_rec('bad', 'structure_refilter' if bad_is_l else 'rfdiffusion3', bad_cost), bad_is_l)]
    value = _recorded_unit_costs(rows)
    prefix = 'canonical_L' if bad_is_l else 'native'
    assert value[prefix + '_missing_cost_records'] == 1
    assert value['canonical_L_gpu_h_per_record' if bad_is_l else 'native_gpu_h_per_ok_record'] is None
    assert value['native_gpu_h_per_ok_record' if bad_is_l else 'canonical_L_gpu_h_per_record'] == (.2 if bad_is_l else .3)
    json.dumps(value, allow_nan=False)


def test_failures_costs_are_included_pending_is_not_a_failed_result():
    results, spawning, candidates, batches, leases, _ = _ledger_campaign()
    results += [replace(_rec('fail', 'pxdesign', .4), exit_status='timeout'),
                replace(_rec('Lf', 'structure_refilter', .1,
                    bins={'refilter_source': 'd1', 'refilter_role': 'canonical_score_conversion'}), exit_status='timeout')]
    spawning['fail'] = candidates['candidate_px1']
    acc = build(results, spawning, candidates, batches, leases)['family_route_accounting']
    px = acc['pxdesign']['recorded_unit_costs']
    assert px['native_ok_records'] == 2
    assert px['native_gpu_h_per_ok_record'] == pytest.approx(2.4 / 2)
    assert px['canonical_L_records'] == 3
    assert px['canonical_L_gpu_h_per_record'] == pytest.approx(.6 / 3)
    queued = acc['rfdiffusion3']['recorded_unit_costs']
    assert queued['native_ok_records'] == 0
    assert queued['native_gpu_h_per_ok_record'] is None
    assert queued['canonical_L_gpu_h_per_record'] is None


def test_advisory_and_unattributed_evaluations_do_not_enter_denominators():
    records = [_rec('r', 'rfdiffusion3', .1),
               _rec('fast', 'observation_esmfold2_fast', 20),
               _rec('advisory', 'structure_refilter', 30,
                    bins={'refilter_source': 'r', 'refilter_role': 'parent_model_refold'}),
               _rec('orphan', 'structure_refilter', 40,
                    bins={'refilter_source': 'absent', 'refilter_role': 'canonical_score_conversion'})]
    acc = build(records, {}, {}, {})['family_route_accounting']
    assert list(acc) == ['rfdiffusion3']
    assert acc['rfdiffusion3']['recorded_unit_costs']['native_gpu_h_per_ok_record'] == .1
    assert acc['rfdiffusion3']['recorded_unit_costs']['canonical_L_records'] == 0


def test_zero_cost_is_known_zero_and_overflow_is_unavailable():
    assert _recorded_unit_costs([(_rec('n', 'rfdiffusion3', 0.), False)])['native_gpu_h_per_ok_record'] == 0
    assert _recorded_unit_costs([])['native_gpu_h_per_ok_record'] is None
    assert _recorded_unit_costs([(_rec(str(i), 'rfdiffusion3', 1e308), False)
                                 for i in range(2)])['native_gpu_h_per_ok_record'] is None


def test_concurrent_reads_multiple_workers_and_campaigns_do_not_share_state():
    # Two workers each used one GPU for two hours; their per-record charges
    # already sum to four GPU-h. Never multiply by campaign GPU count again.
    records = [_rec(f'w{w}r{i}', 'rfdiffusion3', 2 / 4) for w in range(2) for i in range(4)]
    original = deepcopy(records)
    def read(scale):
        rows = [replace(r, gpu_h=r.gpu_h * scale) for r in records]
        return build(rows, {}, {}, {})['family_route_accounting']['rfdiffusion3']
    scales = [1, 3, 0, 2] * 4
    with ThreadPoolExecutor(max_workers=4) as pool:
        values = list(pool.map(read, scales))
    for scale, value in zip(scales, values):
        assert value['native_gpu_h'] == 4 * scale
        assert value['recorded_unit_costs']['native_gpu_h_per_ok_record'] == .5 * scale
    assert records == original


@pytest.mark.parametrize('profile', ['structural_campaign'])
@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_derived_costs_reach_both_packed_role_inputs(profile, role, monkeypatch, target_campaign):
    from trex import campaign_contract, planner, supervisor
    from trex.llm.context_packing import pack_request
    from trex.tests.fixtures import prompt_growth as growth
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    if profile == 'structural_campaign':
        target_campaign(name='TRIMER_SITE_LOWER')
    context = growth.build_context(n_rows=100, n_decisions=8, n_cards=4)
    context['profile'] = profile
    context['context_sha256'] = digest({k: v for k, v in context.items() if k != 'context_sha256'})
    records, spawning, candidates, batches, leases, _ = _ledger_campaign()
    accounting = build(records, spawning, candidates, batches, leases)
    ev = replace(growth.evidence(context), family_route_accounting=accounting['family_route_accounting'],
                 route_ledger=accounting['route_ledger'])
    if role == 'planner':
        body = json.loads(planner.build_user_prompt(ev, growth.active_cards(2), []))
    else:
        cards, proposals = growth.supervisor_inputs(context, families_per_card=2)
        body = json.loads(supervisor.build_user_prompt(ev, cards, proposals))
    packed = pack_request(body, campaign_contract.system_prompt(role))
    view = json.loads(packed['validation_payload'])['evidence']
    assert view['family_route_accounting']['pxdesign']['recorded_unit_costs'] == accounting['family_route_accounting']['pxdesign']['recorded_unit_costs']
    assert 'not campaign efficiency or a forecast' in view['presentation']['statistics_scope']['recorded_unit_costs']


def test_route_table_reports_failure_axes_and_launch_completion():
    """The single route table carries failure next to success: which strict axes the
    evaluated non-strict L rows fail, GPU-h of launches that ended without finals, and the
    median GPU-h of launches that ended with finals (lease sizing)."""
    from trex.evidence.route_ledger import ledger_row, failed_strict_axes
    results, spawning, candidates, batches, leases, _ = _ledger_campaign()
    # A third pxdesign launch of the same route ended with no final after 0.7 GPU-h.
    candidates['candidate_px3'] = replace(candidates['candidate_px2'], candidate_id='candidate_px3')
    batches['candidate_px3'] = {'dispatch_state': 'closed', 'final_rows': 0}
    leases['candidate_px3'] = {'charged_gpu_h': 0.7}
    ledger = build(results, spawning, candidates, batches, leases)['route_ledger']
    px = next(ledger_row(ledger, rid) for rid in ledger['routes'] if ledger_row(ledger, rid)['family'] == 'pxdesign')
    near = next(r for r in results if r.result_id == 'L2')
    assert px['canonical_evaluation_failed_axes'] == {axis: 1 for axis in failed_strict_axes(near)} and px['canonical_evaluation_failed_axes']
    assert px['launches']['closed_without_finals'] == 1
    assert px['closed_without_finals_gpu_h'] == pytest.approx(0.7)
    assert px['median_completed_launch_gpu_h'] == pytest.approx(2.0)
    strict = next(r for r in results if r.result_id == 'L1')
    assert failed_strict_axes(strict) == ()


def test_routes_below_the_cap_are_counted_and_summed():
    """The route table shows at most CAPS['routes'] rows; the rest are counted and summed.
    The archived ledger keeps every route; the cap is applied by the LLM view (rl.view)."""
    from trex.evidence import route_ledger as rl
    from trex.llm.context_blocks import CAPS
    results, spawning, candidates, batches, leases, _ = _ledger_campaign()
    full = build(results, spawning, candidates, batches, leases)['route_ledger']
    before = deepcopy(full)
    shown = rl.view(full, CAPS['routes'])
    assert CAPS['routes'] == 24 and 'omitted_routes' not in full
    assert shown['routes'].keys() == full['routes'].keys()
    for rid in full['routes']:
        expected = rl.ledger_row(full, rid)
        if expected.get('operator_id') is None:
            expected.pop('operator_id', None)
        assert rl.ledger_row(shown, rid) == expected
    assert full == before
    capped = rl.view(full, 1)
    assert capped['shown'] == 1 and capped['total'] == full['total'] >= 2
    omitted = capped['omitted_routes']
    rest = [rl.ledger_row(full, rid) for rid in full['routes'] if rid not in capped['routes']]
    assert omitted['routes'] == len(rest) == full['total'] - 1
    assert omitted['launches'] == sum(sum(r['launches'].values()) for r in rest)
    for column in rl.OMITTED_SUM_COLUMNS:
        if column == "route_gpu_h" and any(r[column] is None for r in rest):
            # A closed launch without its recorded charge makes this total unknown.
            assert omitted[column] is None
        else:
            assert omitted[column] == pytest.approx(sum(r[column] or 0 for r in rest))


def test_decision_episode_stub_states_what_the_decision_returned():
    """The one-line episode keeps the summed outcome of its batches."""
    from trex.decision_context import compact_episode, episode_stub
    item = {"decision_id": "tick:tick1", "detail_ref": {"local_id": "episode:x"}, "status": "admitted_measurements_complete",
            "batch_coverage": {"b1": {"final_rows": 16, "valid_canonical_evaluation_complete": 8, "strict_canonical_evaluation_visible": 2,
                                      "native_charged_GPU_h": 1.25, "dispatch_state": "closed"},
                               "b2": {"final_rows": 4, "valid_canonical_evaluation_complete": 4, "strict_canonical_evaluation_visible": 0,
                                      "native_charged_GPU_h": 0.5}}}
    compact = compact_episode(item)
    assert compact["batch_coverage"]["b1"]["strict_canonical_evaluation_visible"] == 2
    assert compact["batch_coverage"]["b1"]["native_charged_GPU_h"] == 1.25
    stub = episode_stub(compact)
    assert stub["stub"] and stub["outcome"] == {"final_rows": 20, "valid_canonical_evaluation_complete": 12, "strict_canonical_evaluation_visible": 2,
                                                "native_charged_GPU_h": 1.75}
    assert "outcome" not in episode_stub({**item, "batch_coverage": {}})


def test_family_rate_counts_launches_that_returned_no_record():
    """Settled no-output work remains in the family rate's full-route denominator."""
    results, spawning, candidates, batches, leases, _ = _ledger_campaign()
    before = build(results, spawning, candidates, batches, leases)['family_route_accounting']['pxdesign']
    candidates['candidate_px3'] = replace(candidates['candidate_px2'], candidate_id='candidate_px3')
    batches['candidate_px3'] = {'dispatch_state': 'closed', 'final_rows': 0}
    leases['candidate_px3'] = {'charged_gpu_h': 5.0}
    built = build(results, spawning, candidates, batches, leases)
    from trex.evidence.route_views import family_accounting, complete_routes
    after = family_accounting(built)['pxdesign']
    assert after['native_gpu_h'] == before['native_gpu_h']  # recorded GPU-h unchanged
    assert after['native_charged_gpu_h'] == pytest.approx(before['native_charged_gpu_h'] + 5.0)
    expected = after['owned_su'] / sum(row['route_gpu_h'] for _, row in complete_routes(built['route_ledger'])
                                      if row['family'] == 'pxdesign')
    assert after['su_per_route_gpu_h'] == pytest.approx(expected)
    if before['su_per_route_gpu_h']:
        assert after['su_per_route_gpu_h'] < before['su_per_route_gpu_h']

from unittest.mock import patch
import copy
import json
from dataclasses import replace

import pytest

from trex.identity import RecordRef, digest, EvidenceSnapshot
from trex.lineage_returns import build
from trex.schemas import to_jsonable, ResultRecord
from trex.structural_roots import RootClusterMap
from trex.tests.fixtures.decision_context_self_describing_view import _rec, _cand, _canonical_L, STRICT, NEAR

# The campaign pair these lineage returns are computed under; the fixture's L rows are complete
# canonical score conversions of that pair (attribution.is_canonical_su_record).
PAIR = {'TREX_CAMPAIGN_GOAL_PROFILE': 'structural_campaign',
        'TREX_CANONICAL_OBSERVATION_PROFILE': 'canonical_af2_binder_aligned'}

ORIGIN = '00000000-0000-0000-0000-000000000001'


def fixture(n=4, first_strict=True):
    records = [_rec('root', 'pxdesign', 1.)]
    spawning = {'root': _cand('seed', 'pxdesign')}
    batches = {'seed': {'approved_at': 0., 'dispatch_state': 'closed'}}
    records.append(_rec('L0', 'structure_refilter', .2, STRICT if first_strict else NEAR,
                        {'refilter_source': 'root', 'refilter_role': 'canonical_score_conversion',
                         'foldseek_su': 's1'}))
    for i in range(1, n + 1):
        rid, bid = f'm{i}', f'b{i}'
        records += [_rec(rid, 'proteinmpnn_redesign', .01, parent_ids=['root']),
                    _rec(f'L{i}', 'structure_refilter', .2, STRICT,
                         {'refilter_source': rid, 'refilter_role': 'canonical_score_conversion', 'foldseek_su': 's1'})]
        spawning[rid] = _cand(bid, 'proteinmpnn_redesign', parent='root')
        batches[bid] = {'approved_at': float(i), 'dispatch_state': 'closed', 'method_family': 'proteinmpnn_redesign'}
    records = [_canonical_L(r, PAIR['TREX_CANONICAL_OBSERVATION_PROFILE']) for r in records]
    entries = [(RecordRef(ORIGIN, 'result', r.result_id, digest(to_jsonable(r))), to_jsonable(r)) for r in records]
    roots = RootClusterMap(ORIGIN, {r.result_id: 'root' for r in records}, {'root': 'NOT_SU'},
                           {ref.local_id: ref.row_sha256 for ref, _ in entries})
    return entries, roots, records, spawning, {'revision': 1, 'batches': batches, 'obligations': {}}


def run(f, status='ok'):
    with patch.dict("os.environ", PAIR):
        return build(ORIGIN, *f, su_status=status)


def test_same_root_new_launches_retain_cost_and_duplicate_strict():
    receipts, rows = run(fixture())
    value = rows['m4']
    assert rows['root'] == value == rows['L1']
    assert value['total']['strict_rows'] == 5
    assert value['total']['owned_su'] == 1
    assert value['total']['recorded_total_gpu_h'] == pytest.approx(2.04)
    assert value['recent']['strict_rows'] == 3 and value['recent']['owned_su'] == 0
    assert value['recent_batch_ids'] == ['b2', 'b3', 'b4']
    assert value['total']['owned_su_per_recorded_gpu_h'] == pytest.approx(1 / 2.04, abs=1e-6)
    assert value['recent']['owned_su_per_recorded_gpu_h'] == 0
    assert receipts[0][1]['root_ref']['local_id'] == 'root'
    assert EvidenceSnapshot(receipts).resolve(receipts[0][0]) == receipts[0][1]


def test_redesign_can_rescue_first_su_without_new_backbone():
    _, rows = run(fixture(n=1, first_strict=False))
    assert rows['root']['total']['owned_su'] == 1
    assert rows['root']['total']['strict_rows'] == 1


@pytest.mark.parametrize('status', ['failed', 'pending'])
def test_untrusted_su_is_unknown_not_zero(status):
    _, rows = run(fixture(), status)
    assert rows['root']['total']['owned_su'] is None
    assert rows['root']['total']['strict_rows'] == 5


def test_missing_su_key_never_uses_root_cluster():
    f = fixture(n=0)
    f[2][1] = replace(f[2][1], bins={k: v for k, v in f[2][1].bins.items() if k != 'foldseek_su'})
    _, rows = run(f)
    assert rows['root']['total']['owned_su'] is None
    assert rows['root']['total']['strict_without_su_key'] == 1


def test_foreign_and_stale_root_refs_do_not_join():
    f = fixture()
    assert build('other', [], f[1], f[2], f[3], f[4], su_status='ok') == ([], {})
    f[1].row_sha256['root'] = digest('wrong revision')
    _, rows = run(f)
    assert 'root' not in rows


@pytest.mark.parametrize('changed', [{'metrics': NEAR}, {'artifacts': {'pdb': 'different-structure.pdb'}}])
def test_changed_result_is_not_silently_mixed_with_snapshot(changed):
    f = fixture()
    f[2][1] = replace(f[2][1], **changed)
    receipts, rows = run(f)
    assert receipts[0][1]['excluded_changed_result_ids'] == ['L0']
    assert rows['root']['total']['owned_su'] is None


def test_pending_zero_output_and_late_result_stay_in_original_cohort():
    f = fixture()
    f[4]['batches']['pending'] = {'approved_at': 10., 'dispatch_state': 'claimed',
        'method_family': 'proteinmpnn_redesign', 'observation_ids': ['o'],
        'approved_candidate': {'intent_contract': {'execution_parent_ref': f[0][0][0].to_dict()}}}
    f[4]['obligations']['o'] = {'status': 'pending'}
    f[2].append(f[2].pop(3))  # delayed archive order does not turn b1 into the newest launch
    receipts, rows = run(f)
    assert rows['root']['recent_batch_ids'] == ['b3', 'b4', 'pending']
    pending = next(c for c in receipts[0][1]['cohorts'] if c['batch_id'] == 'pending')
    assert pending['observation_statuses'] == {'pending': 1}
    assert rows['root']['recent']['observation_statuses'] == {'pending': 1}
    assert pending['strict_rows'] == 0


def test_recorded_missing_cost_reported():
    f = fixture()
    f[2][0] = replace(f[2][0], gpu_h=None)
    raw = to_jsonable(f[2][0])
    ref = RecordRef(ORIGIN, 'result', 'root', digest(raw))
    f[0][0] = (ref, raw)
    f[1].row_sha256['root'] = ref.row_sha256
    _, rows = run(f)
    assert rows['root']['total']['missing_cost_rows'] == 1
    assert rows['root']['total']['owned_su_per_recorded_gpu_h'] is None


def test_method_mechanisms_survive_compact_static_for_both_roles(monkeypatch):
    from trex import campaign_contract
    from trex.llm.context_packing import _compact_static
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    from trex.method_view import merge_method_view
    cards = campaign_contract.method_cards(['proteinmpnn_redesign', 'pxdesign'])
    context = merge_method_view({'method_cards': cards})
    for supervisor in (False, True):
        static = _compact_static({'task_context': context}, supervisor=supervisor)
        mpnn = static['task_context']['methods']['proteinmpnn_redesign']
        assert 'fixed parent backbone' in mpnn['mechanism']
        assert 'binder sequence variants' in mpnn['outputs']
        assert 'interpretation_limit' not in mpnn


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_shared_lineage_summary_survives_actual_packed_role_input(monkeypatch, role):
    from trex.tests.fixtures import prompt_growth as growth
    from trex import campaign_contract, planner, supervisor
    from trex.llm.context_packing import pack_request
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    context = growth.build_context(n_rows=200, n_decisions=12, n_cards=4)
    _, rows = run(fixture())
    summary = rows['root']
    for row in context['input_rows']:
        row['lineage_returns'] = copy.deepcopy(summary)
    context['context_sha256'] = digest({k: v for k, v in context.items() if k != 'context_sha256'})
    ev = growth.evidence(context)
    if role == 'planner':
        body = json.loads(planner.build_user_prompt(ev, growth.active_cards(4), []))
    else:
        cards, candidates = growth.supervisor_inputs(context, families_per_card=2)
        body = json.loads(supervisor.build_user_prompt(ev, cards, candidates))
    packed = pack_request(body, campaign_contract.system_prompt(role))
    view = json.loads(packed['validation_payload'])['task_context']
    items = view['lineage_return_summaries']['items']
    assert len(items) == 1  # same root's totals are transmitted once
    assert next(iter(items.values()))['recent']['owned_su'] == 0
    assert all(r.get('lineage_return_ref') == summary['detail_ref'] for r in view['input_rows'])
    assert 'fixed parent backbone' in packed['system'] + packed['payload']
    baseline = copy.deepcopy(context)
    for row in baseline['input_rows']:
        row.pop('lineage_returns', None)
    baseline['context_sha256'] = digest({k: v for k, v in baseline.items() if k != 'context_sha256'})
    base_ev = replace(ev, task_context=baseline)
    if role == 'planner':
        base_body = json.loads(planner.build_user_prompt(base_ev, growth.active_cards(4), []))
    else:
        base_body = json.loads(supervisor.build_user_prompt(base_ev, cards, candidates))
    base_request = pack_request(base_body, campaign_contract.system_prompt(role))
    size = lambda req: len((req['system'] + req['payload']).encode())
    print(role, 'request_bytes', size(packed), 'without_lineage', size(base_request),
          'lineage_delta_bytes', size(packed) - size(base_request))


# Real archive projection, immutable receipt, and refresh integration (CPU only).
from trex.tests.fixtures.campaign_control import campaign, bridge  # noqa: E402,F401


def test_projection_receipt_and_refresh(campaign, monkeypatch):
    from trex.execution import campaign_runtime as runtime, control_actions
    adapter, evidence = campaign
    from trex.tests.fixtures.structural_goal import structural_goal
    structural_goal(monkeypatch, adapter.target.target_id)
    records = list(adapter.archive.iter_records(ResultRecord))
    refs = {r.result_id: RecordRef(adapter.origin, 'result', r.result_id, digest(to_jsonable(r))) for r in records}
    root = records[0].result_id
    rm = RootClusterMap(adapter.origin, {r.result_id: root for r in records}, {},
                        {k: r.row_sha256 for k, r in refs.items()}, receipt={'receipt_sha256': digest('fixture'), 'status': 'no_structures',
                            'tm_threshold': .6, 'pool_scope': 'fixture',
                            'coverage': {'root_designs': 1, 'records': len(records), 'records_with_known_origin': len(records)}})
    monkeypatch.setattr(runtime, '_root_map', lambda a: (rm, None))
    ctx = runtime.project(adapter, evidence, classified_results=records, spawning_actions={})
    row = ctx['input_rows'][0]
    assert row['lineage_returns']['root_ref'] == refs[root].to_dict()
    receipt_ref = row['lineage_returns']['detail_ref']
    looked = runtime.load_snapshot(adapter, ctx['snapshot_id']).resolve(RecordRef(**receipt_ref))
    assert looked and digest(looked) == receipt_ref['row_sha256']
    # The role's lineage summary is the frozen receipt row's values.
    shown = ('root_ref', 'total', 'recent', 'recent_batch_ids', 'cohorts_without_ordering_time')
    assert {k: looked[k] for k in shown} == {k: row['lineage_returns'][k] for k in shown}
    ctx['context_efficiency_profile'] = 'shared_evidence'
    ctx['context_sha256'] = digest({k: v for k, v in ctx.items() if k != 'context_sha256'})
    fresh = control_actions.refreshed_context(adapter, replace(evidence, task_context=ctx),
                                             classified_results=records, spawning_actions={})
    assert fresh.task_context['input_rows'][0]['lineage_returns'] == row['lineage_returns']


def test_summary_error_is_local_not_a_campaign_failure(campaign, monkeypatch):
    from trex import lineage_returns
    from trex.execution import campaign_runtime as runtime
    adapter, evidence = campaign
    from trex.tests.fixtures.structural_goal import structural_goal
    structural_goal(monkeypatch, adapter.target.target_id)
    def fail(*a, **kw):
        raise ValueError('fixture damaged accounting metadata')
    monkeypatch.setattr(lineage_returns, 'build', fail)
    ctx = runtime.project(adapter, evidence, classified_results=[], spawning_actions={})
    assert ctx['input_rows']
    assert ctx['parent_history_coverage']['lineage_returns_status'] == 'unavailable'


@pytest.mark.parametrize('lineage_error', [False, True])
def test_parent_bound_history_survives_lineage_decoration(campaign, monkeypatch, lineage_error):
    from trex import lineage_returns
    from trex.execution import campaign_runtime as runtime
    adapter, evidence = campaign
    from trex.tests.fixtures.structural_goal import structural_goal
    structural_goal(monkeypatch, adapter.target.target_id)
    record = next(adapter.archive.iter_records(ResultRecord))
    ref = RecordRef(adapter.origin, 'result', record.result_id, digest(to_jsonable(record)))
    state = adapter.ledger.read()
    batch = next(iter(state['batches'].values()))
    batch['approved_candidate'] = {'method_family': 'proteinmpnn_redesign',
        'intent_contract': {'execution_parent_ref': ref.to_dict()}}
    monkeypatch.setattr(adapter.ledger, 'read', lambda: copy.deepcopy(state))
    if lineage_error:
        def fail(*args, **kwargs):
            raise ValueError('diagnostic unavailable')
        monkeypatch.setattr(lineage_returns, 'build', fail)
    for _ in range(2):  # also exercise cached projection
        ctx = runtime.project(adapter, evidence, classified_results=[], spawning_actions={})
        runtime.load_snapshot(adapter, ctx['snapshot_id'])
        assert ctx['parent_history_coverage']['lineage_returns_status'] == (
            'unavailable' if lineage_error else 'available'
        )


def test_unknown_root_first_owner_does_not_credit_duplicate_to_known_root():
    f = fixture()
    f[1].origin_by_result['L0'] = None
    _, rows = run(f)
    assert rows['root']['total']['strict_rows'] == 4
    assert rows['root']['total']['owned_su'] == 0


@patch.dict("os.environ", PAIR)
def test_validated_chain_annotation_from_live_preparation_remains_joinable(tmp_path):
    from trex.tests.fixtures.output_identity import _pdb, _record
    from trex.output_identity import annotate_output_identity
    target = _pdb(tmp_path / 'target.pdb', {'A': ['ALA', 'GLY']})
    output = _pdb(tmp_path / 'output.pdb', {'Q': ['SER', 'THR'], 'Y': ['ALA', 'GLY']})
    # The scored structure is a complete canonical L row (the campaign's strict/SU evidence).
    original = _record(output, family='structure_refilter')
    original = _canonical_L(replace(original, bins={**original.bins, 'refilter_role': 'canonical_score_conversion'}),
                            PAIR['TREX_CANONICAL_OBSERVATION_PROFILE'])
    annotated = annotate_output_identity(original, target_pdb=target, target_chains=['A'])
    annotated = replace(annotated, bins={**annotated.bins, 'foldseek_su': 'su1'})
    ref = RecordRef(ORIGIN, 'result', original.result_id, digest(to_jsonable(original)))
    roots = RootClusterMap(ORIGIN, {original.result_id: original.result_id}, {}, {original.result_id: ref.row_sha256})
    entries, rows = build(ORIGIN, [(ref, to_jsonable(original))], roots, [annotated], {},
                          {'revision': 1}, su_status='ok')
    assert entries[0][1]['excluded_changed_result_ids'] == []
    assert rows[original.result_id]['total']['strict_rows'] == 1
    assert rows[original.result_id]['total']['owned_su'] == 1

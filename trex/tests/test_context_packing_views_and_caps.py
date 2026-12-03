"""LLM context path: role views, row order, recent window, block caps, lookups, repair and citations."""
from trex.candidate_comparisons import local_baseline_id
import json
import pytest
from trex import campaign_contract
from trex.tests.fixtures.campaign_control import bridge, campaign
from trex.tests.fixtures.context_blocks import _body
ALLOCATION_SENTENCES = ('Propose an allocation increment and\n  a next review point.', 'Propose an allocation increment within the fixed campaign ceiling and a next review point;')

@pytest.fixture
def modern(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)

@pytest.mark.parametrize('profile', ['target_frame_campaign', 'structural_campaign'])
def test_allocation_sentence_is_rendered_for_the_supervisor_only(monkeypatch, profile):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    (planner, supervisor) = (campaign_contract.system_prompt('planner'), campaign_contract.system_prompt('supervisor'))
    assert not any((sentence in planner for sentence in ALLOCATION_SENTENCES))
    assert any((sentence in supervisor for sentence in ALLOCATION_SENTENCES))
    if profile == 'target_frame_campaign':
        assert '\nCite namespaced receipt refs. Compare evaluating the retained tail with\n' in planner

def test_structural_planner_addendum_omits_the_allocation_sentence(monkeypatch):
    from trex import structural_campaign
    monkeypatch.setattr('trex.campaign_objective.prompt', lambda : 'OBJECTIVE\n')
    planner = structural_campaign.role_prompt('planner', 16)
    supervisor = structural_campaign.role_prompt('supervisor', 16)
    assert ALLOCATION_SENTENCES[1] not in planner and ALLOCATION_SENTENCES[1] in supervisor
    assert 'Use task_context.action_schema for supported controls' in planner

def test_planner_view_has_no_supervisor_instruction_or_action_schema(modern):
    from trex.llm.context_packing import PLANNER_ACTION_SCHEMA, pack_request
    views = {}
    for role in ('planner', 'supervisor'):
        (body, system) = _body(role)
        request = pack_request(body, system, max_bytes=10 ** 7, role=role)
        views[role] = (json.loads(request['validation_payload'])['task_context'], body['task_context'])
    (planner, unpacked) = views['planner']
    assert 'decision_instruction' in unpacked and 'continue' in unpacked['action_schema']
    assert 'decision_instruction' not in planner
    assert planner['action_schema'] == {key: unpacked['action_schema'][key] for key in PLANNER_ACTION_SCHEMA}
    assert {'stop'} <= set(planner['action_schema']['allowed_subject_kinds'])
    (supervisor, unpacked) = views['supervisor']
    assert supervisor['decision_instruction'] == unpacked['decision_instruction']
    assert {'continue', 'required', 'resource_increment_fields'} <= set(supervisor['action_schema'])









def test_comparison_baseline_is_explicit_or_unambiguous(campaign):
    from dataclasses import replace
    from trex.execution import campaign_runtime as runtime
    from trex.planner import _materialize_cards
    from trex.schemas import ResultRecord
    from trex.tests.fixtures.campaign_control import card
    (adapter, evidence) = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id='second'))
    evidence = replace(evidence, task_context=runtime.project(adapter,evidence))
    refs = [r['ref'] for r in evidence.task_context['input_rows']]
    value = card(evidence)
    value['comparison_refs'] = [{'ref': ref} for ref in refs]
    value['proposals'][0]['execution_parent_ref'] = refs[1]
    hypothesis = _materialize_cards({'cards':[value]},target_id=evidence.target_id,tick_id=1)[0]
    ((implicit,), rejected) = campaign_contract.build_with_rejections([hypothesis],evidence)
    assert rejected == [] and implicit.parent_result_id == refs[1]['local_id']
    assert implicit.intent_contract['execution_parent_ref'] == refs[1]
    assert implicit.intent_contract['primary_comparison_ref'] is None
    assert local_baseline_id(implicit,archive_id=adapter.origin) is None
    explicit_primary = replace(hypothesis,comparison_refs=[{'ref':ref,**({'primary':True} if i==0 else {})} for i,ref in enumerate(refs)])
    sole_comparison = replace(hypothesis,comparison_refs=[{'ref':refs[0]}])
    for explicit in (explicit_primary,sole_comparison):
        ((candidate,),rejected) = campaign_contract.build_with_rejections([explicit],evidence)
        assert rejected == [] and candidate.intent_contract['primary_comparison_ref'] == refs[0]
        assert local_baseline_id(candidate,archive_id=adapter.origin) == refs[0]['local_id']
        assert candidate.parent_result_id == implicit.parent_result_id
        assert candidate.intent_contract['execution_parent_ref'] == refs[1]
        assert candidate.config_delta == implicit.config_delta
        assert 'primary_comparison_source' not in candidate.intent_contract
    explicit_candidate = campaign_contract.build_with_rejections([explicit_primary],evidence)[0][0]
    assert implicit.candidate_id != explicit_candidate.candidate_id

@pytest.mark.usefixtures('structural_campaign_profile')
def test_strict_rows_and_admissible_parents_go_newest_first(modern):
    """Strict rows and admissible parents go newest first; the ref sha256 never decides which rows are shown."""
    from trex.identity import digest
    from trex.llm import row_priority as prio
    from trex.tests.fixtures.context_restructure import _native, _row
    strict = [_row(f's{i:02d}', 95.0, 0.1, 0.5) for i in range(12)]
    parents = [_row(f'p{i}', 82.0, 0.5, 2.0) for i in range(3)]
    rows = [parents[0], *strict[:6], parents[1], *strict[6:], parents[2], _native('new')]
    order = prio.priority_order(rows, set(), admitted={digest(p['ref']) for p in parents})
    by_class = lambda cls: [row['ref']['local_id'] for (row, c, _) in order if c == cls]
    assert by_class('admissible_parent') == ['p2', 'p1', 'p0']
    assert by_class('strict') == [f's{i:02d}' for i in reversed(range(12))]
    head = [row['ref']['local_id'] for (row, _, _) in order[:8]]
    assert head == ['p2', 'p1', 'p0', 's11', 's10', 's09', 's08', 's07']

def test_recent_window_default_is_the_confirmed_thirty_minutes():
    """The recent window defaults to 1.5 h, and the production entry document states that default."""
    from pathlib import Path
    from trex.execution.tranche_controller import CONFIG_OPTIONS, recent_window_h
    option = CONFIG_OPTIONS['recent_window_h']
    assert recent_window_h({}) == option['default'] == 1.5
    assert option['default_source'] == 'default_recent_window'
    root = Path(__file__).resolve().parents[2]
    assert '| `recent_window_h` | number > 0 (hours) | `1.5` |' in (root / 'docs/running.md').read_text()

def test_an_e_block_over_its_target_keeps_all_8_rejection_groups(modern):
    from trex.llm import context_blocks as cb
    from trex.llm.context_packing import pack_request
    (body, system) = _body('planner')
    assert len(body['task_context']['previous_rejections']) == 8
    request = pack_request(body, system, max_bytes=10 ** 7, role='planner')
    blocks = request['receipt']['blocks']
    assert 'E' in blocks['over_budget'] and blocks['after']['E']['bytes'] > blocks['budgets']['E']
    assert 'rejections_2' not in cb.BLOCK_STEPS['E']
    assert not any((r['step'] == 'rejections_2' for r in blocks['reductions']))
    sent = json.loads(request['payload'])['task_context']
    assert len(sent['previous_rejections']) == 8 and sent['previous_rejections_coverage']['shown'] == 8
    from trex.llm import retention_policy as rp
    assert (14, 'newest 2 receipts', 'rejections_2') in rp.classify('task_context.previous_rejections').stages

@pytest.mark.parametrize('window_h,suffix', [(0.25, 'last0.25h'), (2.0, 'last2h'), (None, 'last60_records')])
def test_renamed_recent_window_keys_of_a_campaign_view_are_w(modern, window_h, suffix):
    from dataclasses import replace
    from trex import planner
    from trex.llm import context_blocks as cb
    from trex.tests.fixtures import prompt_growth as growth
    context = growth.build_context(n_rows=200, n_decisions=12, n_cards=10)
    evidence = replace(growth.evidence(context), recent_window_h=window_h, recent_window_size=60, recent_window_records=60, near_miss_rows_recent=3, near_miss_rows_total=9, near_miss_clusters_total=4)
    keys = set(json.loads(planner.build_user_prompt(evidence, growth.active_cards(10), []))['evidence'])
    windowed = {key for key in keys if key.endswith('_' + suffix)}
    assert windowed == {f'{name}_{suffix}' for name in ('near_miss_clusters', 'structure_duplicate_fraction', 'structure_top_cluster_share', 'structure_clustered_records', 'strict_su_clustered_records', 'new_su_clusters', 'new_su_per_gpu_h', 'allocated_worker_gpu_h', 'near_miss_rows', 'records_in')}
    assert {cb.block_of('evidence.' + key) for key in windowed} == {'W'}
    assert cb.block_of('evidence.near_miss_rows_cumulative') == cb.block_of('evidence.route_ledger') == 'L'

def test_lookup_request_keys_have_one_definition():
    from trex import structure_summary
    from trex.llm import lookup_dialogue, context_blocks
    assert structure_summary.REQUEST_KEY in context_blocks.LOOKUP_REQUEST_KEYS
    assert lookup_dialogue.LOOKUP_REQUEST_KEYS is context_blocks.LOOKUP_REQUEST_KEYS

def test_planner_parser_takes_a_structure_summary_request_over_a_cards_object(modern):
    from trex import planner
    request = {'snapshot_id': 's' * 64, 'rationale': 'the confidence looks inconsistent with the row', 'needs_structure_summaries': [{'archive_id': 'a', 'kind': 'result', 'local_id': 'r1', 'row_sha256': '0' * 64}]}
    cards = {'abstain': False, 'confidence': 0.5, 'cards': [], 'rationale': 'decided without the lookup'}
    assert planner._extract_json(json.dumps(request) + '\n' + json.dumps(cards)) is None

@pytest.mark.parametrize('step,cap', [('episode_stubs_8', 'recent_decisions'), ('question_stubs_8', 'open_questions'), ('active_hypotheses_8', 'open_questions')])
def test_block_pass_step_counts_equal_the_caps(step, cap):
    """The W/E block-pass reductions keep exactly the CAPS rows (the steps are not derived from CAPS)."""
    import inspect
    from trex.llm import context_blocks as cb
    from trex.llm.context_packing import STEP_IMPLEMENTATIONS
    assert step in cb.BLOCK_STEPS['W'] + cb.BLOCK_STEPS['E']
    assert inspect.getclosurevars(STEP_IMPLEMENTATIONS[step]).nonlocals['keep'] == cb.CAPS[cap]

def _thirty_routes():
    """The ledger campaign of test_decision_context_self_describing_view (3 routes) plus 27 more generator routes; some with near-miss L rows."""
    from trex.tests.fixtures.decision_context_self_describing_view import NEAR, _cand, _ledger_campaign, _rec
    (results, spawning, candidates, batches, leases, _) = _ledger_campaign()
    for i in range(27):
        family = ('pxdesign', 'rfdiffusion3', 'complexa_beam')[i % 3]
        cid = f'candidate_x{i:02d}'
        candidates[cid] = _cand(cid, family, {'num_samples': 16 + i})
        batches[cid] = {'dispatch_state': 'closed', 'final_rows': i % 4, 'unique_sequences': i % 4, 'admitted_canonical_evaluations': i % 4, 'valid_canonical_evaluation_complete': i % 4, 'incomplete': 0}
        leases[cid] = {'charged_gpu_h': 0.05 + 0.1 * i}
        if i % 5 == 0:
            results += [_rec(f'd_x{i}', family, 0.3), _rec(f'L_x{i}', 'structure_refilter', 0.25, NEAR, {'refilter_source': f'd_x{i}', 'refilter_role': 'canonical_score_conversion', 'foldseek_near_miss': f'n{i}'})]
            spawning[f'd_x{i}'] = candidates[cid]
    return (results, spawning, candidates, batches, leases)

def test_the_archive_keeps_every_route_and_the_view_shows_the_capped_table(modern):
    import ast
    from dataclasses import replace
    from pathlib import Path
    from trex.decision_context import evidence_view
    from trex.evidence import route_ledger as rl
    from trex.llm.context_blocks import CAPS
    from trex.tests.fixtures.decision_context_self_describing_view import _windowed
    archived = rl.build(*_thirty_routes())['route_ledger']
    assert len(archived['routes']) == archived['shown'] == archived['total'] == 30
    assert 'omitted_routes' not in archived
    rows = {rid: rl.ledger_row(archived, rid) for rid in archived['routes']}
    order = sorted(rows, key=lambda rid: (-rows[rid]['owned_su'], -rows[rid]['strict_rows'], -rows[rid]['near_miss_rows'], rows[rid]['family'], rid))
    assert sum((rows[rid]['near_miss_rows'] > 0 for rid in order[:CAPS['routes']])) > 0
    seen = evidence_view(replace(_windowed(), route_ledger=archived))['route_ledger']
    rest = [rows[rid] for rid in order[CAPS['routes']:]]
    assert list(seen['routes']) == order[:CAPS['routes']] and seen['shown'] == 24 and (seen['total'] == 30)
    expected_columns = [column for column in archived['columns'] if column != 'operator_id']
    assert seen['columns'] == expected_columns
    assert all(rows[rid]['operator_id'] is None for rid in order[:24])
    assert {rid: rl.ledger_row(seen, rid) for rid in seen['routes']} == {
        rid: {column: rows[rid][column] for column in expected_columns} for rid in order[:24]}
    omitted = seen['omitted_routes']
    assert omitted['routes'] == 6 and omitted['launches'] == sum((sum(r['launches'].values()) for r in rest))
    public_fields = {'canonical_evaluation_gpu_h': 'canonical_evaluation_gpu_h', 'canonical_evaluation_admitted': 'canonical_evaluation_admitted', 'canonical_evaluation_complete_valid': 'canonical_evaluation_complete_valid', 'canonical_evaluation_incomplete': 'canonical_evaluation_incomplete', 'canonical_evaluation_failed_axes': 'canonical_evaluation_failed_axes'}
    for column in rl.OMITTED_SUM_COLUMNS:
        public_column = public_fields.get(column, column)
        if column == 'route_gpu_h' and any((r[column] is None for r in rest)):
            assert omitted[public_column] is None
        else:
            assert omitted[public_column] == pytest.approx(sum((r[column] or 0 for r in rest)))
    assert 'is in the archived evidence row' in omitted['meaning'] and 'reachable by exact lookup' in omitted['meaning']
    displayed_metadata = {k: v for (k, v) in archived.items() if k not in ('routes', 'shown')}
    displayed_metadata['columns'] = [public_fields.get(column, column) for column in expected_columns]
    displayed_metadata['meaning'] = archived['meaning']
    assert {k: v for (k, v) in seen.items() if k not in ('routes', 'shown', 'omitted_routes')} == displayed_metadata
    tree = ast.parse(Path(rl.__file__).read_text())
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not any((name and name.startswith(('llm', '.llm', 'trex.llm')) for name in imported)), imported

def test_old_threshold_flags_stay_in_the_archive_and_leave_the_llm_view(modern):
    from dataclasses import replace
    from trex.decision_context import evidence_view
    from trex.evidence import route_ledger as rl
    from trex.tests.fixtures.decision_context_self_describing_view import _windowed
    archived = rl.build(*_thirty_routes())['family_route_accounting']
    assert 'circuit_breaker_would_trip' in archived['pxdesign']['advisory_runtime_signals']
    assert 'circuit_breaker_would_trip' in archived['complexa_beam']['advisory_runtime_signals']
    health = evidence_view(replace(_windowed(), family_route_accounting=archived))['family_route_accounting']
    kept = ('reference_runtime_s', 'hard_ceiling_s', 'launches_over_hard_ceiling', 'max_launch_charged_gpu_h', 'closed_launches_without_finals', 'family_timeouts')
    for (family, entry) in archived.items():
        assert health[family]['advisory_runtime_signals'] == {k: entry['advisory_runtime_signals'][k] for k in kept}
    assert 'circuit_breaker_would_trip' in archived['pxdesign']['advisory_runtime_signals']

def test_duplicated_constants_have_one_definition():
    import inspect
    from trex.execution import campaign_runtime, tranche_controller
    from trex.llm import context_blocks as cb, context_guard
    assert tranche_controller.DEFAULT_TOTAL_KB is cb.DEFAULT_TOTAL_KB
    assert tranche_controller.CONFIG_OPTIONS['context_budget_kb']['default'] == cb.DEFAULT_TOTAL_KB
    assert tranche_controller.context_budget_kb({}) == cb.DEFAULT_TOTAL_KB
    assert context_guard.SAFETY_MARGIN_TOKENS is cb.SAFETY_MARGIN_TOKENS
    assert '256' not in inspect.getsource(context_guard.check_context)
    assert campaign_runtime.PROTON_FAMILY is campaign_contract.PROTON_FAMILY
    assert not hasattr(cb, 'ABLATION_TOTAL_KB') and 'ABLATION_TOTAL_KB' not in cb.__all__
OVERFLOW = {'input_tokens': 1000, 'reserved_output_tokens': 1000, 'max_model_len': 1900, 'safety_margin_tokens': 0, 'source': 'serving_tokenizer'}

def _supervise_repair(monkeypatch, repair_overflows):
    """Main call -> output needing the in-call repair; the repair call overflows ``repair_overflows`` times."""
    from trex import supervisor
    from trex.llm.context_guard import ContextWindowError
    from trex.tests.fixtures.llm_role_call_boundaries import _bad_and_good, _trace_v2_supervisor_inputs, _with_usage
    (evidence, hypotheses, candidates) = _trace_v2_supervisor_inputs(monkeypatch)
    (bad, good) = _bad_and_good(candidates)
    sent = []

    class Client:

        def chat(self, messages, *, system=None, **_):
            sent.append(len(json.dumps({'system': system, 'messages': messages}, ensure_ascii=True).encode()))
            if len(sent) == 1:
                return _with_usage(bad)
            if len(sent) <= 1 + repair_overflows:
                raise ContextWindowError(dict(OVERFLOW))
            return _with_usage(good)
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **kw: Client())
    out = supervisor.call_supervisor(evidence, hypotheses, candidates, cfg=supervisor.SupervisorCallConfig())
    return (out, sent)

@pytest.mark.parametrize('repair_overflows', [1, 2], ids=['repair_overflow_repacks_the_original_request_once_and_resends',
                                                         'a_second_repair_overflow_fails_the_repair'])
def test_repair_overflow(monkeypatch, repair_overflows):
    (out, sent) = _supervise_repair(monkeypatch, repair_overflows=repair_overflows)
    assert len(sent) == 1 and (not out.valid)
    assert 'schema_repair' not in out.usage
    assert 'unknown_candidate_id' in out.fail_reason
CITE_ALLOWED = {'evidence', 'task_context', 'state_label', 'run_su_count', 'duplicate_fraction', 'family_route_accounting', 'route_replay', 'r-known', '["a","result","r1"]'}
CITE_REFS = ['evidence', 'state=stalled', 'state=productive', 'run_su_count=3', 'run_su_count=4', 'duplicate_fraction=0.86', 'duplicate_fraction=0.8', 'unknown_key=1', 'design_examples::r-known', 'design_examples::r-missing', 'design_examples:r-missing', 'recipe::abc', 'family_route_accounting::pxdesign', 'family_route_accounting::nofamily', 'route_replay_zzz', 'axis_stats::iPAE', 'result::r-known', 'result::nope', 'route::fake', '["a", "result", "r1"]', 'evidence.run_su_count', 'evidence.nothing', 'garbage', 'pLDDT[src=af2]', '']
CITE_ACCEPTED = [True, True, True, True, True, True, True, False, True, True, True, True, True, True, True, True, True, False, False, True, True, True, False, False, False]
CITE_INPUT = json.dumps({'evidence': {'state_label': 'stalled', 'run_su_count': 3, 'duplicate_fraction': 0.857142, "family_route_accounting": {'pxdesign': {'owned_su': 4}}}, 'task_context': {}})

def test_lenient_citations_are_accepted_as_before_and_labelled_unverified():
    from trex.evidence_refs import evidence_ref_allowed, unverified_citations
    assert [evidence_ref_allowed(ref, CITE_ALLOWED) for ref in CITE_REFS] == CITE_ACCEPTED
    listed = unverified_citations(CITE_REFS, CITE_INPUT, CITE_ALLOWED)
    assert {entry['status'] for entry in listed} == {'unverified'}
    found = {entry['ref']: (entry['form'], entry['reason']) for entry in listed}
    assert found == {'state=productive': ('state', 'value_mismatch'), 'run_su_count=4': ('key_value', 'value_mismatch'), 'duplicate_fraction=0.8': ('key_value', 'value_mismatch'), 'design_examples::r-missing': ('exemplar', 'no_target'), 'design_examples:r-missing': ('exemplar', 'no_target'), 'recipe::abc': ('exemplar', 'no_target'), 'family_route_accounting::nofamily': ('compact_namespace', 'no_target'), 'route_replay_zzz': ('compact_namespace', 'no_target'), 'axis_stats::iPAE': ('compact_namespace', 'no_target')}
    verified = ['state=stalled', 'run_su_count=3', 'duplicate_fraction=0.86', 'duplicate_fraction=0.9', 'design_examples::r-known', 'family_route_accounting::pxdesign', 'evidence.run_su_count']
    assert unverified_citations(verified, CITE_INPUT, CITE_ALLOWED) == []
    assert unverified_citations(['state=x'], json.dumps({'evidence': {}}), CITE_ALLOWED)[0]['reason'] == 'no_target'

def test_the_call_record_lists_unverified_citations_without_rejecting_the_card(campaign, monkeypatch):
    from unittest.mock import MagicMock
    from trex import planner
    from trex.tests.fixtures.lookup_dialogue import reply
    from trex.tests.fixtures.campaign_control import card
    (_, evidence) = campaign
    value = card(evidence)
    value['evidence_refs'] = ['evidence', 'state=not_the_state', 'design_examples::not_in_the_input']
    client = MagicMock()
    client.chat.return_value = reply({'abstain': False, 'confidence': 0.7, 'cards': [value], 'rationale': 'fixture'})
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and len(out.cards) == 1, out.fail_reason
    assert list(out.cards[0].evidence_refs) == value['evidence_refs']
    assert [(e['ref'], e['status'], e['reason']) for e in out.usage['unverified_citations']] == [('state=not_the_state', 'unverified', 'no_target'), ('design_examples::not_in_the_input', 'unverified', 'no_target')]

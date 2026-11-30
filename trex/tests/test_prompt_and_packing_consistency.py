"""Prompt/decision consistency, qualification measurement roles, the contact-region
diagnostic, the detail_refs catalogue and context-packing guarantees.

Nothing in this file relaxes strict, SU or any threshold -- several tests exist precisely
to pin that they are untouched.
"""
from __future__ import annotations
from unittest.mock import patch
from trex.schemas import ActionCandidate
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from trex import campaign_contract
from trex.decision_context import CORE_BELOW_OBLIGATION_IDS, PROTECTED_ROW_REASON, core_evidence_readiness, core_view, detail_ref_catalog, protected_rows_first
from trex.llm import context_packing as cp
from trex.llm import retention_policy as rp
from trex.output_parsers.af2_refilter import parse_af2_refilter_output
from trex.refilter_roles import CANONICAL_SCORE_CONVERSION, PARENT_MODEL_REFOLD, infer_refilter_role
from trex.schemas import ActionCandidate
from trex.success_criteria import is_strict_success
from trex.tests.fixtures.af2_refilter_strict_basis import _ctx, _parse_audited, _write_report
from trex.tests.fixtures.binder_aligned_report import report  # noqa: F401  synthetic audited AF2 report fixture
ROOT = Path(__file__).resolve().parents[2]
SUPERSEDED_BARRIER_PHRASES = ('Finish all admitted canonical L obligations in the active tranche before new', 'adaptive generation planning', 'drain committed L before new adaptive planning')

@pytest.mark.parametrize('profile', ['target_frame_campaign'])
def test_no_prompt_text_still_states_the_campaign_wide_barrier(monkeypatch, profile):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    import importlib
    module = importlib.reload(campaign_contract)
    try:
        text = '\n'.join((module.system_prompt(role) for role in ('planner', 'supervisor')))
        for phrase in SUPERSEDED_BARRIER_PHRASES:
            assert phrase not in text, f'{profile}: superseded barrier wording still in the prompt: {phrase!r}'
        assert 'Planning is asynchronous' in text
        assert "min(16, that launch's unique finals)" in text
        assert 'decision_focus.evidence_readiness' in text
        assert 'A worker becoming free is a planning trigger' in text
        assert "THAT batch's committed AF2 evaluation has drained" in text
    finally:
        monkeypatch.delenv('TREX_CAMPAIGN_GOAL_PROFILE', raising=False)
        importlib.reload(campaign_contract)

def _focus_view(**readiness):
    return {'profile': 'structural_campaign', 'decision_focus': {'bottlenecks': [], 'resources': {}, 'changes': {}, 'affordable_options': {}, 'evidence_readiness': {'launches_ready': 2, 'launches_awaiting_evidence': 3, 'launches_below_obligation': 1, 'below_obligation_batch_ids': ['b1'], 'launch_evaluation_obligation': 'x' * 400, 'scope': 'y' * 400, **readiness}}}

def test_core_evidence_readiness_is_compact_and_states_the_rule():
    compact = core_evidence_readiness(_focus_view()['decision_focus']['evidence_readiness'])
    assert compact['launches_ready'] == 2 and compact['launches_awaiting_evidence'] == 3
    assert compact['launches_below_obligation'] == 1
    assert compact['below_obligation_batch_ids'] == ['b1']
    assert 'min(16' in compact['rule'] and 'planning trigger' in compact['rule']
    assert 'x' * 400 not in json.dumps(compact) and 'y' * 400 not in json.dumps(compact)

def test_the_compact_form_caps_the_named_launches_but_keeps_the_total():
    ids = [f'b{i}' for i in range(CORE_BELOW_OBLIGATION_IDS + 5)]
    compact = core_evidence_readiness({'launches_below_obligation': len(ids), 'below_obligation_batch_ids': ids})
    assert len(compact['below_obligation_batch_ids']) == CORE_BELOW_OBLIGATION_IDS
    assert compact['below_obligation_batch_ids_total'] == len(ids)

def test_the_packed_core_keeps_evidence_readiness_and_the_per_batch_terms():
    """`obligation_closed` alone cannot say how much of the obligation is met."""
    view = {'profile': 'structural_campaign', 'summary_ref': {'local_id': 'e'}, 'input_rows': [], 'input_row_coverage': {'total': 0}, 'evaluation_state': {'batches': {'items': {'b1': {'dispatch_state': 'running', 'unique_sequences': 16, 'valid_canonical_evaluation_complete': 9, 'incomplete': 0, 'unselected_tail': 4, 'obligation_closed': False, 'evidence_ready': False, 'required_canonical_evaluations': 16, 'admitted_canonical_evaluations': 9, 'launch_evaluation_obligation': {'noise': 'z' * 500}}}, 'total': 1}}, **_focus_view()}
    core = core_view(view, supervisor=False)
    readiness = core['decision_focus']['evidence_readiness']
    assert readiness['launches_below_obligation'] == 1
    assert readiness['below_obligation_batch_ids'] == ['b1']
    batch = core['evaluation_state']['batches']['items']['b1']
    assert batch['required_canonical_evaluations'] == 16 and batch['admitted_canonical_evaluations'] == 9
    assert batch['evidence_ready'] is False
    assert 'z' * 500 not in json.dumps(core)

def _candidate(**kw):
    base = dict(candidate_id='canonical_0', parent_result_id='p', method_family='structure_refilter', config_delta={})
    return ActionCandidate(hypothesis_refs=[], **{**base, **kw})

def test_the_defect_is_real_without_an_explicit_role():
    """`canonical_{index}` does not start with `chain_`, so without an explicit role the
    inherited fallback classifies every qualification measurement as an advisory parent refold."""
    assert infer_refilter_role(_candidate()) == PARENT_MODEL_REFOLD

def test_the_explicit_role_is_what_production_uses_and_fixes_it():
    assert infer_refilter_role(_candidate(refilter_role=CANONICAL_SCORE_CONVERSION)) == CANONICAL_SCORE_CONVERSION
    assert infer_refilter_role(_candidate(candidate_id='chain_t1_px_to_structure_refilter_001')) == CANONICAL_SCORE_CONVERSION

def test_the_qualification_driver_sets_the_role_explicitly():
    source = (ROOT / 'scripts/qualify_generator_runtime.py').read_text()
    index = source.index('candidate_id=f"canonical_{index}"')
    assert 'refilter_role=CANONICAL_SCORE_CONVERSION' in source[index:index + 1200]

def test_the_same_measurement_now_shows_a_strict_pass(tmp_path: Path, report, structural_campaign_profile):
    """End to end through the real parser: identical metrics, the two roles.

    The campaign branch: one audited AF2 report (structural_campaign <-> canonical_af2_binder_aligned)."""
    broken = _parse_audited(tmp_path, report, PARENT_MODEL_REFOLD)
    fixed = _parse_audited(tmp_path, report, CANONICAL_SCORE_CONVERSION)
    assert not is_strict_success(broken.metrics) and 'pLDDT' not in broken.metrics
    assert broken.metrics['refold_pLDDT'] == pytest.approx(95.0)
    assert is_strict_success(fixed.metrics) and fixed.metrics['pLDDT'] == pytest.approx(95.0)
    assert fixed.bins['af2_strict_basis'] == 'canonical'

def test_production_scoring_is_unchanged_by_this_fix():
    """The explicit role is set in `scripts/`; the production role rule is unchanged."""
    source = (ROOT / 'trex/refilter_roles.py').read_text()
    assert 'cid.startswith("chain_")' in source
    assert 'PARENT_MODEL_REFOLD' in source

def test_strict_and_su_definitions_are_untouched():
    from trex.success_criteria import AF2_PAE_NORM_MAX, is_strict_success
    assert is_strict_success({'pLDDT': 90.0, 'iPAE': 7 / 31, 'binder_scRMSD': 1.4999})
    assert not is_strict_success({'pLDDT': 89.99, 'iPAE': 7 / 31, 'binder_scRMSD': 1.0})
    assert not is_strict_success({'pLDDT': 95.0, 'iPAE': 7 / 31 + 1e-09, 'binder_scRMSD': 1.0})
    assert not is_strict_success({'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.5})
    assert AF2_PAE_NORM_MAX == 31.75 / 31.0
    from trex.decision_context import TM06_THRESHOLD
    assert TM06_THRESHOLD == 0.6

def test_the_catalogue_digest_is_constant_sized_and_states_how_to_get_a_ref():
    small = detail_ref_catalog([{'kind': 'result', 'local_id': str(i), 'row_sha256': '0' * 64} for i in range(10)], [], [{'family': 'pxdesign'}], {'input_rows': {'k': 1}})
    big = detail_ref_catalog([{'kind': 'result', 'local_id': str(i), 'row_sha256': '0' * 64} for i in range(10000)], [], [{'family': 'pxdesign'}] * 10000, {'input_rows': {'k': 1}})
    assert small['by_kind'] == {'result': 10} and big['by_kind'] == {'result': 10000}
    assert abs(len(json.dumps(big)) - len(json.dumps(small))) < 64
    assert 'row_sha256 cannot be invented' in big['request_omitted']
    assert big['index_ref'] == {'k': 1}

def test_the_prompt_tells_the_model_how_to_request_an_unshown_ref(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    import importlib
    module = importlib.reload(campaign_contract)
    try:
        text = module.system_prompt('planner')
        assert 'presentation.detail_ref_catalog' in text
        assert 'so a constructed ref fails' in text
    finally:
        monkeypatch.delenv('TREX_CAMPAIGN_GOAL_PROFILE', raising=False)
        importlib.reload(campaign_contract)

def test_the_policy_row_no_longer_claims_the_member_grows():
    rule = rp.classify('task_context.detail_refs')
    assert rule is not None and rule.grows is False
    assert 'detail_ref_catalog' in rule.notes

def _review_base():
    """A synthetic packed-core body at the context-packing boundaries."""
    return {'task_context': {'profile': 'structural_campaign', 'presentation': {'form': 'packed_core'}, 'summary_ref': {'example': 'synthetic'}, 'goal': {'description': 'x' * 1500}, 'success_hierarchy': {'description': 'y' * 1500}, 'input_rows': [{'display_reason': PROTECTED_ROW_REASON, 'ref': {'local_id': str(i)}} for i in range(3)], 'input_row_coverage': {'shown': 3, 'total': 3, 'protected_shown': 3, 'protected_omitted': 0}, 'active_question_memory': [{'id': i} for i in range(3)], 'active_question_coverage': {'shown': 3, 'total': 3}, 'previous_rejections': [{'id': i} for i in range(3)], 'previous_rejections_coverage': {'shown': 3, 'total': 3}}, 'evidence': {'axis_stats': {'example': {'n': 42, 'description': 'z' * 1500}}, "execution_realization": {"by_family": {'f': {'n': 42}}}}}

def _keep_changes(before, after):
    changed = []
    for rule in rp.POLICY:
        if rule.disposition != rp.KEEP:
            continue
        old = rp.value_at(before, rule.path)
        if old is not None and old != rp.value_at(after, rule.path):
            changed.append(rule.path)
    return changed

def test_the_emergency_step_no_longer_destroys_keep_members():
    before = _review_base()
    after = copy.deepcopy(before)
    record = cp._core_emergency(after)
    assert record is not None
    assert _keep_changes(before, after) == []
    assert 'task_context.goal' not in record['stubbed']
    assert 'task_context.success_hierarchy' not in record['stubbed']
    assert 'evidence' not in record['stubbed']
    assert after['evidence']['axis_stats']['omitted_by_packing'] is True
    assert 'task_context.goal' in record['kept_by_retention_policy']

def test_the_emergency_step_still_reduces_what_the_policy_allows():
    body = _review_base()
    body['task_context']['an_unprotected_compacted_member'] = ['row'] * 400
    rp_backup = rp.classify('task_context.an_unprotected_compacted_member')
    assert rp_backup is None
    record = cp._core_emergency(body)
    assert 'task_context.an_unprotected_compacted_member' in record['stubbed']
    assert body['task_context']['an_unprotected_compacted_member']['omitted_by_packing'] is True

def test_whole_archive_operational_evidence_survives_emergency():
    body = _review_base()
    body['evidence']['execution_realization']['by_family'] = {f'family_{i}': {'failure_categories': {'oom': i}, 'runtime_diagnostics': {'observations': i, 'note': 'n' * 60}} for i in range(40)}
    cp._core_emergency(body)
    assert 'omitted_by_packing' not in json.dumps(body['evidence']['execution_realization']['by_family'])

def test_the_policy_declares_literal_versus_recomputed_keep():
    recomputed = {r.path for r in rp.POLICY if r.disposition == rp.KEEP and r.recomputed}
    assert 'task_context.input_row_coverage' in recomputed
    assert 'task_context.presentation_sha256' in recomputed
    assert not {r.path for r in rp.POLICY if r.recomputed} & {'task_context.goal', 'task_context.success_hierarchy', 'evidence.axis_stats'}

def test_core_minimum_keeps_every_protected_row():
    before = _review_base()
    after = copy.deepcopy(before)
    cp._core_minimum(after)
    rows = after['task_context']['input_rows']
    assert sum((r.get('display_reason') == PROTECTED_ROW_REASON for r in rows)) == 3
    coverage = after['task_context']['input_row_coverage']
    assert coverage['protected_shown'] == 3 and coverage['protected_omitted'] == 0
    assert coverage['shown'] == 3

def test_unprotected_rows_are_still_capped_at_core_minimum():
    """The cap still bounds the display; it is the protected set that is never truncated.

    With the structural cap of 1 and no protected row, exactly one unprotected row survives.
    """
    body = _review_base()
    body['task_context']['input_rows'] = [{'display_reason': 'recent', 'ref': {'local_id': str(i)}} for i in range(9)]
    cp._core_minimum(body)
    assert len(body['task_context']['input_rows']) == 1

def test_protected_rows_consume_the_cap_before_unprotected_ones():
    body = _review_base()
    body['task_context']['input_rows'] = [{'display_reason': PROTECTED_ROW_REASON, 'ref': {'local_id': 'p'}}] + [{'display_reason': 'recent', 'ref': {'local_id': str(i)}} for i in range(9)]
    cp._core_minimum(body)
    rows = body['task_context']['input_rows']
    assert [r['display_reason'] for r in rows] == [PROTECTED_ROW_REASON]

def test_protected_rows_survive_the_emergency_tier_too():
    body = _review_base()
    cp._core_minimum(body)
    cp._core_emergency(body)
    assert len(body['task_context']['input_rows']) == 3

def test_helper_contract_is_what_the_tiers_rely_on():
    """Every protected row survives however small the cap; the rest fill what is left."""
    rows = [{'display_reason': PROTECTED_ROW_REASON} for _ in range(5)] + [{'display_reason': 'recent'}] * 5
    assert len(protected_rows_first(rows, 1)) == 5
    assert all((r['display_reason'] == PROTECTED_ROW_REASON for r in protected_rows_first(rows, 1)))
    assert len(protected_rows_first(rows, 8)) == 8

def test_transmitted_coverage_is_separate_from_selection_coverage():
    body = {'task_context': {'input_rows': [{'family': 'pxdesign', 'bins': {'observation_profile': 'canonical_af2_binder_aligned'}, 'display_reason': PROTECTED_ROW_REASON}], 'input_row_coverage': {'shown': 16, 'total': 84, 'selection_receipt': {'profile': 'working_examples_v2', 'route_coverage': {'known_total': 8, 'shown': 8, 'omitted': 0}}}, 'active_question_memory': [{'id': 0}], 'active_question_coverage': {'shown': 3, 'total': 3}, 'previous_rejections': [{'id': 0}], 'previous_rejections_coverage': {'shown': 3, 'total': 3}}}
    cp._recount_transmitted(body)
    context = body['task_context']
    transmitted = context['input_row_coverage']['transmitted']
    assert transmitted['input_rows'] == 1 and transmitted['distinct_routes_shown'] == 1
    assert transmitted['route_known_total'] == 8
    assert context['input_row_coverage']['selection_receipt']['stage'] == 'selection_before_packing'
    assert context['input_row_coverage']['selection_receipt']['route_coverage']['shown'] == 8
    assert context['active_question_coverage']['shown'] == 1
    assert context['active_question_coverage']['omitted'] == 2
    assert context['previous_rejections_coverage']['shown'] == 1
    assert context['previous_rejections_coverage']['omitted'] == 2

def test_the_boundary_case_the_reviewer_measured_at_core_minimum():
    body = _review_base()
    cp._core_minimum(body)
    cp._recount_transmitted(body)
    context = body['task_context']
    assert context['active_question_coverage']['shown'] == len(context['active_question_memory'])
    assert context['previous_rejections_coverage']['shown'] == len(context['previous_rejections'])

def test_observation_proposals_is_classified():
    rule = rp.classify('observation_proposals')
    assert rule is not None and rule.disposition == rp.KEEP
    assert rule.roles == ('supervisor',)

def test_a_real_supervisor_body_carrying_proposals_is_fully_classified(monkeypatch):
    """A real Supervisor body carrying observation proposals has no unclassified member.

    Built through the real `supervisor.build_user_prompt` path, not only the growth fixture.
    """
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    import importlib
    importlib.reload(campaign_contract)
    try:
        from trex.tests.fixtures.retention_policy import PRODUCTION, role_body
        (_, body, _) = role_body('supervisor', PRODUCTION)
        body['observation_proposals'] = [{'hypothesis_id': 'h1', 'by_batch': {'b1': {'subject': {'kind': 'batch', 'local_id': 'b1'}, 'request_ids': ['r1']}}, 'unmapped': []}]
        assert rp.unclassified(body) == []
    finally:
        monkeypatch.delenv('TREX_CAMPAIGN_GOAL_PROFILE', raising=False)
        importlib.reload(campaign_contract)

def _pae(target=6, binder=4, *, near, far):
    n = target + binder
    pae = np.full((n, n), far, dtype=np.float32)
    pae[target, 0] = near
    pae[0, target] = near
    return {'pae_A': pae, 'target_length': np.asarray(target)}

def test_the_contact_region_reads_the_interface_not_the_whole_target():
    from trex.af2_observation import CONTACT_REGION_FRACTION, contact_region_ipae
    arrays = _pae(near=2.0, far=28.0)
    value = contact_region_ipae(arrays)
    assert CONTACT_REGION_FRACTION == 0.3
    assert value == pytest.approx(2.0 / 31.0, rel=1e-06)
    assert value < 28.0 / 31.0

def test_a_missing_or_malformed_array_is_none_never_a_number():
    from trex.af2_observation import contact_region_ipae
    assert contact_region_ipae({}) is None
    assert contact_region_ipae({'pae_A': np.zeros((4, 5)), 'target_length': np.asarray(2)}) is None
    assert contact_region_ipae({'pae_A': np.zeros((4, 4)), 'target_length': np.asarray(4)}) is None
    assert contact_region_ipae({'pae_A': np.full((4, 4), np.nan), 'target_length': np.asarray(2)}) is None

@pytest.mark.native_library  # reads the raw report i_pae on the unaudited native_af2 parser path
@patch.dict("os.environ", {'TREX_CANONICAL_OBSERVATION_PROFILE': 'native_af2', 'TREX_AF2_PROTOCOL': 'af2_legacy_refold'})
def test_strict_is_still_the_whole_target_ipae(tmp_path: Path):
    """The diagnostic cannot rescue a design: the strict axis is unchanged."""
    out = _write_report(tmp_path, model_names=['model_1_multimer_v3'])
    report_path = out / 'af2_refilter_result.json'
    report = json.loads(report_path.read_text())
    report['metrics']['i_pae'] = 0.9
    report_path.write_text(json.dumps(report))
    record = parse_af2_refilter_output(out, _ctx(CANONICAL_SCORE_CONVERSION))[0]
    assert record.metrics['iPAE'] == 0.9
    assert not is_strict_success(record.metrics)

"""Supervisor role display agrees with the parser/audit interpretation.

No predictor is run. The actual worker-output boundary forwards context to a
simulated AF2 parser; the stored candidate and all scoring policies stay intact.
The displayed role is a purpose label, not a final-protocol or SU assertion.
"""
from dataclasses import fields
import pytest
from trex import controller, supervisor
from trex.capability_registry import default_registry
from trex.execution.result_processing import OutputParserRegistry, WorkerOutputRequest, process_worker_output
from trex.identity import digest
from trex.refilter_roles import CANONICAL_SCORE_CONVERSION, PARENT_MODEL_REFOLD
from trex.schemas import ActionCandidate, TargetConstraint, to_jsonable
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401
CASES = [('ordinary_af2', None, PARENT_MODEL_REFOLD, 'advisory_refold_only'), ('chain_inferred_af2', None, CANONICAL_SCORE_CONVERSION, 'official_score_conversion'), ('chain_explicit_advisory', PARENT_MODEL_REFOLD, PARENT_MODEL_REFOLD, 'advisory_refold_only'), ('ordinary_explicit_canonical', CANONICAL_SCORE_CONVERSION, CANONICAL_SCORE_CONVERSION, 'official_score_conversion')]

def parser_context(candidate, tmp_path, bucket):
    observed = []

    def parse(output_directory, context):
        observed.append(context)
        return []
    request = WorkerOutputRequest(candidate, tmp_path, TargetConstraint('role-view-fixture', 'protein', chain_ids=['A']), 'role-view-tick', parent_result_id=candidate.parent_result_id or '', parent_method_family='proteinmpnn_redesign', runtime_bucket_id=bucket)
    output = process_worker_output(request, parser_registry=OutputParserRegistry(af2_refilter=parse))
    assert output.parser_error is None
    assert observed == [output.parser_context]
    return output.parser_context

@pytest.mark.parametrize('profile', ['target_frame_campaign'])
@pytest.mark.parametrize('candidate_id, raw_role, effective_role, credit', CASES)
def test_role_display_agrees_with_parser_and_dispatch_omits_derived_labels(tmp_path, monkeypatch, profile, candidate_id, raw_role, effective_role, credit):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    candidate = ActionCandidate(candidate_id, [], 'parent-fixture', 'structure_refilter', {}, refilter_role=raw_role)
    cap = default_registry().get(candidate.method_family)
    assert cap is not None and cap.outputs_diagnostic_only is False
    assert cap.runtime_bucket_id
    before = to_jsonable(candidate)
    before_hash = digest(before)
    view = supervisor._candidate_for_prompt(candidate)
    context = parser_context(candidate, tmp_path, cap.runtime_bucket_id)
    audit = controller._dispatch_record_metadata(cand=candidate)
    assert view['refilter_role'] == context.refilter_role == effective_role
    assert 'refilter_role' not in audit
    assert 'score_credit_basis' not in audit
    if profile == 'legacy':
        assert view['score_credit_basis'] == credit
    else:
        assert 'score_credit_basis' not in view
        assert 'capability_role' not in view
        assert 'intent_contract' in view
    assert candidate.refilter_role == raw_role
    assert to_jsonable(candidate) == before
    assert digest(to_jsonable(candidate)) == before_hash



@pytest.mark.parametrize('family',['fake_generator','proteinmpnn_redesign','complexa_best_of_n'])
def test_non_af2_family_display_keeps_candidate_identity_and_shared_capability_owner(monkeypatch,family,fake_generator):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE','target_frame_campaign')
    candidate=ActionCandidate('non-af2-display-fixture',[],None,family,{})
    cap=default_registry().get(family)
    assert cap is not None
    before=to_jsonable(candidate);view=supervisor._candidate_for_prompt(candidate)
    assert view['refilter_role'] is None and view['method_family']==family
    assert 'score_credit_basis' not in view and 'capability_role' not in view
    assert 'score_credit_basis' not in controller._dispatch_record_metadata(cand=candidate)
    assert to_jsonable(candidate)==before

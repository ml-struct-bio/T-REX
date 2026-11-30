"""Current launches omit fallback; historical rows and LLM call flags retain it.

These CPU fixtures exercise selection, real approval, restart replay and retained
read owners. Provider responses are injected at the existing supervision seam;
no worker, provider or scheduler executes.
"""

from trex.tests.fixtures.campaign_control import bridge
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import pytest
from trex import campaign_contract
from trex.analysis import validate_archive
from trex.archive import Archive
from trex.archive_schema import archive_layout
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.identity import digest
from trex.live_tick import _llm_call_record, _prompt_audit_snapshot
from trex.reporting.decisions import launch_reasons
from trex.schemas import LaunchDecision, LLMCallRecord, PlannerOutput, to_jsonable
from trex.selector import SelectorConfig
from trex.supervisor import SupervisorCallConfig
from trex.tests.fixtures.campaign_control import built, campaign
from trex.tests.fixtures.launch_proposal_execution import _proposed
from trex.tick.supervision import SupervisionPhaseDependencies, SupervisionPhaseRequest, run_supervision_phase
SYSTEM = 'Reserved mandatory evaluation; independent system processing text.'
LEGACY = 'Original generic selection explanation; its author is not inferred.'
TRACE = 'Compare the measured alternative while preserving its parent.'
FORMS = ['current']
CURRENT_FIELDS = ['launch_id', 'tick_id', 'candidate_id', 'status', 'mode', 'system_reason']



def _fixture_launch(form, index=0):
    assert form == 'current'
    return LaunchDecision(f'launch-{index}', 'selection-tick', f'candidate-{index}', 'selected', 'explore', SYSTEM)

@pytest.mark.parametrize('bad_kwargs,error', [({'fallback': True}, TypeError), ({'mode': {}}, ValueError), ({'system_reason': []}, ValueError)])
def test_current_constructor_does_not_accept_removed_flag_or_wrong_field_types(bad_kwargs, error):
    raw = to_jsonable(_fixture_launch('current'))
    raw.update(bad_kwargs)
    with pytest.raises(error):
        LaunchDecision(**raw)

@pytest.mark.parametrize('failure,expected_flag,expected_outcome', [('invalid', True, 'schema_invalid'), ('abstain', True, 'abstain'), ('planner_failure', False, 'ok')])
def test_failed_reasoning_cannot_launch_and_supervision_call_flag_remains_separate(campaign, failure, expected_flag, expected_outcome):
    (adapter, evidence) = campaign
    (hypothesis, candidate) = built(evidence)
    (output, _) = _proposed(evidence, candidate)
    if failure == 'invalid':
        output = replace(output, valid=False, fail_reason='schema_fail: fixture invalid output')
    elif failure == 'abstain':
        output = replace(output, abstain=True)
    planner = PlannerOutput(True, False,  None, [hypothesis], 'fixture', '{}', {})
    request = SupervisionPhaseRequest(evidence=evidence, hypotheses=[hypothesis], candidates=[candidate], planner_fallback_reason='planner_invalid' if failure == 'planner_failure' else None, supervisor_config=SupervisorCallConfig(), tick_id='call-flag-tick', reuse_prior_plan=False, reuse_mode_mixture=None)
    calls = []

    def provider_result(*args, **kwargs):
        calls.append((args, kwargs))
        return output
    dependencies = SupervisionPhaseDependencies(call_supervisor=provider_result, build_llm_call_record=_llm_call_record, build_prompt_audit_snapshot=_prompt_audit_snapshot)
    ledger_before = adapter.ledger.path.read_bytes()
    launches_before = to_jsonable(list(adapter.archive.iter_records(LaunchDecision)))
    phase = run_supervision_phase(request, dependencies)
    assert len(calls) == 1
    assert phase.llm_call_record.fallback_triggered is expected_flag
    assert phase.llm_call_record.provider_usage['call_outcome'] == expected_outcome
    assert phase.llm_call_record.provider_usage['invoked'] is True
    (chosen, debug) = campaign_contract.select_launches(evidence, [candidate], phase.supervisor_output, slots=1, tick_id=request.tick_id, fallback_reason=phase.fallback_reason)
    assert chosen == []
    assert debug['stop_reason'] == 'no_new_authority_on_llm_failure_or_abstention'
    adapter.archive.append(phase.llm_call_record)
    stored = list(Archive(adapter.archive.root).iter_records(LLMCallRecord))[-1]
    assert stored.fallback_triggered is expected_flag
    assert stored.provider_usage['call_outcome'] == expected_outcome
    assert to_jsonable(list(adapter.archive.iter_records(LaunchDecision))) == launches_before
    assert adapter.ledger.path.read_bytes() == ledger_before

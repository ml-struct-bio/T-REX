"""gpu_h_since_last_su states its own basis.

The value is recorded process GPU-h (completed + in-flight) since the SU high-water mark
last rose, while the campaign objective divides by allocated worker-wall GPU-h. The prompt
shows the basis beside the value; the note alters neither the value nor any consumer of it.
"""
from dataclasses import replace
import json
import pytest
from trex import planner, supervisor
from trex.execution import campaign_runtime as runtime
from trex.schemas import to_jsonable
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign  # noqa: F401


def _body(adapter, evidence, hypothesis, candidate, role):
    evidence = runtime.project_evidence(adapter, evidence, actions=[candidate],
                                        classified_results=[], spawning_actions={}, slots=1)
    if role == "planner":
        return json.loads(planner.build_user_prompt(evidence, [to_jsonable(hypothesis)], []))
    return json.loads(supervisor.build_user_prompt(evidence, [hypothesis], [candidate]))


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_dry_spell_value_carries_its_basis(ready_current_campaign, role):
    adapter, evidence, hypothesis, candidate = ready_current_campaign
    body = _body(adapter, replace(evidence, gpu_h_since_last_su=2.5), hypothesis, candidate, role)
    assert body["evidence"]["gpu_h_since_last_su"] == 2.5
    scope = body["evidence"]["gpu_h_since_last_su_scope"]
    assert "recorded process GPU-h" in scope and "not worker-wall" in scope


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_no_basis_note_without_a_value(ready_current_campaign, role):
    adapter, evidence, hypothesis, candidate = ready_current_campaign
    body = _body(adapter, replace(evidence, gpu_h_since_last_su=None), hypothesis, candidate, role)
    assert "gpu_h_since_last_su_scope" not in body["evidence"]

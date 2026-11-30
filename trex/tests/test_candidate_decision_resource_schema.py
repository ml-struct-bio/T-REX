"""Current reviews omit inactive tiers; historical tiers and actual resources stay exact."""

from trex.tests.fixtures.campaign_control import bridge
from copy import deepcopy
from dataclasses import fields
import inspect
import json
import pytest
from trex import campaign_contract, supervisor
from trex.archive import Archive, RECORD_FILES
from trex.archive_schema import archive_layout
from trex.execution.control_actions import apply_actions
from trex.identity import digest
from trex.record_reconstruction import _reconstruct
from trex.schemas import SupervisorOutput, to_jsonable
from trex.tests.fixtures.candidate_decision_rank_schema import current
from trex.tests.fixtures.campaign_control import campaign, built, action

def test_current_selection_and_real_admission_keep_concrete_budget_lease_and_review(campaign):
    (adapter, evidence) = campaign
    (h, c) = built(evidence)
    for row in (h, c):
        adapter.archive.append(row)
    [decision] = supervisor._materialize_decisions({'candidate_decisions': [to_jsonable(current(c.candidate_id))]})
    request = action(evidence, c, budget=0.2)
    increment = deepcopy(request['resource_increment'])
    out = SupervisorOutput(True, False,  None, {}, [decision], 'Existing review', '{}', {'resolved_model_status': 'verified'}, [request])
    (launches, _) = campaign_contract.select_launches(evidence, [c], out, slots=1, tick_id='resource-test', fallback_reason=None)
    assert [x.candidate_id for x in launches] == [c.candidate_id]
    apply_actions(adapter, evidence.task_context, [request], [c], decision_id='resource-test', selected_launches=launches, candidate_decisions=[decision], ranked_candidate_ids=[c.candidate_id])
    batch = adapter.ledger.read()['batches'][c.candidate_id]
    assert batch['cap_gpu_h'] == increment['gpu_h'] == 0.2
    assert batch['lease_expires_at'] == increment['lease_expires_at']
    assert batch['next_review_after_s'] == increment['next_review_after_s']
    assert batch['approval_action']['resource_increment'] == increment
    assert not hasattr(decision, 'resource_class') and (not hasattr(launches[0], 'resource_class_concrete'))

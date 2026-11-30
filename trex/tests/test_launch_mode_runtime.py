"""Flat launch modes preserve actual admission, replay and exact dispatch links."""

from trex.tests.fixtures.campaign_control import bridge
from dataclasses import replace
import pytest
from trex import campaign_contract
from trex.archive import Archive
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.live_tick import _execution_realization_summary
from trex.schemas import LaunchDecision, to_jsonable
from trex.tests.fixtures.campaign_control import campaign, built
from trex.tests.fixtures.launch_proposal_execution import _proposed
from trex.tests.fixtures.launch_exact_attribution import _case

def _selected(evidence, candidate):
    (out, _) = _proposed(evidence, candidate)
    (launches, _) = campaign_contract.select_launches(evidence, [candidate], out, slots=1, tick_id='T-select', fallback_reason=None)
    [launch] = launches
    return (out, launch)



def test_current_selection_has_flat_mode(campaign):
    """A current selection stores a flat launch mode and no concrete resource class."""
    (_, evidence) = campaign
    (_, candidate) = built(evidence)
    (_, launch) = _selected(evidence, candidate)
    row = to_jsonable(launch)
    assert row.get('mode') == 'explore'
    assert 'resource_class_concrete' not in row

def test_approved_outbox_replays_exact_current_shape(campaign):
    (adapter,evidence)=campaign
    (_,candidate)=built(evidence)
    (out,launch)=_selected(evidence,candidate)
    original=to_jsonable(launch)
    approved=apply_actions(adapter,evidence.task_context,out.actions,[candidate],decision_id='mode-shape-proof',selected_launches=[launch],candidate_decisions=out.candidate_decisions)
    assert candidate.candidate_id in approved
    assert adapter.ledger.read()['batches'][candidate.candidate_id]['approved_launch']==original
    pending=[]
    runtime.queue_approved_generation(adapter,pending)
    assert pending==[candidate.candidate_id]
    path=adapter.archive.root/'launch_decisions.jsonl';before=path.read_bytes()
    [stored]=[row for row in Archive(adapter.archive.root).iter_records(LaunchDecision) if row.candidate_id==candidate.candidate_id]
    assert to_jsonable(stored)==original
    runtime.queue_approved_generation(adapter,pending)
    assert path.read_bytes()==before and pending==[candidate.candidate_id]
    assert adapter.ledger.read()['batches'][candidate.candidate_id]['approved_launch']==original
    adapter.archive.append(replace(stored,mode='rescue'))
    with pytest.raises(ValueError,match='Approved outbox launch conflicts with archive'):
        runtime.queue_approved_generation(adapter,[])



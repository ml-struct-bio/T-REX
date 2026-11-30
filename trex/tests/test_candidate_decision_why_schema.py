"""Trace-backed current choices and independent historical scalar reasons stay exact."""

from trex.tests.fixtures.campaign_control import bridge
from trex.schemas import CandidateDecision
from trex.tests.fixtures.decision_views import decision_reason
from copy import deepcopy
from dataclasses import fields, replace
import inspect
import json
from types import SimpleNamespace
import pytest
from trex import campaign_contract, supervisor
from trex.archive import Archive, RECORD_FILES
from trex.archive_schema import archive_layout
from trex.identity import digest
from trex.output_compaction import adapt_supervisor
from trex.record_reconstruction import _reconstruct
from trex.schemas import SupervisorOutput, LaunchDecision, DispatchRecord, to_jsonable
from trex.tests.fixtures.candidate_decision_rank_schema import current
from trex.tests.fixtures.campaign_control import campaign, built, action

def test_actual_launch_and_dispatch_reasons_survive_current_scalar_removal(campaign):
    (adapter, evidence) = campaign
    (h, c) = built(evidence)
    for row in (h, c):
        adapter.archive.append(row)
    [decision] = supervisor._materialize_decisions({'candidate_decisions': [to_jsonable(current(c.candidate_id))]})
    out = SupervisorOutput(True, False,  None, {}, [decision], 'Existing review', '{}', {'resolved_model_status': 'verified'}, [action(evidence, c)])
    ([launch], _) = campaign_contract.select_launches(evidence, [c], out, slots=1, tick_id='why-test', fallback_reason=None)
    assert not hasattr(decision, 'why') and launch.system_reason is None
    dispatch = DispatchRecord(dispatch_id='dispatch', tick_id='why-test', candidate_id=c.candidate_id, launch_id=launch.launch_id, status='dispatch_failed', method_family=c.method_family, system_reason='Original worker-start failure')
    adapter.archive.append(launch)
    adapter.archive.append(dispatch)
    resumed = Archive(adapter.archive.root)
    assert list(resumed.iter_records(LaunchDecision))[-1].system_reason is None
    assert list(resumed.iter_records(DispatchRecord))[-1].system_reason == 'Original worker-start failure'

def test_current_materialization_omits_extra_scalar_reason_and_retains_actual_trace(monkeypatch):
    raw = to_jsonable(current())
    payload = {**raw, 'why': 'Extra raw scalar reason'}
    before = deepcopy(payload)
    [new] = supervisor._materialize_decisions({'candidate_decisions': [payload]})
    assert type(new) is CandidateDecision and (not hasattr(new, 'why'))
    assert to_jsonable(new) == raw and payload == before
    assert decision_reason(new) == raw['reasoning_trace']

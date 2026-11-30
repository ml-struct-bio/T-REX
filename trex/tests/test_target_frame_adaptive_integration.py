"""CPU-only checks for the target-frame launch/supervision and citation failures."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from trex import supervisor
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.llm.base import LLMResponse
from trex.execution import worker_supervision as ws
from trex.execution.adaptive_progress import AdaptiveTimeoutConfig
from trex.campaign.runtime.worker import WorkerSlot
from trex.tests.fixtures.reference_call_paths import _supervisor_case
from trex.tests.fixtures.supervisor_duplicate_priority import _dec


def response(candidate, ref):
    return json.dumps({'abstain': False, 'confidence': .7, 'rationale': 'fixture',
        'mode_mixture': {'exploit': 1., 'rescue': 0., 'explore': 0.},
        'candidate_decisions': [{**_dec(candidate.candidate_id, 'exploit', 1), 'evidence_refs': [ref]}], 'actions': []})




def test_failed_reference_repair_never_bypasses_validator(monkeypatch, campaign):
    ev, h, c = _supervisor_case(campaign)
    raw = response(c, 'evidence.objective_summary.nonexistent')
    client = MagicMock(); client.chat.return_value = LLMResponse(text=raw, usage={})
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **kw: client)
    result = supervisor.call_supervisor(ev, [h], [c], cfg=supervisor.SupervisorCallConfig(timeout_s=90))
    assert not result.valid and client.chat.call_count == 1
    assert 'no_resolvable_evidence_refs' in result.fail_reason


def test_no_repair_after_original_call_time_budget(monkeypatch, campaign):
    ev, h, c = _supervisor_case(campaign)
    raw = response(c, 'evidence.objective_summary.remaining_wall_h')
    client = MagicMock(); client.chat.return_value = LLMResponse(text=raw, usage={})
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **kw: client)
    clock = {'now': 0.}
    def original_response(*args, **kwargs):
        clock['now'] = 91.
        return LLMResponse(text=raw, usage={})
    client.chat.side_effect = original_response
    monkeypatch.setattr(supervisor.time, 'monotonic', lambda: clock['now'])
    result = supervisor.call_supervisor(ev, [h], [c], cfg=supervisor.SupervisorCallConfig(timeout_s=90))
    assert not result.valid and client.chat.call_count == 1


def make_slot(tmp_path):
    progress = tmp_path / 'trex_progress.jsonl'
    progress.write_text(json.dumps({'schema_version': 1, 'event': 'progress',
        'timestamp': 5300, 'candidate_id': 'c', 'protocol_id': 'p', 'trial_id': 't',
        'completed_work': 1, 'phase': 'af2_score',
        'canonical_metrics': {'pLDDT': 80, 'iPAE': .2, 'binder_scRMSD': 2}})+'\n')
    slot = WorkerSlot(0, '0', launched_at=0, out_dir=tmp_path/'native',
        cand=SimpleNamespace(candidate_id='c', method_family='complexa_beam'),
        proc=SimpleNamespace(poll=lambda:None, _trex_progress_path=progress, _trex_progress_protocol_id="p"))
    deps = ws.WorkerSupervisionDependencies(MagicMock(return_value=0), MagicMock(),
        MagicMock(return_value=0), lambda _:5400, MagicMock())
    return slot, deps


def test_no_extension_when_audit_write_fails(tmp_path, monkeypatch):
    slot, deps = make_slot(tmp_path)
    monkeypatch.setattr(ws, 'audit_timeout_decision', MagicMock(side_effect=OSError('fixture')))
    report = ws.supervise_worker_slots([slot], archive=object(), target=object(),
        auto_chain_sequence=[0], dependencies=deps, clock=lambda:5500,
        adaptive_config=AdaptiveTimeoutConfig(enabled=True))
    assert report.timed_out_workers == 1
    deps.terminate_worker_process.assert_called_once()


def test_refinement_log_uses_launch_directory(tmp_path, monkeypatch):
    # The bounded refinement extension is an explicit opt-in.
    monkeypatch.setenv("TREX_COMPLEXA_REFINEMENT_EXTENSION", "1")
    slot, deps = make_slot(tmp_path)
    (tmp_path/'worker.log').write_text('Refined sample 1/4 in 50s\n')
    report = ws.supervise_worker_slots([slot], archive=object(), target=object(),
        auto_chain_sequence=[0], dependencies=deps, clock=lambda:5500,
        adaptive_config=AdaptiveTimeoutConfig(enabled=False))
    assert report.timed_out_workers == 0 and slot.prev_yield_n == 1


def test_free_clears_adaptive_audit_state():
    slot=WorkerSlot(0,'0',adaptive_timeout_audit_key='prior-candidate')
    slot.free()
    assert slot.adaptive_timeout_audit_key == ''




def test_diagnosis_catalog_is_not_presented_as_observed_intervention():
    from dataclasses import replace
    from trex.diagnosis_outcome import compute_diagnosis_outcomes, format_diagnosis_outcomes_tldr
    from trex.tests.fixtures.diagnostic_flow_e2e import _complexa
    parent = _complexa('p', iptm=.5, strict=False, su_bin='p')
    child = replace(_complexa('c', iptm=.85, strict=True, su_bin='c'), parent_ids=['p'])
    out = compute_diagnosis_outcomes([parent, child])
    row = out['ipTM']
    assert row['attempts'] == row['improved'] == 1
    assert row['distinct_parent_count'] == row['distinct_launch_count'] == 1
    assert row['observed_families'] == {'complexa_beam': {'attempts': 1, 'improved': 1}}
    assert row['lever_scope'] == 'capability_catalog_not_tested_intervention'
    assert 'not demonstrated causes' in format_diagnosis_outcomes_tldr(out)


def test_capability_reports_effective_adaptive_policy(monkeypatch):
    from trex.capability_registry import default_registry
    monkeypatch.setenv('TREX_ADAPTIVE_TIMEOUT', '1')
    monkeypatch.setenv('TREX_ADAPTIVE_MAX_EXTENSION_S', '10800')
    note = default_registry().get('complexa_beam').notes
    assert '10800' in note and 'even when sequence refinement is disabled' in note
    assert 'not a runtime estimate' in note

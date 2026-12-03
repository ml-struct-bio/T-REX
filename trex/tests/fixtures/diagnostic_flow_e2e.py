"""Fixtures and helpers that ``test_diagnostic_flow_e2e.py`` shares with other test modules."""
from __future__ import annotations

from trex.tests.fixtures.archive_views import append_all
import json
from dataclasses import replace
from unittest.mock import Mock
from trex import planner, supervisor
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.tests.fixtures.campaign_control import campaign
from trex.tests.fixtures.role_dialogue import reply
from trex.evidence_reducer import reduce_evidence
from trex.schemas import ResultRecord
from trex.tests.fixtures.planner_reply import planner_reply


def _complexa(rid: str, *, iptm: float, strict: bool, su_bin: str, min_ipae: float=0.05, ipae: float | None=None) -> ResultRecord:
    return ResultRecord(result_id=rid, parent_ids=[], target_id='t1', method_family='complexa_beam',  metrics={'pLDDT': 93.0, 'iPAE': ipae if ipae is not None else 0.18 if strict else 0.26, 'binder_scRMSD': 1.1, 'complexa_native_ipTM': iptm, 'complexa_native_min_ipae': min_ipae, 'complexa_native_avg_ipsae': 0.58, 'complexa_native_max_ipsae': 0.62},   gpu_h=0.5, exit_status='ok', bins={'foldseek_su': su_bin})


def _reduce(recs):
    return reduce_evidence(tick_id='t1', target_id='t1', target_class='test', elapsed_wall_h=12.0, remaining_wall_h=36.0, pending_children=0, recorded_gpu_h_total=10.0, all_results=recs, window_results=recs, run_su_count=5, run_su_count_delta=2, duplicate_fraction=0.1, near_miss_count=3, top_bin_share=0.4,    near_miss_cluster_by_result_id={})


def _prepared_diagnostics(campaign, records, tick, evidence=None):
    from trex.evaluation_policy import record_binding
    adapter, _ = campaign
    if evidence is None:
        evidence = _reduce(records)
    records = [replace(row, target_id=adapter.target.target_id,
                       bins={**row.bins, **record_binding(adapter.evaluation_policy)}) for row in records]
    append_all(adapter.archive, records)
    evidence = replace(evidence, tick_id=tick, target_id=adapter.target.target_id)
    adapter.archive.append(evidence)
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    return adapter, evidence, records


def _verify_role_diagnostic_lookup(adapter, evidence, role, monkeypatch, verify, extra_refs=()):
    context = evidence.task_context
    summary_ref = context['summary_ref']
    refs = [summary_ref, *extra_refs]
    original = {path: path.read_bytes() for path in (adapter.archive.root / 'result_records.jsonl',
                                                   adapter.archive.root / 'evidence_summaries.jsonl')}
    snapshot = runtime.load_snapshot(adapter, context['snapshot_id'])
    rows = {ref['local_id']: snapshot.resolve(runtime.RecordRef(**ref)) for ref in refs}
    assert all(digest(rows[ref['local_id']]) == ref['row_sha256'] for ref in refs)
    verify(rows)
    client = Mock()
    def respond(messages, **kwargs):
        sent = json.loads(messages[0]['content'])
        assert 'diagnostic_metric_stats' not in sent['evidence']
        assert sent['evidence']['presentation']['full_summary_ref'] == summary_ref
        decision = {'abstain': True, 'confidence': .7,
                    'rationale': 'Read the presented diagnostic facts; further model evidence is needed.'}
        if role == 'planner':
            decision = planner_reply(**decision)
        else:
            decision.update(mode_mixture={'exploit': 0, 'rescue': 0, 'explore': 1},
                            candidate_decisions=[], actions=[])
        return reply(decision)
    client.chat.side_effect = respond
    module = planner if role == 'planner' else supervisor
    monkeypatch.setattr(module, 'create_client', lambda *args, **kwargs: client)
    if role == 'planner':
        output = planner.call_planner(evidence, [], [], tick_id_int=1)
    else:
        output = supervisor.call_supervisor(evidence, [], [])
    assert output.valid, output.fail_reason
    assert client.chat.call_count == 1
    assert {path: path.read_bytes() for path in original} == original

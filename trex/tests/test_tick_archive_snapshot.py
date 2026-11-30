"""Contracts for pre-tick archive reads and bounded trajectory context."""
from __future__ import annotations
from trex.tests.fixtures.archive_views import append_all, active_hypotheses
from trex.schemas import ActionCandidate
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from trex.archive import Archive
from trex.schemas import ActionCandidate, DispatchRecord, HypothesisCard, LLMCallRecord, LaunchDecision, ResultRecord, SupervisorDecision
from trex.tick import build_recent_tick_trajectory, load_tick_archive_snapshot, resolve_warmstart_coverage

def _action(candidate_id: str, family: str, *, config_delta: dict | None=None) -> ActionCandidate:
    return ActionCandidate(candidate_id=candidate_id, parent_result_id=None, method_family=family, config_delta=config_delta or {}, hypothesis_refs=[])

def _result(result_id: str, *, target_id: str='target-1', parent_ids: list[str] | None=None) -> ResultRecord:
    return ResultRecord(result_id=result_id, parent_ids=parent_ids or [], target_id=target_id, method_family='complexa_beam',  metrics={},   gpu_h=0.5, exit_status='ok')

def _hypothesis(hypothesis_id: str, *, target_id: str='target-1', tick_created: int=1) -> HypothesisCard:
    return HypothesisCard(hypothesis_id=hypothesis_id, tick_created=tick_created, evidence_refs=['baseline'], description='Canonical scoring improves interface confidence.', proposals=[{'method_family': family, 'config_delta': {}.get(family, {})} for family in ['complexa_beam']])

def _launch(candidate_id: str, *, status: str='selected') -> LaunchDecision:
    return LaunchDecision(launch_id=f'launch-{candidate_id}-{status}', tick_id='tick-1', candidate_id=candidate_id, status=status, mode=None, system_reason='test')

def _llm_call(call_id: str, status: str, latency_s: float, *, confidence: float | None=None, abstain: bool=False, fallback: bool=False) -> LLMCallRecord:
    return LLMCallRecord(call_id=call_id, tick_id='tick-1', role='planner', model='model-1', model_digest=None, prompt_hash=f'hash-{call_id}', latency_s=latency_s, tokens_in=10, tokens_out=5, parse_status=status,  abstain=abstain, fallback_triggered=fallback)

def test_archive_snapshot_preserves_target_and_latest_row_views(tmp_path: Path) -> None:
    archive = Archive(tmp_path / 'archive', target_id='target-1')
    warmstart = _action('warmstart_complexa', 'complexa_beam')
    rejected = _action('candidate-rejected', 'complexa_mcts')
    archive.append(warmstart)
    archive.append(rejected)
    archive.append(_result('result-target', parent_ids=['unknown', warmstart.candidate_id]))
    archive.append(_result('result-other-target', target_id='target-2', parent_ids=[warmstart.candidate_id]))
    first_revision = _hypothesis('hypothesis-revised')
    active = _hypothesis('hypothesis-active', tick_created=2)
    archive.append(first_revision)
    archive.append(replace(first_revision, description='Revised exact question description'))
    archive.append(active)
    archive.append(_launch(warmstart.candidate_id))
    archive.append(_launch(rejected.candidate_id, status='rejected'))
    archive.append(DispatchRecord(dispatch_id='dispatch-started', tick_id='tick-1', candidate_id=warmstart.candidate_id, status='started'))
    archive.append(DispatchRecord(dispatch_id='dispatch-failed', tick_id='tick-1', candidate_id=rejected.candidate_id, status='dispatch_failed'))
    archive.append(SupervisorDecision(tick_id='tick-1', mode_mixture={'exploit': 1.0}, candidate_decisions=[], clamps_applied=[], fallback_used=False, rationale='test'))
    archive.append(_llm_call('call-1', 'ok', 1.0))
    snapshot = load_tick_archive_snapshot(archive, 'target-1')
    assert [result.result_id for result in snapshot.target_results] == ['result-target']
    assert [action.candidate_id for action in snapshot.actions] == ['warmstart_complexa', 'candidate-rejected']
    assert [(hypothesis.hypothesis_id, hypothesis.description) for hypothesis in snapshot.latest_target_hypotheses] == [('hypothesis-revised', 'Revised exact question description'), ('hypothesis-active', active.description)]
    assert not hasattr(snapshot, 'lifecycle_hypotheses')
    assert snapshot.active_hypotheses == tuple(active_hypotheses(archive, target_id='target-1', limit=8))
    assert snapshot.launched_decisions == (_launch(warmstart.candidate_id),)
    assert len(snapshot.dispatch_records) == 2
    assert snapshot.evidence_records == ()
    assert snapshot.prior_target_evidence == ()
    assert len(snapshot.supervisor_decisions) == 1
    assert len(snapshot.llm_call_records) == 1
    assert snapshot.spawning_action_by_result_id == {'result-target': warmstart}

def test_warmstart_coverage_reports_completed_missing_and_seen() -> None:
    actions = (_action('warmstart_complexa', 'complexa_beam'), _action('candidate-complexa_mcts', 'complexa_mcts'))
    coverage = resolve_warmstart_coverage(actions=actions, launched_decisions=(_launch('warmstart_complexa'),), required_families=('complexa_beam', 'complexa_mcts', 'boltzgen'), unavailable_families=('boltzgen',))
    assert coverage.completed_families == frozenset({'complexa_beam'})
    assert coverage.missing_families == frozenset({'complexa_mcts'})
    assert not coverage.seen
    complete = resolve_warmstart_coverage(actions=actions, launched_decisions=(_launch('warmstart_complexa'),), required_families=('complexa_beam', 'boltzgen'), unavailable_families=('boltzgen',))
    assert complete.seen
    assert not complete.missing_families

def test_trajectory_uses_started_dispatches_without_hiding_late_sorted_knobs() -> None:
    actions = (_action('candidate-a', 'complexa_mcts', config_delta={'zeta': 6, 'beta': 2, 'alpha': 1, 'gamma': 3, 'epsilon': 5, 'delta': 4}), _action('candidate-b', 'complexa_mcts', config_delta={'temperature': 0.2}), _action('candidate-failed', 'complexa_beam'))
    dispatches = (DispatchRecord('d-a', 'tick-2', 'candidate-a', 'started'), DispatchRecord('d-b', 'tick-2', 'candidate-b', 'started'), DispatchRecord('d-failed', 'tick-2', 'candidate-failed', 'dispatch_failed'))
    evidence = [SimpleNamespace(tick_id=f'tick-{index}', state_label='productive' if index == 2 else 'low_evidence', strict_count=index, run_su_count=index + 1, run_su_count_delta=1, near_miss_count=index + 2) for index in range(3)]
    trajectory = build_recent_tick_trajectory(prior_evidence=evidence, actions=actions, dispatch_records=dispatches, max_ticks=2)
    assert [entry['tick_id'] for entry in trajectory] == ['tick-1', 'tick-2']
    assert trajectory[0]['launches'] == []
    assert trajectory[1]['n_launches'] == 2
    assert trajectory[1]['dominant_family'] == 'complexa_mcts'
    assert trajectory[1]['launches'][0] == {'family': 'complexa_mcts', 'key_knobs': ['alpha', 'beta', 'delta', 'epsilon', 'gamma', 'zeta'], 'config_delta': {'alpha': 1, 'beta': 2, 'delta': 4, 'epsilon': 5, 'gamma': 3, 'zeta': 6}}

def test_llm_history_preserves_individual_failures_without_summary_flag(tmp_path: Path) -> None:
    from trex.schemas import EvidenceSummary, to_jsonable
    from dataclasses import fields
    calls = (
        _llm_call('ok', 'ok', 1.0),
        replace(_llm_call('parse', 'parse_fail', 2.0, fallback=True), fail_reason='parse_fail: invalid JSON'),
        replace(_llm_call('schema', 'schema_fail', 3.0), fail_reason='schema_fail: invalid rank'),
        _llm_call('abstain', 'ok', 4.0, abstain=True),
    )
    archive = Archive(tmp_path / 'failure-history', target_id='target-1')
    append_all(archive, calls)
    captured = load_tick_archive_snapshot(Archive(archive.root), 'target-1').llm_call_records
    assert [to_jsonable(call) for call in captured] == [to_jsonable(call) for call in calls]
    assert [call.parse_status for call in captured] == ['ok', 'parse_fail', 'schema_fail', 'ok']
    assert captured[1].fallback_triggered and captured[1].fail_reason == 'parse_fail: invalid JSON'
    assert captured[-1].abstain and not captured[-1].fallback_triggered
    assert 'recent_fallback_high' not in {field.name for field in fields(EvidenceSummary)}


def test_live_history_rows_survive_other_readers_appends_and_clustering(tmp_path):
    from trex.identity import archive_uuid, digest
    from trex.schemas import to_jsonable
    from trex.tests.fixtures.planner_parsing import _empty_evidence

    archive = Archive(tmp_path, target_id="target-1")
    origin = archive_uuid(tmp_path, create=True)
    evidence = replace(_empty_evidence(), target_id="target-1",
                       task_context={"history": ["original"]})
    call = replace(_llm_call("planner-decision", "ok", .1),
                   prompt_audit={"evidence_ref": {"archive_id": origin, "kind": "evidence",
                                "local_id": evidence.tick_id, "row_sha256": digest(to_jsonable(evidence))}},
                   response_text='{"cards":[],"abstain":false,"state_label":"low_evidence","rationale":"First tick."}')
    append_all(archive, (evidence, call, _result("r1")))
    live = load_tick_archive_snapshot(archive, "target-1", borrow_history=True)
    private = load_tick_archive_snapshot(archive, "target-1")
    private.evidence_records[0].task_context["history"].clear()
    private.llm_call_records[0].prompt_audit["evidence_ref"].clear()
    live.target_results[0].bins["cluster"] = "derived"
    # A second archive handle appends while the controller still holds its snapshot.
    Archive(tmp_path).append(replace(call, call_id="later-call"))
    assert len(live.llm_call_records) == 1
    history = build_recent_tick_trajectory(prior_evidence=live.prior_target_evidence, actions=(),
        dispatch_records=(), llm_call_records=live.llm_call_records, archive_id=origin)
    assessment = history[0]["planner_assessment"]
    assert assessment["source_call"]["call_id"] == "planner-decision"
    assessment["input_ref"].clear()
    next_tick = load_tick_archive_snapshot(archive, "target-1", borrow_history=True)
    assert len(next_tick.llm_call_records) == 2
    assert next_tick.evidence_records[0] == evidence
    assert next_tick.llm_call_records[0] == call
    assert "cluster" not in next_tick.target_results[0].bins

    from trex.live_tick import run_live_tick
    from trex.schemas import TargetConstraint
    from trex.tick.config import FoldseekConfig, LiveTickConfig
    report = run_live_tick(archive, TargetConstraint("target-1", "protein", chain_ids=["A"]),
                           tick_id="t2", tick_id_int=2, elapsed_wall_h=.1, remaining_wall_h=1,
                           cfg=LiveTickConfig(foldseek=FoldseekConfig(enabled=False)), evidence_only=True)
    assert report["evidence_only"]
    assert next_tick.evidence_records[0] == evidence and next_tick.llm_call_records[0] == call
    reopened = load_tick_archive_snapshot(Archive(tmp_path, target_id="target-1"), "target-1")
    assert reopened.evidence_records == next_tick.evidence_records
    assert reopened.llm_call_records == next_tick.llm_call_records

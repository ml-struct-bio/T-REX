"""Per-tick clustering threads, planning-fault continuation and decision-phase idle accounting."""
from pathlib import Path
from unittest.mock import patch

import pytest

from trex import clustering_cache as cc
from trex import decision_phase
from trex.execution.scheduler_accounting import SchedulerMeter, read_observations
from trex.foldseek_clusterer import ClusteringResult, live_pool_foldseek_threads
from trex.tests.fixtures.clustering_cache import _pdb, _result  # noqa: F401


# ---- A. Foldseek threads of the per-tick evidence pools ----------------------------------

def test_live_pool_threads_are_capped_by_half_the_available_cpus(monkeypatch):
    import os
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(32)))
    assert live_pool_foldseek_threads() == 8
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(6)))
    assert live_pool_foldseek_threads() == 3
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0})
    assert live_pool_foldseek_threads() == 1


def test_threads_reach_foldseek_and_separate_the_cache_key_only_when_not_one(monkeypatch, tmp_path: Path):
    cc.clear_clustering_caches()
    p = tmp_path / "r1.pdb"
    _pdb(p, x=0.0)
    recs = [_result("r1", p)]
    seen = []

    def fake_cluster(*args, **kwargs):
        seen.append(kwargs.get("threads"))
        return ClusteringResult(cluster_by_result_id={"r1": "foldseek:r1"}, n_structures=1, n_clusters=1,
                                status="ok")
    monkeypatch.setattr(cc, "cluster_archive_pdbs", fake_cluster)
    one = cc.cluster_archive_pdbs_cached(recs, target_id="t1")
    eight = cc.cluster_archive_pdbs_cached(recs, target_id="t1", threads=8)
    assert seen == [None, 8], "a one-thread call keeps the default call; eight threads is passed on"
    assert one.provenance["input_fingerprint"] != eight.provenance["input_fingerprint"]
    key_args = dict(target_id="t1", foldseek_binary="foldseek", min_tm_score=0.6, only_result_ids=None,
                    structure_scope="binder_chain", binder_chain_id="B", alignment_type=1)
    assert cc._foldseek_input_fingerprint(recs, **key_args) == cc._foldseek_input_fingerprint(
        recs, **key_args, threads=1), "the one-thread key is unchanged"


@patch.dict("os.environ", {"TREX_CAMPAIGN_GOAL_PROFILE": "structural_campaign",
                            "TREX_CANONICAL_OBSERVATION_PROFILE": "canonical_af2_binder_aligned",
                            "TREX_STRUCTURAL_DIVERSITY_PROFILE": "tm_score_0_6"})
def test_every_evidence_pool_uses_the_live_thread_count(tmp_path, monkeypatch):
    from dataclasses import replace
    from trex.schemas import TargetConstraint
    from trex.tick.config import FoldseekConfig, SequenceDedupConfig
    from trex.tick.evidence_clustering import ResultClusteringRequest, cluster_evidence_results
    import trex.foldseek_clusterer as fc
    monkeypatch.setattr(fc, "live_pool_foldseek_threads", lambda: 8)
    records = []
    for n in range(4):
        path = tmp_path / f"{n}.pdb"
        _pdb(path)
        row = _result(str(n), path)
        records.append(replace(row, method_family="structure_refilter", bins={
            **row.bins, "observation_profile": "canonical_af2_binder_aligned", "evaluation_status": "complete",
            "canonical_primary": "true", "canonical_evaluation_class": "strict",
            "refilter_role": "canonical_score_conversion"}))
    seen = []

    def cluster(rows, **kwargs):
        seen.append((kwargs["pool_scope"], kwargs.get("threads")))
        return ClusteringResult({str(n): str(n // 2) for n in range(4)}, 4, 2, "ok", structure_scope="binder_chain")
    monkeypatch.setattr(cc, "cluster_archive_pdbs_cached", cluster)
    request = ResultClusteringRequest(results=records, target=TargetConstraint("t1", "test"), spawning_actions={},
                                      window_size=60, foldseek_config=FoldseekConfig(),
                                      sequence_config=SequenceDedupConfig())
    cluster_evidence_results(request)
    assert seen and all(threads == 8 for _, threads in seen)
    assert {scope for scope, _ in seen} >= {"tm_score_0_6:all_scored", "tm_score_0_6:canonical_strict"}


# ---- C2. Persistent planning-tick exceptions no longer stop the campaign -------------------

def test_planning_fault_retry_delay_doubles_to_its_bound():
    from trex import controller
    delays = [min(controller.PLANNING_FAULT_MAX_RETRY_S,
                  controller.DECISION_RETRY_S * 2 ** (n - controller.MAX_CONSECUTIVE_LOOP_ERRORS + 1))
              for n in range(controller.MAX_CONSECUTIVE_LOOP_ERRORS, controller.MAX_CONSECUTIVE_LOOP_ERRORS + 6)]
    assert delays == [120.0, 240.0, 480.0, 900.0, 900.0, 900.0]


# ---- D. Decision-phase split of awaiting_llm idle ----------------------------------------

T0 = 1_000_000.0
BARRIER = {"evaluator_health": "healthy", "blocks_planning": False}


class _Slot:
    busy = False
    proc = None
    launched_at = 0.0


def _observe(meter, now, activity=None, phase=None):
    meter.observe([_Slot()], barrier=BARRIER, ready_L=0, pending_generation=0, now=now, activity=activity,
                  decision_phase=phase)


def test_awaiting_llm_idle_is_split_by_decision_phase(tmp_path):
    meter = SchedulerMeter(tmp_path)
    _observe(meter, T0, "awaiting_llm", decision_phase.PREPARING_EVIDENCE)
    _observe(meter, T0 + 90, "awaiting_llm", decision_phase.BUILDING_REQUEST)
    _observe(meter, T0 + 150, "awaiting_llm", decision_phase.AWAITING_RESPONSE)
    _observe(meter, T0 + 240)
    observed = read_observations(tmp_path)
    assert observed["idle_by_cause_gpu_h"] == {"awaiting_llm": pytest.approx(240 / 3600)}, "cause totals unchanged"
    assert observed["awaiting_llm_idle_by_phase_gpu_h"] == {
        "preparing_evidence": pytest.approx(90 / 3600), "building_request": pytest.approx(60 / 3600),
        "awaiting_llm_response": pytest.approx(90 / 3600)}
    assert [i.get("decision_phase") for i in observed["all_intervals"]] == [
        "preparing_evidence", "building_request", "awaiting_llm_response"]


def test_rows_without_a_decision_phase_are_unchanged(tmp_path):
    meter = SchedulerMeter(tmp_path)
    _observe(meter, T0, "awaiting_llm")
    _observe(meter, T0 + 60)
    observed = read_observations(tmp_path)
    assert "awaiting_llm_idle_by_phase_gpu_h" not in observed
    assert all("decision_phase" not in i for i in observed["all_intervals"])


def test_a_phase_needs_awaiting_llm_and_a_known_name(tmp_path):
    meter = SchedulerMeter(tmp_path)
    with pytest.raises(ValueError):
        _observe(meter, T0, "io", decision_phase.BUILDING_REQUEST)
    with pytest.raises(ValueError):
        _observe(meter, T0, "awaiting_llm", "thinking")
    with pytest.raises(ValueError):
        decision_phase.set_phase("thinking")


def test_the_decision_runner_sets_and_clears_the_phase():
    from trex.controller import _DecisionRunner
    runner = _DecisionRunner(asynchronous=False)
    seen = []
    runner.start({"tick_id": "tick001", "kind": "planning"}, lambda: seen.append(decision_phase.current()))
    assert seen == [decision_phase.PREPARING_EVIDENCE] and decision_phase.current() is None


# ---- C1. An unreadable decision-memory view does not fail the planning tick ---------------

from trex import decision_rule_profiles  # noqa: E402
from trex.tests.fixtures.campaign_control import action, campaign  # noqa: E402,F401
from trex.tests.fixtures.tranche_controller import bridge  # noqa: E402,F401


def _run_tick(campaign, monkeypatch, seen):
    from trex import live_tick
    from trex.planner import _materialize_cards
    from trex.schemas import PlannerOutput, SupervisorOutput
    from trex.tests.fixtures.campaign_control import card
    (adapter, _) = campaign
    monkeypatch.setattr(decision_rule_profiles, 'a5x_decision_rules', lambda: True)

    def planner(evidence, **kwargs):
        seen['memory'] = evidence.task_context.get('decision_episode_memory')
        cards = _materialize_cards({'abstain': False, 'confidence': 0.4, 'cards': [card(evidence)],
                                    'rationale': 'fixture'}, target_id=evidence.target_id, tick_id=1)
        return PlannerOutput(True, False, None, cards, 'fixture', '{}', {'resolved_model_status': 'verified'})

    def supervisor(evidence, hypotheses, candidates, **kwargs):
        return SupervisorOutput(True, True, 'fixture abstain', {'explore': 1.0, 'exploit': 0.0, 'rescue': 0.0},
                                [], 'fixture', '{}', {'resolved_model_status': 'verified'}, [])
    monkeypatch.setattr(live_tick, 'call_planner', planner)
    monkeypatch.setattr(live_tick, 'call_supervisor', supervisor)
    live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='tick001', tick_id_int=1, elapsed_wall_h=0.01,
                            remaining_wall_h=1, available_slots_override=1)
    return adapter


def test_a_failing_episode_view_leaves_the_tick_running_and_is_recorded(campaign, monkeypatch):
    import json
    from trex import decision_memory

    def broken(*args, **kwargs):
        raise KeyError('subject_ref')
    monkeypatch.setattr(decision_memory, 'episodes', broken)
    seen = {}
    adapter = _run_tick(campaign, monkeypatch, seen)
    assert 'memory' in seen, "the Planner was called"
    rows = [json.loads(line) for line in (adapter.archive.root / 'controller_errors.jsonl').read_text().splitlines()]
    assert [r['phase'] for r in rows] == ['projection_view:decision_episode_memory']
    assert rows[0]['error_type'] == 'KeyError'


def test_the_planning_deadline_still_ends_the_tick(campaign, monkeypatch):
    from trex import decision_memory
    from trex.execution.deadline import PlanningDeadlineReached

    def deadline(*args, **kwargs):
        raise PlanningDeadlineReached("fixture deadline")
    monkeypatch.setattr(decision_memory, 'episodes', deadline)
    with pytest.raises(PlanningDeadlineReached):
        _run_tick(campaign, monkeypatch, {})

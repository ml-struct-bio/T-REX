"""Structural-diversity profile, typed label conflicts, all-claimed launches and the sequence-only anchor.

* The structural and target-frame campaigns run ``tm_score_0_6`` -- SU / recent strict, collapse/duplicate, the
  near-miss pool and structural roots at Foldseek TM 0.6, fine split off. The ``su_tm08_v1`` profile
  (TM 0.8 for every pool) stays defined and is unit-tested here as a profile; no campaign may select it.
* A ``label_value_conflict`` / ``invalid_complete_metrics`` row earns no SU or near-miss
  credit and is reported as a typed conflict.
* A launch whose finals were all claimed by other launches owes nothing (never awaited) and has no
  evidence of its own.

Foldseek, GPU, native methods and the LLM are never run.
"""
from __future__ import annotations
from trex.decision_rule_profiles import a5x_decision_rules

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from trex import clustering_cache as cache
from trex.foldseek_clusterer import ClusteringResult
from trex.schemas import ResultRecord, TargetConstraint
from trex.tick.config import FoldseekConfig, SequenceDedupConfig
from trex.tick.evidence_clustering import ResultClusteringRequest, cluster_evidence_results

ROOT = Path(__file__).resolve().parents[2]
STRICT = {"pLDDT": 95.0, "iPAE": 0.1, "binder_scRMSD": 1.0}
NEAR = {"pLDDT": 88.0, "iPAE": 0.1, "binder_scRMSD": 1.0}


def _profile(monkeypatch, goal, diversity):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", goal)
    if diversity is None:
        monkeypatch.delenv("TREX_STRUCTURAL_DIVERSITY_PROFILE", raising=False)
    else:
        monkeypatch.setenv("TREX_STRUCTURAL_DIVERSITY_PROFILE", diversity)


def _row(rid, path, metrics, profile="canonical_af2_binder_aligned", canonical_evaluation_class=None):
    from trex.success_criteria import is_strict_success
    bins = {"observation_profile": profile, "evaluation_status": "complete", "canonical_primary": "true",
            "canonical_evaluation_class": canonical_evaluation_class or ("strict" if is_strict_success(metrics) else "valid_nonstrict"),
            "refilter_role": "canonical_score_conversion"}
    return ResultRecord(rid, [], "t1", "structure_refilter",  dict(metrics),   .1, "ok",
                        bins=bins, artifacts={"pdb_path": str(path)})


def _pdb(path):
    path.write_text("ATOM      1  CA  GLY B   1       0.000   0.000   0.000  1.00 90.00           C\nEND\n")
    return path


def _cluster_calls(monkeypatch):
    seen = []

    def cluster(rows, **kw):
        seen.append(kw)
        ids = sorted(kw.get("only_result_ids") or [r.result_id for r in rows])
        return ClusteringResult({rid: rid for rid in ids}, len(ids), len(ids), "ok", structure_scope="binder_chain")
    monkeypatch.setattr(cache, "cluster_archive_pdbs_cached", cluster)
    return seen


def _request(records, foldseek):
    return ResultClusteringRequest(results=records, target=TargetConstraint('t1', 'test'), spawning_actions={}, window_size=60, foldseek_config=foldseek, sequence_config=SequenceDedupConfig())


# --------------------------------------------------------------------------- SU TM 0.6 (tm_score_0_6)

def test_structural_profile_clusters_su_recent_collapse_and_near_miss_at_tm06(tmp_path, monkeypatch):
    _profile(monkeypatch, "structural_campaign", "tm_score_0_6")
    records = [_row("s0", _pdb(tmp_path / "s0.pdb"), STRICT), _row("s1", _pdb(tmp_path / "s1.pdb"), STRICT),
               _row("n0", _pdb(tmp_path / "n0.pdb"), NEAR)]
    seen = _cluster_calls(monkeypatch)
    result = cluster_evidence_results(_request(records, FoldseekConfig(
        min_tm_score=.6, collapse_tm_score=.6)))
    by_pool = {kw["pool_scope"]: kw["min_tm_score"] for kw in seen}
    assert by_pool == {"tm_score_0_6:all_scored": .6, "tm_score_0_6:canonical_strict": .6,
                       "tm_score_0_6:near_miss": .6}
    assert not hasattr(result, "strict_su_tm08_status")
    assert result.foldseek_su_status == "ok" and result.foldseek_su_coverage == 1
    from dataclasses import replace
    from trex.decision_context import evidence_view
    from trex.tests.fixtures.selector import _evidence
    view = evidence_view(replace(_evidence("productive"), structural_diversity_profile="tm_score_0_6",
                                 task_context={"summary_ref": None}))
    assert view["structural_tm_score"] == .6
    # Exact-route returns remain part of current allocation evidence.
    assert "route_values" in view and "route_values" not in view["presentation"].get("report_only_collections", [])
    import json
    assert "TM0.8" not in json.dumps(view["presentation"])


def test_structural_profile_refuses_tm08_thresholds(tmp_path, monkeypatch):
    _profile(monkeypatch, "structural_campaign", "tm_score_0_6")
    _cluster_calls(monkeypatch)
    records = [_row("s0", _pdb(tmp_path / "s0.pdb"), STRICT)]
    with pytest.raises(ValueError, match="tm_score_0_6 requires"):
        cluster_evidence_results(_request(records, FoldseekConfig(min_tm_score=.8, collapse_tm_score=.8)))


def test_a_configured_su_tm_is_the_single_threshold_everywhere(tmp_path, monkeypatch):
    """A non-0.6 SU TM loads, and SU, near-miss, structural roots and the LLM labels all use it."""
    from trex import diversity_profile
    from trex.campaign.config import parse_campaign
    from trex.decision_context import evidence_view
    from trex.structural_roots import configured_profile, tm_threshold
    from trex.tests.fixtures.cd45_example import copy_example
    from trex.tests.fixtures.selector import _evidence
    from trex.tick.summary import build_evidence_only_summary
    path = copy_example(tmp_path / "cd45")
    payload = yaml.safe_load(path.read_text())
    payload["policy"].pop("foldseek_collapse_tm_score", None)
    payload["policy"]["foldseek_su_tm_score"] = .75
    path.write_text(yaml.safe_dump(payload))
    policy = parse_campaign(path).policy
    assert (policy.foldseek_su_tm_score, policy.foldseek_collapse_tm_score) == (.75, .75)
    _profile(monkeypatch, "structural_campaign", "tm_score_0_6")
    monkeypatch.setattr(diversity_profile, "configured_su_tm", .75)  # set by the controller from the policy
    records = [_row("s0", _pdb(tmp_path / "s0.pdb"), STRICT), _row("n0", _pdb(tmp_path / "n0.pdb"), NEAR)]
    seen = _cluster_calls(monkeypatch)
    cluster_evidence_results(_request(records, FoldseekConfig(min_tm_score=.75, collapse_tm_score=.75)))
    assert {kw["pool_scope"]: kw["min_tm_score"] for kw in seen} == {
        "tm_score_0_6:all_scored": .75, "tm_score_0_6:canonical_strict": .75, "tm_score_0_6:near_miss": .75}
    assert tm_threshold(configured_profile()) == .75
    evidence = replace(_evidence("productive"), structural_diversity_profile="tm_score_0_6",
                       task_context={"summary_ref": None})
    assert evidence_view(evidence)["structural_tm_score"] == .75
    assert build_evidence_only_summary(evidence=evidence, tick_id="t", target_id="x", all_result_count=1,
                                       window_result_count=1, strict_total=0, strict_window=0
                                       )["evidence"]["structural_tm_score"] == .75


def test_su_tm08_profile_itself_clusters_every_pool_at_tm08(tmp_path, monkeypatch):
    """The su_tm08_v1 profile is kept as a profile (env-level unit test); no campaign selects it."""
    _profile(monkeypatch, "structural_campaign", "su_tm08_v1")
    records = [_row("s0", _pdb(tmp_path / "s0.pdb"), STRICT), _row("n0", _pdb(tmp_path / "n0.pdb"), NEAR)]
    seen = _cluster_calls(monkeypatch)
    cluster_evidence_results(_request(records, FoldseekConfig(min_tm_score=.8, collapse_tm_score=.8)))
    assert {kw["pool_scope"]: kw["min_tm_score"] for kw in seen} == {
        "su_tm08_v1:all_scored": .8, "su_tm08_v1:canonical_strict": .8, "su_tm08_v1:near_miss": .8}
    with pytest.raises(ValueError, match="su_tm08_v1 requires"):
        cluster_evidence_results(_request(records, FoldseekConfig(min_tm_score=.6, collapse_tm_score=.6)))


def test_target_frame_profile_is_unchanged_at_tm06(tmp_path, monkeypatch):
    _profile(monkeypatch, "target_frame_campaign", "tm_score_0_6")
    records = [_row("s0", _pdb(tmp_path / "s0.pdb"), STRICT, profile="canonical_af2_target_aligned"),
               _row("n0", _pdb(tmp_path / "n0.pdb"), NEAR, profile="canonical_af2_target_aligned")]
    seen = _cluster_calls(monkeypatch)
    cluster_evidence_results(_request(records, FoldseekConfig()))
    assert {kw["pool_scope"]: kw["min_tm_score"] for kw in seen} == {
        "tm_score_0_6:all_scored": .6, "tm_score_0_6:canonical_strict": .6, "tm_score_0_6:near_miss": .6}
    from trex.diversity_profile import active_profile, su_tm_threshold
    assert active_profile() == "tm_score_0_6" and su_tm_threshold() == .6
    # A campaign run without an explicit profile uses tm_score_0_6.
    monkeypatch.delenv("TREX_STRUCTURAL_DIVERSITY_PROFILE")
    assert active_profile() == "tm_score_0_6"


def test_structural_roots_follow_the_profile_tm06(monkeypatch, tmp_path):
    from trex.structural_roots import POOL_SCOPE, TM_THRESHOLD, configured_profile, root_clusters
    from trex.tests.fixtures.structural_roots_supply_and_pools import GENERATORS, _stub_clusters, rec
    from trex.tests.fixtures.tranche_controller import write_pdb
    pdb = tmp_path / "design.pdb"
    write_pdb(pdb)
    rows = [rec("rootA", ["genA"], pdb=pdb), rec("rootB", ["genB"], "fake_generator", pdb=pdb)]
    calls = _stub_clusters(monkeypatch, {"rootA": "a", "rootB": "b"})
    # The su_tm08_v1 profile (kept, unused by any campaign) clusters roots at 0.8.
    tm08 = root_clusters(rows, target_id="t", generator_families=GENERATORS, profile="su_tm08_v1")
    assert calls[-1]["min_tm_score"] == .8 and tm08.receipt["pool_scope"] == "su_tm08_v1:structural_root"
    assert tm08.receipt["tm_threshold"] == .8 and tm08.receipt["foldseek"]["options"][:2] == ["--tmscore-threshold", "0.8"]
    # Every campaign profile: tm_score_0_6 roots at 0.6.
    tm06 = root_clusters(rows, target_id="t", generator_families=GENERATORS, profile="tm_score_0_6")
    assert calls[-1]["min_tm_score"] == TM_THRESHOLD == .6 and tm06.receipt["pool_scope"] == POOL_SCOPE
    assert tm06.receipt["tm_threshold"] == .6 and tm06.receipt["foldseek"]["options"][:2] == ["--tmscore-threshold", "0.6"]
    assert tm06.cluster_of("rootA") == "tm_score_0_6:structural_root/a"
    _profile(monkeypatch, "structural_campaign", "tm_score_0_6")
    assert configured_profile() == "tm_score_0_6"
    _profile(monkeypatch, "target_frame_campaign", "tm_score_0_6")
    assert configured_profile() == "tm_score_0_6"


def test_profiles_are_gated_per_goal(monkeypatch):
    from trex.campaign.execution_policy import ExecutionConfig
    from trex.diversity_profile import FINE_SPLIT, PROFILE_THRESHOLDS
    base = {"campaign_goal_profile": "structural_campaign", "information_profile": "structural_task_aware",
            "planner_card_profile": "hypothesis_cards", "controller_policy": "llm_adaptive",
            "evaluation_policy": "sequence_evaluation_batches", "canonical_observation_profile": "canonical_af2_binder_aligned",
            "af2_protocol": "af2_refold", "tranche_config_path": "x.json"}
    ExecutionConfig.parse({**base, "structural_diversity_profile": "tm_score_0_6"})
    with pytest.raises(ValueError, match="tm_score_0_6"):
        ExecutionConfig.parse({**base, "structural_diversity_profile": "su_tm08_v1"})
    target_frame = {**base, "campaign_goal_profile": "target_frame_campaign", "information_profile": "target_frame_task_context",
            "canonical_observation_profile": "canonical_af2_target_aligned"}
    ExecutionConfig.parse({**target_frame, "structural_diversity_profile": "tm_score_0_6"})
    with pytest.raises(ValueError, match="tm_score_0_6"):
        ExecutionConfig.parse({**target_frame, "structural_diversity_profile": "su_tm08_v1"})
    assert PROFILE_THRESHOLDS["tm_score_0_6"] == {"su": .6, "collapse": .6, "near_miss_pool": .6, "structural_root": .6}
    assert FINE_SPLIT["tm_score_0_6"] is False
    # The su_tm08_v1 profile is kept (unused): TM 0.8 for every pool.
    assert set(PROFILE_THRESHOLDS["su_tm08_v1"].values()) == {.8} and FINE_SPLIT["su_tm08_v1"] is False


def test_campaign_file_selecting_su_tm08_is_refused(tmp_path):
    from trex.campaign.config import ConfigError, load_campaign
    from trex.tests.fixtures.cd45_example import copy_example
    path = copy_example(tmp_path / "cd45")
    payload = yaml.safe_load(path.read_text())
    payload["execution"]["structural_diversity_profile"] = "su_tm08_v1"
    payload["policy"]["foldseek_su_tm_score"] = payload["policy"]["foldseek_collapse_tm_score"] = .8
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ConfigError, match="tm_score_0_6"):
        load_campaign(path)


# --------------------------------------------------------------------------- label conflicts

@pytest.mark.usefixtures('structural_campaign_profile')
def test_a_conflicting_row_gets_no_su_or_near_miss_credit(tmp_path, monkeypatch):
    _profile(monkeypatch, "structural_campaign", "tm_score_0_6")
    from trex.evidence.attribution import (is_canonical_su_record, is_near_miss_credit,
                                           structural_label_conflict, structural_label_conflicts)
    pdb = _pdb(tmp_path / "x.pdb")
    labelled_strict_but_near = _row("c1", pdb, NEAR, canonical_evaluation_class="strict")
    labelled_nonstrict_but_strict = _row("c2", pdb, STRICT, canonical_evaluation_class="valid_nonstrict")
    invalid = _row("c3", pdb, {"pLDDT": 95.0, "iPAE": float("nan"), "binder_scRMSD": 1.0}, canonical_evaluation_class="strict")
    clean_strict, clean_near = _row("ok1", pdb, STRICT), _row("ok2", pdb, NEAR)
    assert structural_label_conflict(labelled_strict_but_near) == "label_value_conflict"
    assert structural_label_conflict(labelled_nonstrict_but_strict) == "label_value_conflict"
    assert structural_label_conflict(invalid) == "invalid_complete_metrics"
    for row in (labelled_strict_but_near, labelled_nonstrict_but_strict, invalid):
        assert not is_canonical_su_record(row) and not is_near_miss_credit(row)
    assert is_canonical_su_record(clean_strict) and is_near_miss_credit(clean_near)
    rows = [labelled_strict_but_near, labelled_nonstrict_but_strict, invalid, clean_strict, clean_near]
    report = structural_label_conflicts(rows)
    assert report["count"] == 3 and report["by_status"] == {"label_value_conflict": 2, "invalid_complete_metrics": 1}
    assert [i["result_id"] for i in report["items"]] == ["c1", "c2", "c3"]
    assert structural_label_conflicts([clean_strict, clean_near]) == {}
    # The near-miss pool never receives the conflicting row; SU only the clean strict row.
    seen = _cluster_calls(monkeypatch)
    cluster_evidence_results(_request(rows, FoldseekConfig(min_tm_score=.6, collapse_tm_score=.6)))
    pools = {kw["pool_scope"]: sorted(kw["only_result_ids"]) for kw in seen if kw.get("only_result_ids")}
    assert pools["tm_score_0_6:canonical_strict"] == ["ok1"]
    assert pools["tm_score_0_6:near_miss"] == ["ok2"]
    # SU / near-miss credit through the reducer: the conflicting rows earn nothing.
    from trex.evidence_reducer import _family_signals, strict_su_clusters
    from dataclasses import replace
    stamped = [replace(r, bins={**r.bins, "foldseek_su": f"k_{r.result_id}", "foldseek_near_miss": f"n_{r.result_id}"})
               for r in rows]
    assert list(strict_su_clusters(stamped)) == ["k_ok1"]
    health = _family_signals(stamped, near_miss_cluster_by_result_id={r.result_id: f"n_{r.result_id}" for r in rows})
    assert sum(h.strict_yield for h in health.values()) == 1
    assert sum(h.near_miss_yield for h in health.values()) == 1


def test_the_conflict_report_reaches_the_evidence_view(monkeypatch):
    _profile(monkeypatch, "structural_campaign", "tm_score_0_6")
    from dataclasses import replace
    from trex.decision_context import evidence_view
    from trex.llm import retention_policy as rp
    from trex.tests.fixtures.selector import _evidence
    report = {"count": 1, "by_status": {"label_value_conflict": 1}, "items": [], "shown": 0, "omitted": 1}
    view = evidence_view(replace(_evidence("productive"), structural_label_conflicts=report,
                                 task_context={"summary_ref": None}))
    assert view["structural_label_conflicts"] == report
    assert rp.classify("evidence.structural_label_conflicts").disposition == rp.KEEP


# --------------------------------------------------------------------------- all-claimed launch

def test_a_launch_whose_finals_were_all_claimed_elsewhere_has_no_own_evidence(tmp_path):
    from trex.tests.fixtures.tranches_launch_evaluation_obligation import _finish_launch, _wave
    from trex.tests.fixtures.sequence_tranches import make_ledger, row
    ledger = make_ledger(tmp_path, total=400.)
    _wave(ledger, ["a", "b"], request_id="pair")
    _finish_launch(ledger, "a", finals=range(3))              # a claims and completes molecules 0..2
    assert ledger._launch_evidence(ledger.read(), "a")["evidence_ready"]
    ledger.offer("b", rows=[row(ledger, n, local_id=f"B{n}") for n in range(3)])   # the same three sequences
    ledger.charge_generation("b", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    evidence = ledger._launch_evidence(ledger.read(), "b")
    assert evidence["rounds_sealed"] and evidence["shared_canonical_L"] == 3
    assert (evidence["required_canonical_evaluations"], evidence["admitted_canonical_evaluations"],
            evidence["complete_canonical_L"], evidence["outstanding_canonical_L"]) == (0, 0, 0, 0)
    assert evidence["evidence_ready"] is False
    assert evidence["evidence_status"] == "all_claimed_by_other_launches"
    barrier = ledger.barrier()
    assert "b" not in barrier["launches_awaiting_evidence"], "b owes nothing, so it awaits nothing"
    assert not barrier["blocks_planning"]
    summary = ledger.summary()["batches"]["b"]
    assert summary["evidence_ready"] is False and summary["evidence_status"] == "all_claimed_by_other_launches"
    assert ledger._launch_evidence(ledger.read(), "a")["evidence_status"] == "ready"


# --------------------------------------------------------------------------- sequence-only anchor

def test_unknown_anchor_is_refused(monkeypatch):
    from trex.controller import sequence_only_launch_target
    monkeypatch.setenv("TREX_SEQUENCE_ONLY_HOTSPOTS", "B12")
    with pytest.raises(ValueError, match="not hotspots"):
        sequence_only_launch_target(TargetConstraint("t", "x", hotspots=["A27", "A28", "C82", "C85", "C86"]),
                                    "esmfold2_design")

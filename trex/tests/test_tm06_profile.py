from unittest.mock import patch
from dataclasses import replace
from types import SimpleNamespace
import os

from trex import clustering_cache as cache
from trex.foldseek_clusterer import ClusteringResult
from trex.schemas import TargetConstraint
from trex.tick.config import FoldseekConfig, SequenceDedupConfig
from trex.tick.evidence_clustering import ResultClusteringRequest, cluster_evidence_results
from trex.tests.fixtures.clustering_cache import _pdb, _result


@patch.dict("os.environ", {"TREX_CAMPAIGN_GOAL_PROFILE": "structural_campaign",
                            "TREX_CANONICAL_OBSERVATION_PROFILE": "canonical_af2_binder_aligned"})
def test_global_strict_coverage_survives_recent_occupancy_removal(tmp_path, monkeypatch):
    monkeypatch.setenv("TREX_STRUCTURAL_DIVERSITY_PROFILE", "tm_score_0_6")
    records = []
    for n in range(4):
        path = tmp_path / f"{n}.pdb"
        _pdb(path)
        # A complete, primary canonical L row: the strict SU pool of the structural campaign pair.
        row = _result(str(n), path)
        records.append(replace(row, method_family="structure_refilter", bins={
            **row.bins, "observation_profile": "canonical_af2_binder_aligned", "evaluation_status": "complete",
            "canonical_primary": "true", "canonical_evaluation_class": "strict",
            "refilter_role": "canonical_score_conversion"}))
    seen = []
    def cluster(rows, **kw):
        seen.append(kw)
        return ClusteringResult({str(n): str(n // 2) for n in range(4)}, 4, 2, "ok", structure_scope="binder_chain")
    monkeypatch.setattr(cache, "cluster_archive_pdbs_cached", cluster)
    request = ResultClusteringRequest(results=records, target=TargetConstraint('t1', 'test'), spawning_actions={}, window_size=60, foldseek_config=FoldseekConfig(), sequence_config=SequenceDedupConfig())
    result = cluster_evidence_results(request)
    assert result.foldseek_su_status == "ok" and result.foldseek_su_coverage == 1
    assert not hasattr(result, "strict_su_live_recent_count")
    assert not hasattr(result, "strict_su_tm08_status")
    assert not hasattr(result, "strict_su_tm05_recent_count")
    assert {q["min_tm_score"] for q in seen} == {.6}
    assert {q["pool_scope"] for q in seen} == {"tm_score_0_6:canonical_strict", "tm_score_0_6:all_scored"}
    monkeypatch.setattr(cache, "cluster_archive_pdbs_cached", lambda *a, **kw: ClusteringResult({}, 4, 0, "failed"))
    failed = cluster_evidence_results(request)
    assert failed.foldseek_su_status == "failed" and failed.foldseek_su_coverage == 0
    assert all("foldseek_su" not in r.bins for r in records)
    # Partial whole-strict coverage must remain visible without an occupancy packet.
    monkeypatch.setattr(cache, "cluster_archive_pdbs_cached", lambda rows, **kw: ClusteringResult(
        {"0": "0", "2": "1"}, 4, 2, "ok", structure_scope="binder_chain"))
    partial = cluster_evidence_results(request)
    assert partial.foldseek_su_status == "ok" and partial.foldseek_su_coverage == .5
    monkeypatch.setattr(cache, "cluster_archive_pdbs_cached", lambda rows, **kw: ClusteringResult(
        {"0": "0", "1": "0", "2": "1", "3": "1"}, 4, 2, "ok", structure_scope="binder_chain")
        if kw["pool_scope"].endswith("all_scored") else ClusteringResult(
        {"1": "0", "2": "1", "3": "1"}, 4, 2, "ok", structure_scope="binder_chain"))
    old_gap = cluster_evidence_results(request)
    assert old_gap.foldseek_su_coverage == .75
    empty = cluster_evidence_results(replace(request, results=[]))
    assert empty.foldseek_su_status == "disabled"


def test_new_prompt_does_not_restore_historical_auxiliary_values(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    from trex.planner import planner_system_prompt
    monkeypatch.setenv("TREX_STRUCTURAL_DIVERSITY_PROFILE", "tm_score_0_6")
    assert "TM0.8" not in planner_system_prompt() and "TM0.5" not in planner_system_prompt()


def test_cache_separates_pools_and_detects_same_size_mtime_rewrite(tmp_path, monkeypatch):
    cache.clear_clustering_caches()
    path = tmp_path / "binder.pdb"
    _pdb(path, 0)
    records = [_result("same-local-id", path)]
    calls = []
    def cluster(*args, **kwargs):
        calls.append(kwargs)
        return ClusteringResult({"same-local-id": "root"}, 1, 1, "ok")
    monkeypatch.setattr(cache, "cluster_archive_pdbs", cluster)
    for pool in ("strict", "strict", "near_miss"):
        cache.cluster_archive_pdbs_cached(records, target_id="t1", pool_scope=pool)
    assert len(calls) == 2
    stat = path.stat()
    _pdb(path, 2)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    cache.cluster_archive_pdbs_cached(records, target_id="t1", pool_scope="strict")
    assert len(calls) == 3

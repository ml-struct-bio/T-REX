"""Chain-only structure store, live re-clustering cadence, root-map prefetch and Planner payload hand-off."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex import clustering_cache as cc
from trex import foldseek_clusterer as fc
from trex.foldseek_clusterer import ClusteringResult


def _complex_pdb(path: Path, x: float = 0.0) -> Path:
    path.write_text(
        f"ATOM      1  CA  GLY A   1       {x:6.3f}   0.000   0.000  1.00  0.00           C\nTER\n"
        f"ATOM      2  CA  GLY B   1       {x + 1:6.3f}   0.000   0.000  1.00  0.00           C\nTER\nEND\n")
    return path


# ---- B1. Chain-only store ----------------------------------------------------------------

def test_store_writes_the_same_chain_only_structure_once_per_content(tmp_path, monkeypatch):
    import hashlib
    design = _complex_pdb(tmp_path / "d.pdb")
    direct = tmp_path / "direct.pdb"
    assert fc._write_chain_only_pdb(design, direct, preferred_chain="B")[0]
    sha, stored = fc._stored_binder_structure(design, "B")
    assert sha == hashlib.sha256(design.read_bytes()).hexdigest()
    assert stored.read_text() == direct.read_text(), "same bytes as the per-call extraction"
    writes = []
    monkeypatch.setattr(fc, "_write_chain_only_pdb", lambda *a, **k: writes.append(a) or (False, None))
    assert fc._stored_binder_structure(design, "B") == (sha, stored), "an unchanged design is not re-extracted"
    assert writes == []


def test_store_records_unextractable_chains_and_follows_content_changes(tmp_path):
    design = _complex_pdb(tmp_path / "d.pdb")
    sha, missing = fc._stored_binder_structure(design, "C")
    assert missing is None and sha
    cif = tmp_path / "d.cif"
    cif.write_text("data_x\n")
    assert fc._stored_binder_structure(cif, "B")[1] is None
    first = fc._stored_binder_structure(design, "B")
    import os, time
    _complex_pdb(design, x=5.0)
    os.utime(design, ns=(time.time_ns() + 10**9, time.time_ns() + 10**9))
    second = fc._stored_binder_structure(design, "B")
    assert second[0] != first[0] and second[1].read_text() != first[1].read_text()


def test_binder_scope_clustering_uses_the_store_with_the_same_receipt(tmp_path, monkeypatch):
    import hashlib
    designs = {f"r{i}": (_complex_pdb(tmp_path / f"{i}.pdb", x=float(i)), "B") for i in range(3)}
    seen = {}

    def pinned(structures, *, prepared=None, **options):
        seen["prepared"] = prepared
        return ClusteringResult({}, len(structures), 0, "ok")
    monkeypatch.setattr(fc, "_cluster_pinned_structure_files", pinned)
    fc.cluster_structure_files(designs, target_id="t")
    assert set(seen["prepared"]) == set(designs)
    for rid, (path, _) in designs.items():
        assert seen["prepared"][rid][0] == hashlib.sha256(path.read_bytes()).hexdigest()


# ---- Live re-clustering cadence -----------------------------------------------------------

def test_cadence_refreshes_after_enough_new_strict_successes_or_time():
    cc.clear_clustering_caches()
    key = "archive::t"
    assert cc.begin_live_clustering(key, "tick001", 0, now=0.0)
    assert cc.begin_live_clustering(key, "tick001", 50, now=0.0), "one decision per tick"
    assert not cc.begin_live_clustering(key, "tick002", 9, now=60.0)
    assert cc.begin_live_clustering(key, "tick003", 10, now=120.0)
    assert not cc.begin_live_clustering(key, "tick004", 12, now=180.0)
    assert cc.begin_live_clustering(key, "tick005", 12, now=180.0 + cc.LIVE_RECLUSTER_MAX_AGE_S)
    assert cc.begin_live_clustering("other::t", "tick002", 0, now=200.0), "each campaign keeps its own cadence"
    cc.end_live_clustering()
    cc.clear_clustering_caches()


def test_between_refreshes_a_pool_reuses_its_last_full_result(tmp_path, monkeypatch):
    from trex.tests.fixtures.clustering_cache import _pdb, _result
    cc.clear_clustering_caches()
    p1, p2 = tmp_path / "1.pdb", tmp_path / "2.pdb"
    _pdb(p1, x=0.0)
    _pdb(p2, x=3.0)
    calls = []

    def fake(results, **kwargs):
        calls.append(sorted(kwargs.get("only_result_ids") or []))
        ids = sorted(kwargs.get("only_result_ids") or [r.result_id for r in results])
        return ClusteringResult({rid: "c" for rid in ids}, len(ids), 1, "ok")
    monkeypatch.setattr(cc, "cluster_archive_pdbs", fake)
    rows = [_result("r1", p1), _result("r2", p2)]
    key = "archive::t1"
    cc.begin_live_clustering(key, "tick001", 0)
    first = cc.cluster_archive_pdbs_cached(rows, target_id="t1", only_result_ids={"r1"}, pool_scope="p:strict")
    cc.end_live_clustering()
    cc.begin_live_clustering(key, "tick002", 3)  # fewer than the interval: reuse
    second = cc.cluster_archive_pdbs_cached(rows, target_id="t1", only_result_ids={"r1", "r2"},
                                            pool_scope="p:strict")
    cc.end_live_clustering()
    assert calls == [["r1"]], "no Foldseek pass between refreshes"
    assert second.cluster_by_result_id == first.cluster_by_result_id == {"r1": "c"}
    assert second.provenance["live_reuse"]["tick_id"] == "tick002"
    # Outside a decision every call is a full pass.
    cc.cluster_archive_pdbs_cached(rows, target_id="t1", only_result_ids={"r1", "r2"}, pool_scope="p:strict")
    assert calls[-1] == ["r1", "r2"]
    cc.clear_clustering_caches()


# ---- B2. Root map prefetch ---------------------------------------------------------------

def test_root_map_prefetch_is_taken_by_its_own_tick_only(tmp_path, monkeypatch):
    from trex.execution import campaign_runtime as runtime
    calls = []
    monkeypatch.setattr(runtime, "_root_map", lambda adapter: calls.append(1) or ("map", None))
    adapter = SimpleNamespace(archive=SimpleNamespace(root=tmp_path))
    runtime.prefetch_root_map(adapter, "tick001")
    assert runtime._take_root_map(adapter, "tick001") == ("map", None) and len(calls) == 1
    runtime.prefetch_root_map(adapter, "tick002")
    runtime.prefetch_root_map(adapter, "tick003")  # replaces the unused tick002 prefetch
    assert runtime._take_root_map(adapter, "tick002") == ("map", None), "computed afresh"
    assert runtime._take_root_map(adapter, "tick003") == ("map", None)
    # tick001, the two prefetch threads, and tick002's own computation.
    assert len(calls) == 4
    assert runtime._take_root_map(adapter, None) == ("map", None) and len(calls) == 5


def test_a_failed_prefetch_is_recomputed_by_the_tick(tmp_path, monkeypatch):
    from trex.execution import campaign_runtime as runtime
    outcomes = [RuntimeError("prefetch"), ("map", None)]

    def root_map(adapter):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    monkeypatch.setattr(runtime, "_root_map", root_map)
    adapter = SimpleNamespace(archive=SimpleNamespace(root=tmp_path))
    runtime.prefetch_root_map(adapter, "tick001")
    assert runtime._take_root_map(adapter, "tick001") == ("map", None) and outcomes == []


# ---- B4. Planner payload hand-off --------------------------------------------------------

def test_the_handed_off_payload_serves_only_the_identical_next_request():
    from trex import planner
    evidence, other = object(), object()
    planner.hand_off_user_prompt("payload", evidence, [{"h": 1}], ["a"], ["f"])
    assert planner._take_user_prompt(evidence, [{"h": 1}], ["a"], ["f"]) == "payload"
    assert planner._take_user_prompt(evidence, [{"h": 1}], ["a"], ["f"]) is None, "used once"
    planner.hand_off_user_prompt("payload", evidence, [{"h": 1}], ["a"], ["f"])
    assert planner._take_user_prompt(other, [{"h": 1}], ["a"], ["f"]) is None
    planner.hand_off_user_prompt("payload", evidence, [{"h": 1}], ["a"], ["f"])
    assert planner._take_user_prompt(evidence, [{"h": 2}], ["a"], ["f"]) is None

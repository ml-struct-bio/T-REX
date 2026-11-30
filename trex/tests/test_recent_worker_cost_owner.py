"""Single recent allocated-worker owner, without relabelling result busy cost."""
from dataclasses import fields
import pytest
from trex.archive import Archive
from trex.evidence_reducer import reduce_evidence
from trex.record_reconstruction import _reconstruct
from trex.schemas import EvidenceSummary, to_jsonable
from trex.tests.fixtures.exact_recent_routes import pair, NOW


@pytest.mark.parametrize("allocation", [None, 0., 2.])
def test_reducer_preserves_compute_rate_without_inventing_allocation(allocation, monkeypatch):
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "canonical_af2_binder_aligned")
    action, root, result = pair("cost-owner", NOW-10, cluster="one")
    evidence = reduce_evidence(tick_id="tick_1", target_id="t", target_class="protein",
        elapsed_wall_h=.5, remaining_wall_h=11.5, pending_children=0,
        recorded_gpu_h_total=root.gpu_h+result.gpu_h, all_results=[root,result],
        window_results=[result], run_su_count=1, run_su_count_delta=1,
        duplicate_fraction=0., near_miss_count=0, top_bin_share=1.,
        spawning_actions={root.result_id:action}, recent_allocated_worker_gpu_h=allocation)
    assert evidence.recent_allocated_worker_gpu_h == allocation
    expected = 1/result.gpu_h if allocation is None else 1/allocation if allocation>0 else None
    assert evidence.su_per_gpu_h_recent == (pytest.approx(expected) if expected is not None else None)
    assert evidence.recorded_gpu_h_total == root.gpu_h+result.gpu_h
    assert root.gpu_h == .1 and result.gpu_h == .02
    assert "worker_gpu_h_last_3_ticks" not in to_jsonable(evidence)


def test_single_owner_reopens_and_removed_copy_is_rejected(tmp_path):
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    evidence = _empty_evidence()
    raw = to_jsonable(evidence)
    names = {f.name for f in fields(EvidenceSummary)}
    assert "recent_allocated_worker_gpu_h" in names and "worker_gpu_h_last_3_ticks" not in names
    archive = Archive(tmp_path/"archive")
    archive.append(evidence)
    assert to_jsonable(next(Archive(archive.root).iter_records(EvidenceSummary))) == raw
    with pytest.raises(ValueError, match="Unexpected EvidenceSummary fields"):
        _reconstruct(EvidenceSummary, {**raw, "worker_gpu_h_last_3_ticks": .5})

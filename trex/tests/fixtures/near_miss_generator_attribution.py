"""Fixtures and helpers that ``test_near_miss_generator_attribution.py`` shares with other test modules."""
from __future__ import annotations

from trex.evidence_reducer import reduce_evidence
from trex.refilter_roles import CANONICAL_SCORE_CONVERSION
from trex.schemas import ResultRecord


NEAR = {"pLDDT": 86.0, "iPAE": 0.40, "binder_scRMSD": 1.2}      # original synthetic measured input; interpretation follows its existing policy


STRICT = {"pLDDT": 92.0, "iPAE": 0.20, "binder_scRMSD": 1.0}


def _rec(rid, fam, metrics=None, *, bins=None, parent_ids=None, gpu_h=0.1, tick="tick010"):
    return ResultRecord(
        result_id=rid, parent_ids=list(parent_ids or []), target_id="target", method_family=fam,
         metrics=dict(metrics or {}),
        gpu_h=gpu_h, exit_status="ok", bins=dict(bins or {}), tick_id=tick)


def _L(rid, source, metrics, *, cluster, l_class="valid_nonstrict"):
    """A complete canonical canonical_af2_binder_aligned evaluator row scoring native final ``source``."""
    return _rec(rid, "structure_refilter", metrics, parent_ids=[f"chain_{rid}", source], gpu_h=0.01, bins={
        "refilter_role": CANONICAL_SCORE_CONVERSION, "refilter_source": source,
        "observation_profile": "canonical_af2_binder_aligned", "evaluation_status": "complete", "canonical_evaluation_class": l_class,
        "canonical_primary": "true", "foldseek_near_miss": cluster,
        **({"foldseek_su": cluster} if l_class == "strict" else {})})


def _live_like():
    # pxdesign: 4 GPU-h of native generation, no canonical metrics
    # on its own rows; two of its designs are L near misses in distinct clusters.
    px = [_rec(f"px{i}", "pxdesign", {"pxdesign_native_iptm": 0.7}, gpu_h=1.0) for i in range(4)]
    cx = [_rec("cx0", "complexa_beam", {"complexa_native_reward": 0.1}, gpu_h=0.2)]
    mpnn = [_rec("mp0", "proteinmpnn_redesign", {}, parent_ids=["cand_mp", "px0"], gpu_h=0.01)]
    rows = [*px, *cx, *mpnn,
            _L("L_px0", "px0", NEAR, cluster="nm_a"),
            _L("L_px1", "px1", NEAR, cluster="nm_b"),
            _L("L_px2", "px2", {"pLDDT": 60.0, "iPAE": 0.8, "binder_scRMSD": 9.0}, cluster="far"),
            _L("L_cx0", "cx0", NEAR, cluster="nm_c"),
            _L("L_mp0", "mp0", STRICT, cluster="su_1", l_class="strict")]
    return rows


def _evidence(rows):
    signals = {}
    evidence = reduce_evidence(_family_signals_out=signals,
        tick_id="tick010", target_id="target", target_class="test", elapsed_wall_h=2.0, remaining_wall_h=20.0,
        pending_children=0, recorded_gpu_h_total=sum(r.gpu_h for r in rows), all_results=rows,
        window_results=rows, run_su_count=1, run_su_count_delta=1, duplicate_fraction=0.0,
        near_miss_count=3, top_bin_share=None,
         foldseek_su_status="ok", foldseek_su_coverage=1.0,
        near_miss_dedup_status="ok", near_miss_dedup_coverage=1.0,
        near_miss_cluster_by_result_id={r.result_id: r.bins["foldseek_near_miss"] for r in rows
                                        if r.method_family == "structure_refilter"})
    from trex.evidence.family_signals import SignalContext
    return SignalContext(evidence, signals)

"""Invocation-local source sharing; existing summary/identity semantics stay intact."""
from copy import deepcopy
from dataclasses import replace

from trex import evidence_reducer as reducer
from trex.evidence.sources import RouteSources
from trex.evidence.route_ledger import candidate_route_id
from trex.schemas import ActionCandidate, EvidenceSummary, ResultRecord, to_jsonable


def case():
    root = ResultRecord("R-root", ["C-root"], "t", "complexa_beam",
        {"pLDDT": 95., "iPAE": .1, "binder_scRMSD": 1.}, .5, "ok", bins={"foldseek_su": "b"})
    child = ResultRecord("R-child", ["C-child", root.result_id], "t", "proteinmpnn_redesign", {}, .1, "ok")
    scored = ResultRecord("R-eval", ["C-eval", child.result_id], "t", "structure_refilter",
        dict(root.metrics), .2, "ok", bins={"foldseek_su": "c", "refilter_role": "canonical_score_conversion", "refilter_source": child.result_id})
    spawning = {root.result_id: ActionCandidate("C-root", [], None, "complexa_beam", {"beam_width": 4}),
        child.result_id: ActionCandidate("C-child", [], root.result_id, "proteinmpnn_redesign", {"num_sequences": 2})}
    return [root, child, scored], spawning


def test_actual_reducer_passes_one_source_context_without_storing_it(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "canonical_af2_binder_aligned")
    records, spawning = case()
    before = deepcopy(to_jsonable(records))
    captured = []
    for name in ("build_strategy_feedback", "build_route_values"):
        actual = getattr(reducer, name)
        def capture(*args, _actual=actual, **kwargs):
            captured.append(kwargs.get("sources"))
            return _actual(*args, **kwargs)
        monkeypatch.setattr(reducer, name, capture)
    output = reducer.reduce_evidence(tick_id="1", target_id="t", target_class="protein",
        elapsed_wall_h=1., remaining_wall_h=9., pending_children=0, recorded_gpu_h_total=.8,
        all_results=records, window_results=records[1:], run_su_count=2, run_su_count_delta=1,
        duplicate_fraction=0., near_miss_count=0, top_bin_share=.5, spawning_actions=spawning)
    assert len(captured) == 2 and isinstance(captured[0], RouteSources)
    assert all(item is captured[0] for item in captured)

    assert "sources" not in to_jsonable(output) and to_jsonable(records) == before
    assert output.route_values and any(row.feedback for row in output.route_values)


def test_distinct_refold_roles_and_exact_parents_do_not_collapse():
    records, spawning = case()
    sources = RouteSources(records, spawning)
    advisory = replace(records[-1], bins={**records[-1].bins, "refilter_role": "parent_model_refold"})
    # Equal local IDs can be different input revisions; generator/strategy resolution keeps them distinct.
    assert sources.generating(records[-1]) is records[1]
    assert sources.generating(advisory) is advisory
    assert sources.identity(records[-1])["action_family"] == "proteinmpnn_redesign"
    assert sources.identity(advisory)["action_family"] == "structure_refilter"
    first = spawning[records[1].result_id]
    other = replace(first, candidate_id="C-other", parent_result_id="R-other-parent")
    assert candidate_route_id(first) != candidate_route_id(other)
    assert sources.lineage(records[-1])[0] is records[1]
    assert sources.score_lineage(records[-1])[0] is records[1]
    # Full lineage supports a recorded first-parent result; the scoring-specific
    # query deliberately has no such fallback. Sharing must not conflate them.
    first_parent_only = replace(records[1], result_id="first-parent-only", parent_ids=[records[0].result_id])
    assert sources.lineage(first_parent_only) == (records[0],)
    assert sources.score_lineage(first_parent_only) == ()


def test_next_invocation_resolves_new_source_not_previous_context():
    records, spawning = case()
    first = RouteSources(records, spawning)
    assert first.generating(records[-1]) is records[1]
    replacement = replace(records[1], method_family="complexa_fk_steering")
    later_records = [records[0], replacement, records[-1]]
    second = RouteSources(later_records, spawning)
    assert second.generating(records[-1]) is replacement
    assert first.generating(records[-1]) is records[1]

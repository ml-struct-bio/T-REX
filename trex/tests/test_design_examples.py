"""Selected-design ownership, exact raw refs and preserved role scopes; CPU only."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from trex.archive import Archive
from trex.candidate_comparisons import result_ref
from trex.design_examples import (RECENT_PATTERN, LIFETIME_BEST, LIFETIME_NEAR_MISS,
    selected_designs, lifetime_designs)
from trex.evidence_reducer import ReducerConfig, build_design_examples
from trex.evaluation_policy import record_binding
from trex.execution import campaign_runtime as runtime
from trex.execution.tranche_controller import TrancheController
from trex.identity import digest
from trex.llm.context_packing import _evidence_summaries
from trex.schemas import ActionCandidate, ResultRecord, EvidenceSummary, to_jsonable
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign
from trex.tests.fixtures.diagnostic_flow_e2e import _verify_role_diagnostic_lookup


def record(rid, *, metrics=None, parents=(), bins=None, family="complexa_beam"):
    return ResultRecord(rid, list(parents), "target", family,
        metrics if metrics is not None else {"pLDDT": 95., "iPAE": .1, "binder_scRMSD": 1.},
        .5, "ok", bins=bins or {})


def test_union_keeps_recent_failure_old_best_and_ablated_recent():
    old = record("R-old", bins={"foldseek_su": "old"})
    both = record("R-both", bins={"foldseek_su": "new"})
    fail = record("R-fail", metrics={"pLDDT": 50., "iPAE": .7, "binder_scRMSD": 4.})
    unknown = record("R-unknown", metrics={})
    records = [old, both, fail, unknown]
    before = deepcopy(to_jsonable(records))
    rows = build_design_examples(records, records[1:], {}, ReducerConfig())
    assert len({row.result_id for row in rows}) == len(rows)
    by_id = {row.result_id: row for row in rows}
    assert set(by_id["R-both"].selected_as) == {RECENT_PATTERN, LIFETIME_BEST}
    assert by_id["R-old"].selected_as == {LIFETIME_BEST: 1}
    assert by_id["R-fail"].selected_as.keys() == {RECENT_PATTERN}
    assert by_id["R-unknown"].metrics == {} and by_id["R-unknown"].axis_deficits == {}
    off = build_design_examples(records, records[1:], {}, ReducerConfig(), enable_exemplars=False)
    assert lifetime_designs(off) == []
    assert [r.result_id for r in off] == [r.result_id for r in selected_designs(rows, RECENT_PATTERN)]
    assert to_jsonable(records) == before


def test_execution_parent_and_generating_result_are_distinct():
    parent = record("R-parent", metrics={})
    native = record("R-native", parents=["C-redesign", "R-parent"], metrics={})
    evaluated = record("R-eval", parents=["C-eval", "R-native"], family="structure_refilter",
        bins={"refilter_role": "canonical_score_conversion", "refilter_source": "R-native", "foldseek_su": "b"})
    parent_ref = result_ref(parent, archive_id="00000000-0000-4000-8000-000000000001")
    candidate = ActionCandidate("C-redesign", [], "R-parent", "complexa_beam", {"beam_width": 8},
        intent_contract={"execution_parent_ref": parent_ref.to_dict()})
    rows = build_design_examples([parent, native, evaluated], [evaluated], {"R-native": candidate}, ReducerConfig())
    row, = rows
    assert row.record_parent_ids == ["C-eval", "R-native"]
    assert row.generating_result_id == "R-native" and row.execution_parent_result_id == "R-parent"
    assert row.execution_parent_ref == parent_ref.to_dict()
    assert row.family == "complexa_beam" and row.config_delta == {"beam_width": 8}
    assert set(row.selected_as) == {RECENT_PATTERN, LIFETIME_BEST}
    assert row.result_ref is None


@pytest.mark.parametrize("keep", [0, 1, 4])
def test_packing_keeps_original_recent_and_lifetime_limits(keep):
    # Rows are shared across selections; caps apply to each original view, not to their union.
    rows = [{"result_id": f"R{i}", "selected_as": {RECENT_PATTERN: i, LIFETIME_BEST: 9-i}}
            for i in range(10)]
    body = {"evidence": {"design_examples": {"items": deepcopy(rows), "shown": 10, "total": 10}}}
    expected = {r["result_id"] for group in (selected_designs(rows, RECENT_PATTERN), lifetime_designs(rows))
                for r in (group[-keep:] if keep else [])}
    _evidence_summaries(keep)(body)
    collection = body["evidence"]["design_examples"]
    assert {r["result_id"] for r in collection["items"]} == expected
    assert collection["shown"] == len(expected) and collection["total"] == 10
    assert rows[0]["selected_as"] == {RECENT_PATTERN: 0, LIFETIME_BEST: 9}


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("reopen", [False, True])
def test_exact_raw_ref_and_unified_rows_reach_both_roles(ready_current_campaign, monkeypatch, role, reopen):
    adapter, evidence, _, _ = ready_current_campaign
    raw = record("R-raw", parents=["C-current-role"])
    raw = replace(raw, target_id=adapter.target.target_id, bins=record_binding(adapter.evaluation_policy))
    adapter.archive.append(raw)
    source_ref = result_ref(raw, archive_id=adapter.origin)
    # Clustering/classification produces derived bins; the source reference must still name archived bytes.
    classified = replace(raw, bins={**raw.bins, "foldseek_su": "b", "derived_only": True})
    rows = build_design_examples([classified], [classified], {}, ReducerConfig(),
        source_result_refs={raw.result_id: source_ref}, archive_id=adapter.origin)
    assert rows[0].result_ref == source_ref and digest(to_jsonable(classified)) != source_ref.row_sha256
    evidence = replace(evidence, design_examples=rows, tick_id="selected-design-source")
    adapter.archive.append(evidence)
    if reopen:
        config = json.loads((adapter.archive.root / "tranche_controller_config.json").read_text())
        adapter = TrancheController(Archive(adapter.archive.root), target=adapter.target,
            target_pdb=adapter.target_pdb, config=config)
        evidence, = adapter.archive.iter_records(EvidenceSummary)
        assert evidence.design_examples[0].result_ref == source_ref
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    def verify(expanded):
        stored = expanded[evidence.tick_id]
        assert "examples" not in stored and "exemplars" not in stored
        assert stored["design_examples"] == to_jsonable(rows)
        assert expanded[raw.result_id] == to_jsonable(raw)
        assert digest(expanded[raw.result_id]) == source_ref.row_sha256
    _verify_role_diagnostic_lookup(adapter, evidence, role, monkeypatch, verify,
        extra_refs=[source_ref.to_dict()])


def test_live_tick_freezes_refs_before_annotation_and_passes_them_to_assembly(ready_current_campaign, monkeypatch):
    from trex import live_tick as owner
    from trex.tests.fixtures.provided_clusters import provided_clustering
    adapter, _, _, _ = ready_current_campaign
    raw = replace(record("R-live", parents=["C-current-role"]),
        target_id=adapter.target.target_id, bins=record_binding(adapter.evaluation_policy))
    adapter.archive.append(raw)
    source_ref = result_ref(raw, archive_id=adapter.origin)
    original_bytes = (adapter.archive.root / "result_records.jsonl").read_bytes()
    prepare = owner.prepare_archive_results
    assemble = owner.assemble_tick_evidence
    seen = []
    def annotate(*args, **kwargs):
        rows = prepare(*args, **kwargs)
        rows[0].bins["derived_annotation"] = True
        return rows
    def reduce(request):
        assert request.source_result_refs[raw.result_id] == source_ref
        assert request.results[0].bins["derived_annotation"] is True
        result = assemble(request)
        selected, = result.evidence.design_examples
        assert selected.result_ref == source_ref
        seen.append(selected)
        return result
    monkeypatch.setattr(owner, "prepare_archive_results", annotate)
    monkeypatch.setattr(owner, "cluster_evidence_results", provided_clustering)
    monkeypatch.setattr(owner, "assemble_tick_evidence", reduce)
    owner.run_live_tick(adapter.archive, adapter.target, tick_id="tick_000002", tick_id_int=2,
        elapsed_wall_h=1., remaining_wall_h=9., evidence_only=True,
        cfg=owner.LiveTickConfig())
    assert seen and (adapter.archive.root / "result_records.jsonl").read_bytes() == original_bytes


@pytest.mark.parametrize("items", [None, 1, "invalid"])
def test_optional_packing_retains_existing_invalid_wrapper_guard(items):
    body = {"evidence": {"design_examples": {"items": items}}}
    original = deepcopy(body)
    assert _evidence_summaries(4)(body) == []
    assert body == original

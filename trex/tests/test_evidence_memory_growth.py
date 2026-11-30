"""Synthetic growth fixtures, not measurements of a long production campaign."""
import copy

import pytest

from trex import campaign_contract
from trex.decision_context import LIMITS, prompt_view
from trex.identity import digest
from trex.llm.context_packing import MAX_REQUEST_BYTES, pack
from trex.tests.fixtures.campaign_control import campaign, bridge


def test_memory_contract_matches_implemented_presentation_limits(campaign):
    spec = campaign_contract.specification()["evidence_memory"]["current_presentation"]
    assert spec["input_rows"] == LIMITS["input_rows"]
    assert spec["detail_ref_tail"] == LIMITS["detail_refs"]
    for key in ("collection_rows", "max_lookup_rounds", "max_refs_per_lookup", "max_expanded_bytes"):
        assert spec[key] == LIMITS[key]
    assert spec["whole_request_bytes"] == MAX_REQUEST_BYTES


@pytest.mark.parametrize("n", [100, 1000, 10000])
def test_growth_preserves_old_parent_and_compacts_display_with_coverage(campaign, n):
    _, evidence = campaign
    ctx = copy.deepcopy(evidence.task_context)
    prototype = ctx["input_rows"][0]
    rows = []
    for index in range(n):
        row = copy.deepcopy(prototype)
        row["ref"].update(local_id=f"fixture-{index}", row_sha256=digest(["fixture", index]))
        row["metrics"] = {"pLDDT": 89.123456789 if index == 0 else 80,
                          "iptm": .9 if index == 0 else .5, "binder_scRMSD": 2}
        rows.append(row)
    ctx["input_rows"] = rows
    ctx["detail_refs"] = [ctx["summary_ref"], *[row["ref"] for row in rows]]
    ctx["input_row_coverage"] = {"total": n, "shown": n}
    ctx["parent_supply"]["parents"] = [{"ref": rows[0]["ref"], "admission": {"status": "admissible"}}]
    view = prompt_view(ctx)
    first = next(row for row in view["input_rows"] if row["ref"] == rows[0]["ref"])
    assert first["metrics"]["pLDDT"] == 89.123456789
    assert first["ref"] in view["detail_refs"]
    assert view["input_row_coverage"]["total"] == n
    assert len(view["input_rows"]) <= 16
    assert len(view["detail_refs"]) <= 128 + 16 + 1
    payload, receipt = pack({"task_context": view}, campaign_contract._role_prompt("planner", campaign_contract.GOAL_PROFILE))
    assert receipt["request_bytes"] <= MAX_REQUEST_BYTES
    assert len(payload) < MAX_REQUEST_BYTES
    assert len(ctx["input_rows"]) == n


def test_old_incomplete_and_selected_paired_groups_survive_history_and_packing(campaign):
    import json
    _, evidence = campaign
    ctx = copy.deepcopy(evidence.task_context)
    prototype = ctx["input_rows"][0]["ref"]
    def ref(name):
        return {**prototype, "local_id": name, "row_sha256": digest(name)}
    groups = [{"comparison_group_id": f"group-{i}", "detail_ref": ref(f"pair-{i}"),
        "parent_ref": ref(f"parent-{i}"), "coverage": {"paired_canonical_evaluation_complete": True},
        "arms": [{"lambda": lam, "solver_seed": 0, "canonical_evaluation_status": "complete",
            "canonical_evaluation_receipt_ref": ref(f"L-{i}-{lam}"), "canonical_evaluation_metrics": {"pLDDT": 81.123456789 - lam}}
            for lam in (0, .3, .4, .5)]} for i in range(200)]
    groups[0]["coverage"]["paired_canonical_evaluation_complete"] = False
    groups[0]["arms"][-1].update(canonical_evaluation_status="incomplete", canonical_evaluation_metrics=None)
    chosen_ref = groups[1]["arms"][0]["canonical_evaluation_receipt_ref"]
    groups[2]["arms"][0]["canonical_evaluation_receipt_ref"] = {**chosen_ref, "archive_id": "foreign-archive"}
    groups[3]["coverage"] = {}  # Unknown coverage is not complete.
    ctx["paired_proton_groups"] = groups
    ctx["active_question_memory"] = [{"dependencies": [chosen_ref], "detail_ref": ref("question")}]
    ctx["detail_refs"].extend(g["detail_ref"] for g in groups)
    before = copy.deepcopy(ctx)
    view = prompt_view(ctx)
    selected = view["paired_proton_groups"]
    ids = [g["comparison_group_id"] for g in selected["items"]]
    assert ids == ["group-0", "group-1", "group-3", *[f"group-{i}" for i in range(196, 200)]]
    assert selected["protected_shown"] == 3 and selected["omitted"] == 193
    arm_fields = {"canonical_evaluation_status": "canonical_evaluation_status",
                  "canonical_evaluation_receipt_ref": "canonical_evaluation_receipt_ref",
                  "canonical_evaluation_metrics": "canonical_evaluation_metrics"}
    for index in (0, 1):
        assert selected["items"][index]["arms"] == [
            {arm_fields.get(key, key): value for key, value in arm.items()} for arm in groups[index]["arms"]]
    assert all(g["detail_ref"] in view["detail_refs"] for g in selected["items"])
    body = {"task_context": view, "evidence": {"recent_ticks_history": {
        "items": ["x" * 20000] * 16, "total": 10000, "shown": 16}}}
    payload, _ = pack(body, campaign_contract._role_prompt("planner", campaign_contract.GOAL_PROFILE))
    assert json.loads(payload)["task_context"]["paired_proton_groups"] == selected
    assert ctx == before
    with pytest.raises(ValueError, match="Mandatory context"):
        pack({"task_context": view}, campaign_contract._role_prompt("planner", campaign_contract.GOAL_PROFILE), max_bytes=1000)

import copy
import json

import pytest

from trex.llm.context_packing import pack


def test_long_history_packs_without_changing_parent_metrics_or_action_authority():
    parent = {"ref": {"archive_id": "a", "local_id": "old-parent", "row_sha256": "x"},
              "metrics": {"pLDDT": 89.123456789}, "admission": "admissible"}
    body = {"task_context": {"summary_ref": {"archive_id": "a", "row_sha256": "s"},
                             "input_rows": [parent]},
            "evidence": {"recent_ticks_history": {"items": ["x" * 20000] * 16,
                                                    "shown": 16, "total": 100}},
            "action_schema": {"allowed": ["stop", "continue"]}}
    original = copy.deepcopy(body)
    payload, receipt = pack(body, "system", max_bytes=10000)
    packed = json.loads(payload)
    assert receipt["changed"] and receipt["request_bytes"] <= 10000
    assert packed["task_context"] == original["task_context"]
    assert packed["action_schema"] == original["action_schema"]
    assert packed["evidence"]["recent_ticks_history"]["total"] == 100
    assert body == original
    assert pack(body, "system", max_bytes=10000) == (payload, receipt)


def test_mandatory_or_requested_evidence_is_never_silently_truncated():
    body = {"task_context": {"summary_ref": {"row_sha256": "s"}},
            "context_expansions": [{"ref": "exact", "row": {"log": "x" * 5000}}]}
    with pytest.raises(ValueError, match="Mandatory context"):
        pack(body, "system", max_bytes=1000)
    with pytest.raises(ValueError, match="no frozen summary"):
        pack({"unknown": "x" * 5000}, "system", max_bytes=1000)


def test_small_payload_preserves_semantics():
    body = {"exact": [1.23456789, "Ωμ", None]}
    payload, receipt = pack(body, "system")
    assert json.loads(payload) == body and not receipt["changed"]


def episode_body():
    from trex.identity import digest
    items = [{"decision_id": str(i), "status": "admitted_measurements_complete",
        "has_execution_or_measurement_failure": False, "retention_reasons": ["recent_episode"],
        "details": "x" * 3000, "detail_ref": {"local_id": str(i)}} for i in range(16)]
    items[0] = {**items[0], "status": "unresolved", "retention_reasons": ["unresolved_episode"]}
    items[1] = {**items[1], "status": "closed_with_execution_or_measurement_failures",
        "has_execution_or_measurement_failure": True,
        "retention_reasons": ["latest_route_operational_failure"]}
    context = {"summary_ref": {"row_sha256": "s"}, "decision_episode_memory": {
        "items": items, "shown": 16, "total": 10000, "omitted": 9984},
        "detail_refs": [item["detail_ref"] for item in items]}
    context["presentation_sha256"] = digest(context)
    return {"task_context": context}


def test_pressure_removes_closed_examples_but_keeps_open_and_failure_whole():
    from trex.identity import digest
    body = episode_body()
    original = copy.deepcopy(body)
    payload, receipt = pack(body, "system", max_bytes=12000)
    context = json.loads(payload)["task_context"]
    memory = context["decision_episode_memory"]
    assert memory["items"] == original["task_context"]["decision_episode_memory"]["items"][:2]
    assert memory["shown"] == 2 and memory["total"] == 10000 and memory["omitted"] == 9998
    # The duplicated detail catalog goes before episodes; every shown episode
    # keeps its exact detail_ref, and the reduction is listed in the receipt.
    assert context["detail_refs"] == [original["task_context"]["summary_ref"]]
    assert [o["step"] for o in receipt["omissions"]][:1] == ["detail_catalog"]
    assert all(item["detail_ref"] for item in memory["items"])
    assert context["source_presentation_sha256"] == original["task_context"]["presentation_sha256"]
    assert context.pop("presentation_sha256") == digest(context)
    assert receipt["request_bytes"] <= 12000 and body == original
    assert pack(body, "system", max_bytes=12000) == (payload, receipt)


def test_protected_episodes_become_addressable_stubs_never_silently_forgotten():
    body = episode_body()
    payload, receipt = pack(body, "system", max_bytes=3000)
    memory = json.loads(payload)["task_context"]["decision_episode_memory"]
    original = body["task_context"]["decision_episode_memory"]["items"]
    assert [item["detail_ref"] for item in memory["items"]] == [item["detail_ref"] for item in original[:2]]
    assert all(item["stub"] for item in memory["items"]) and memory["total"] == 10000
    assert "episode_stubs_8" in {o["step"] for o in receipt["omissions"]}
    with pytest.raises(ValueError, match="Mandatory context"):
        pack(body, "system", max_bytes=600)

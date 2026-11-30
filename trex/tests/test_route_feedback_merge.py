"""Joined feedback survives exact storage, paging, display and independent packing."""
from copy import deepcopy
from dataclasses import replace

import pytest
from trex import planner
from trex.archive import Archive
from trex.identity import RecordRef, digest
from trex.evidence_pages import project_page, verify_page
from trex.route_feedback import attach_feedback, bounded_routes, feedback_rows, project_rows, value_rows
from trex.schemas import EvidenceSummary, RouteValueSummary, to_jsonable
from trex.tests.fixtures.planner_parsing import _empty_evidence
from trex.tests.fixtures.campaign_control import campaign, bridge  # noqa: F401


def route(key, **config):
    return RouteValueSummary(key, "route", "complexa_beam", "complexa_beam", "complexa_beam",
                             None, None, key, config_delta=config)


def feedback(row, **payload):
    return {key: deepcopy(getattr(row, key)) for key in
            ("strategy_key", "family", "root_family", "parent_strategy_key", "config_delta")} | payload


def test_exact_join_scopes_and_archive_hash_survive(tmp_path):
    values = [replace(route("S1", beam_width=16), strict_count=1, new_su=1, route_gpu_h=2),
              route("S2", beam_width=4)]
    selected = [feedback(values[0], strict_count=3, strict_su=2, gpu_h=1,
                         representative_failure_ids=["R-fail"])]
    before = deepcopy((values, selected))
    joined = attach_feedback(values, selected)
    assert joined[0].strict_count == 1 and joined[0].feedback["strict_count"] == 3
    assert joined[0].new_su == 1 and joined[0].feedback["strict_su"] == 2
    assert joined[0].route_gpu_h == 2 and joined[0].feedback["gpu_h"] == 1
    assert not set(selected[0]).intersection(joined[0].feedback) - {"strict_count", "strict_su", "gpu_h", "representative_failure_ids"}
    assert joined[1].feedback is None
    evidence = replace(_empty_evidence(), route_values=joined)
    raw = to_jsonable(evidence)
    assert "strategy_feedback" not in raw
    assert "feedback" not in raw["route_values"][1]
    archive = Archive(tmp_path / "archive")
    archive.append(evidence)
    loaded, = Archive(archive.root).iter_records(EvidenceSummary)
    assert loaded == evidence and to_jsonable(loaded) == raw
    reference = RecordRef("00000000-0000-4000-8000-000000000001", "evidence", evidence.tick_id, digest(raw)).to_dict()
    request = {"ref": reference, "field": "route_values", "offset": 0, "limit": 1}
    page = project_page(digest("snapshot"), request, raw)
    verify_page(page, digest("snapshot"), request)
    assert page["data"][0]["config_delta"] == {"beam_width": 16}
    assert page["data"][0]["feedback"]["representative_failure_ids"] == ["R-fail"]
    assert (values, selected) == before


@pytest.mark.parametrize("kind", ["missing", "duplicate", "mismatch"])
def test_join_never_substitutes_a_different_route(kind):
    row = route("S")
    item = feedback(row, failure_count=1)
    if kind == "missing":
        item["strategy_key"] = "missing"
    elif kind == "mismatch":
        item["config_delta"] = {"beam_width": 16}
    with pytest.raises(ValueError):
        attach_feedback([row, row] if kind == "duplicate" else [row], [item])


def test_absence_empty_and_explicit_null_round_trip(tmp_path):
    from trex.record_reconstruction import _reconstruct
    row = route("S")
    assert "feedback" not in to_jsonable(row)
    for payload in (None, {}, {"selection_order": 0, "strict_count": 0}):
        raw = {**to_jsonable(row), "feedback": payload}
        assert to_jsonable(_reconstruct(RouteValueSummary, raw)) == raw


def test_bounded_and_packed_union_retains_independent_orders_and_counts():
    from trex.llm.context_packing import _evidence_summaries
    values = [route(f"S{i}", seed=i) for i in range(25)]
    joined = to_jsonable(attach_feedback(values, [feedback(values[i], failure_count=i) for i in range(9)]))
    before = deepcopy(joined)
    wrapper = bounded_routes(joined)
    assert [r["strategy_key"] for r in value_rows(wrapper["items"])] == [f"S{i}" for i in range(9,25)]
    assert [r["strategy_key"] for r in feedback_rows(wrapper["items"])] == [f"S{i}" for i in range(9)]
    body = {"evidence": {"route_values": wrapper}}
    _evidence_summaries(4)(body)
    assert [r["strategy_key"] for r in value_rows(wrapper["items"])] == [f"S{i}" for i in range(21,25)]
    assert [r["strategy_key"] for r in feedback_rows(wrapper["items"])] == [f"S{i}" for i in range(5,9)]
    assert wrapper["total"] == 25 and wrapper["feedback_total"] == 9
    assert wrapper["value_shown"] == wrapper["feedback_shown"] == 4
    _evidence_summaries(0)(body)
    assert wrapper["items"] == [] and wrapper["shown"] == 0
    assert wrapper["total"] == 25 and wrapper["feedback_total"] == 9
    assert joined == before


def test_same_short_display_label_does_not_merge_different_rows():
    rows = [{"route_id": "same", "scope": "route", "status": "healthy", "config_delta": {"seed": 1}},
            {"route_id": "same", "scope": "route", "config_delta": {"seed": 2},
             "feedback": {"selection_order": 0, "failure_count": 2}}]
    selected = project_rows([rows[0]], [rows[1]])
    assert len(selected) == 2 and selected[0]["config_delta"] != selected[1]["config_delta"]


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_actual_role_source_binding_and_goal_table_keep_nested_feedback(campaign, monkeypatch, role):
    import json
    from trex import supervisor, goal_presentation
    from trex.execution import campaign_runtime as runtime
    from trex.llm.context_packing import pack_request
    from trex.context_profiles import GOAL_CONTEXT
    adapter, evidence = campaign
    row = route("route::fixture#abcd", beam_width=16)
    joined = attach_feedback([row], [feedback(row, strict_count=0, failure_count=2,
        representative_failure_ids=["r"], dominant_failure_axes={"pLDDT": 2})])
    evidence = replace(evidence, route_values=joined, task_context={})
    context = runtime.project(adapter, evidence, slots=2)
    evidence = replace(evidence, task_context=context)
    resolved, = runtime.resolve_context_refs(adapter, context, [context["summary_ref"]])
    assert digest(resolved["row"]) == context["summary_ref"]["row_sha256"]
    assert resolved["row"]["route_values"] == to_jsonable(joined)
    assert "strategy_feedback" not in resolved["row"]
    text = (planner.build_user_prompt(evidence, [], []) if role == "planner" else
            supervisor.build_user_prompt(evidence, [], []))
    packed = pack_request(json.loads(text), "Fixture system")
    body = json.loads(packed["validation_payload"])
    assert "strategy_feedback" not in body["evidence"]
    if "route_values" in body["evidence"]:
        shown = body["evidence"]["route_values"]["items"]
        assert shown[0]["feedback"]["strict_count"] == 0
    else:
        assert "route_values" in body["evidence"]["presentation"]["report_only_collections"]
    table_body = {"task_context": {"context_efficiency_profile": GOAL_CONTEXT},
                  "evidence": {"route_values": bounded_routes(to_jsonable(joined)*20)}}
    before = deepcopy(table_body)
    assert goal_presentation.compact(table_body) == ["evidence.route_values.items"]
    goal_presentation.expand(table_body)
    table_body["task_context"].pop("goal_table_legend", None)
    assert table_body == before

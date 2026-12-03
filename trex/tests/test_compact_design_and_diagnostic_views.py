"""Compact design-example and diagnostic-distribution views of the structural (modern) role view.

Synthetic CPU fixtures only; no provider, GPU or network call.
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from trex.identity import RecordRef, digest
from trex.schemas import DesignExample, DiagnosticMetricStat
from trex.tests.fixtures.decision_context_self_describing_view import _windowed

ARCHIVE = "bc60fba5-2883-4a3f-8e69-f7336bf5cc7f"


@pytest.fixture
def modern(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")


@pytest.fixture
def target_frame(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")


def _ref(local_id):
    return RecordRef(ARCHIVE, "result", local_id, digest({"row": local_id}))


def _stats():
    pooled = {"complexa_beam": 40, "complexa_mcts": 80}
    return {
        "complexa_native_iPAE": DiagnosticMetricStat(median_raw=0.312715885, p25_raw=0.2552466325,
                                                     p75_raw=0.6631369749999999, source_families=pooled),
        "complexa_native_pLDDT": DiagnosticMetricStat(median_raw=90.182152, p25_raw=86.36333975,
                                                      p75_raw=92.84747949999999, source_families=dict(pooled)),
        "bindcraft2_native_Binder_Net_Charge": DiagnosticMetricStat(median_raw=-6.45, p25_raw=-7.9, p75_raw=-4.0,
                                                                    source_families={"bindcraft2": 30}),
        "pxdesign_native_ipTM": DiagnosticMetricStat(median_raw=None, p25_raw=None, p75_raw=None,
                                                     source_families={"pxdesign": 8}),
    }


def _designs():
    def design(local_id, family, selected_as, metrics, axis, ref=True):
        return DesignExample(result_id=local_id, family=family, selected_as=selected_as, metrics=metrics,
                             axis_deficits={}, dominant_deficit_axis=axis,
                             result_ref=_ref(local_id) if ref else None)
    return [
        design("recent1", "complexa_mcts", {"recent_pattern": 0},
               {"pLDDT": 78.65789227187634, "iPAE": 0.5219303415842419, "binder_scRMSD": 0.42182494634144346,
                "iptm": 0.36}, "iPAE"),
        design("best1", "bindcraft2", {"lifetime_best": 0, "recent_pattern": 1},
               {"pLDDT": 92.0, "iPAE": 0.15, "binder_scRMSD": 1.0}, None),
        design("near1", "complexa_beam", {"lifetime_near_miss": 0},
               {"pLDDT": 88.8279, "iPAE": 0.2792}, "iPAE"),
        design("unbound", "pxdesign", {"lifetime_near_miss": 1}, {"pLDDT": 70.1}, "pLDDT", ref=False),
    ]


def test_metric_table_keeps_every_metric_exact_grouped_by_source_families():
    from trex.evidence.diagnostic_summary import metric_table, table_metrics
    table = metric_table(_stats())
    assert table["columns"] == ["p25_raw", "median_raw", "p75_raw"]
    groups = {json.dumps(g["source_families"], sort_keys=True): g for g in table["groups"]}
    assert set(groups) == {'{"complexa_beam": 40, "complexa_mcts": 80}', '{"bindcraft2": 30}', '{"pxdesign": 8}'}
    pooled = groups['{"complexa_beam": 40, "complexa_mcts": 80}']
    # n (records pooled) and the shared name prefix are stated once per group.
    assert pooled["n"] == 120 and pooled["prefix"] == "complexa_native_"
    assert pooled["metrics"] == {"iPAE": [0.2552466325, 0.312715885, 0.6631369749999999],
                                 "pLDDT": [86.36333975, 90.182152, 92.84747949999999]}
    single = groups['{"bindcraft2": 30}']
    assert single["n"] == 30 and "prefix" not in single  # one metric: its full name is the key
    assert single["metrics"] == {"bindcraft2_native_Binder_Net_Charge": [-7.9, -6.45, -4.0]}
    assert groups['{"pxdesign": 8}']["metrics"] == {"pxdesign_native_ipTM": [None, None, None]}
    # Every archived metric is recoverable by its exact name with its exact values.
    assert table_metrics(table) == {name: [stat.p25_raw, stat.median_raw, stat.p75_raw]
                                    for name, stat in _stats().items()}
    assert metric_table({}) is None and metric_table(None) is None


def test_metric_table_prefix_never_empties_a_metric_name():
    from trex.evidence.diagnostic_summary import metric_table, table_metrics
    families = {"f": 2}
    stats = {"m_native_a": DiagnosticMetricStat(1, 0, 2, source_families=families),
             "m_native_a_b": DiagnosticMetricStat(3, 2, 4, source_families=families),
             "m_native_": DiagnosticMetricStat(5, 4, 6, source_families=families)}
    table = metric_table(stats)
    assert all(key for group in table["groups"] for key in group["metrics"])
    assert set(table_metrics(table)) == set(stats)


def test_metric_table_reads_the_archived_json_form_identically():
    from trex.evidence.diagnostic_summary import metric_table
    from trex.schemas import to_jsonable
    assert metric_table(to_jsonable(_stats())) == metric_table(_stats())


def test_design_index_lists_each_design_once_under_its_first_role_with_exact_values():
    from trex.design_examples import index_lines, index_view
    from trex.schemas import to_jsonable
    index = index_view(_designs())
    assert index == index_view(to_jsonable(_designs()))
    # archive_id and kind are stated once; each line holds local_id + row_sha256 (the input_row_index form).
    assert index["legend"] == {"archive_id": ARCHIVE, "kind": "result",
                               "columns": ["local_id", "row_sha256", "family", "selected_as", "pLDDT", "iPAE",
                                           "binder_scRMSD", "dominant_deficit_axis"]}
    assert list(index["groups"]) == ["lifetime_best", "lifetime_near_miss", "recent_pattern"]
    best, = index["groups"]["lifetime_best"]
    assert best == ["best1", _ref("best1").row_sha256, "bindcraft2", {"lifetime_best": 0, "recent_pattern": 1},
                    92.0, 0.15, 1.0, None]
    near = index["groups"]["lifetime_near_miss"]
    assert [row[:2] for row in near] == [["near1", _ref("near1").row_sha256], ["unbound", None]]  # rank order
    assert near[0][4:] == [88.8279, 0.2792, None, "iPAE"]
    recent, = index["groups"]["recent_pattern"]  # best1 is listed once, under lifetime_best
    assert recent[4:] == [78.65789227187634, 0.5219303415842419, 0.42182494634144346, "iPAE"]
    # Each line's exact ref is reconstructable; the unbound design names none.
    refs = [(group, ref) for group, _, ref, _ in index_lines(index)]
    assert refs == [("lifetime_best", _ref("best1").to_dict()), ("lifetime_near_miss", _ref("near1").to_dict()),
                    ("lifetime_near_miss", None), ("recent_pattern", _ref("recent1").to_dict())]
    assert index_view([]) is None


def test_design_index_keeps_a_ref_from_another_archive_whole():
    from trex.design_examples import index_lines, index_view
    foreign = RecordRef("11111111-2222-4333-8444-555555555555", "result", "x1", digest({"row": "x1"}))
    rows = [*_designs(), DesignExample(result_id="x1", family="bindcraft2", selected_as={"recent_pattern": 5},
                                       metrics={}, axis_deficits={}, dominant_deficit_axis=None,
                                       result_ref=foreign)]
    index = index_view(rows)
    assert index["groups"]["recent_pattern"][-1][:2] == [foreign.to_dict(), None]
    assert ("recent_pattern", foreign.to_dict()) in [(g, ref) for g, _, ref, _ in index_lines(index)]


def test_modern_view_shows_both_compact_forms_and_target_frame_does_not(monkeypatch):
    from trex.decision_context import evidence_view
    evidence = _windowed(diagnostic_metric_stats=_stats(), design_examples=_designs())
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    view = evidence_view(evidence)
    assert "diagnostic_metric_stats" not in view and "design_examples" not in view
    assert view["diagnostic_metric_table"]["groups"]
    assert "n = records pooled" in view["diagnostic_metric_table"]["meaning"]
    assert "legend archive_id + kind" in view["design_example_index"]["meaning"]
    assert set(view["design_example_index"]["groups"]) == {"lifetime_best", "lifetime_near_miss", "recent_pattern"}
    assert view["presentation"]["compact_forms"] == {"design_example_index": "design_examples",
                                                     "diagnostic_metric_table": "diagnostic_metric_stats"}
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    legacy = evidence_view(evidence)
    assert "diagnostic_metric_table" not in legacy and "design_example_index" not in legacy
    assert "compact_forms" not in legacy["presentation"]


def test_independent_evaluations_are_shown_in_the_modern_view(modern):
    from trex.decision_context import evidence_view
    evaluations = {"by_protocol": {"esm_critic": {"evaluations": 3}}}
    view = evidence_view(_windowed(independent_evaluations=evaluations))
    shown = view["independent_evaluations"]
    assert shown["items"]["by_protocol"]["esm_critic"]["evaluations"] == 3
    assert (shown["shown"], shown["total"]) == (1, 1)
    assert "independent_evaluations" not in view["presentation"].get("report_only_collections", [])


def test_compact_forms_are_keep_members_of_the_packed_core_and_the_emergency_step(modern):
    from trex.decision_context import evidence_view
    from trex.llm import context_packing
    from trex.llm.context_blocks import block_of
    from trex.llm.retention_policy import KEEP, classify
    for key in ("diagnostic_metric_table", "design_example_index"):
        assert classify("evidence." + key).disposition == KEEP
        assert block_of("evidence." + key) == "L"
    view = evidence_view(_windowed(diagnostic_metric_stats=_stats(), design_examples=_designs()))
    out = {"evidence": json.loads(json.dumps(view))}
    context_packing._core_evidence(out)
    assert out["evidence"]["packed_core"] is True
    assert out["evidence"]["diagnostic_metric_table"] == view["diagnostic_metric_table"]
    assert out["evidence"]["design_example_index"] == view["design_example_index"]
    for key in ("diagnostic_metric_table", "design_example_index"):
        assert context_packing._emergency_keeps("evidence." + key, view[key])


def _payload(view):
    return {"task_context": {"profile": "structural_campaign", "detail_refs": []}, "evidence": view}


def test_a_design_ref_shown_only_in_the_index_is_a_typed_citation(modern):
    from trex.decision_context import evidence_view
    from trex.evidence_refs import normalize_input_references
    view = json.loads(json.dumps(evidence_view(_windowed(design_examples=_designs()))))
    payload = _payload(view)
    near = _ref("near1")
    response = {"evidence_refs": [near.to_dict()]}
    fixed, repairs, invalid = normalize_input_references(response, json.dumps(payload), {near.key})
    assert invalid == [] and fixed["evidence_refs"] == [near.key]
    assert repairs[0]["kind"] == "verified_typed_citation"
    # The same ref is not citable when the snapshot does not allow it, nor when it is not shown.
    _, _, invalid = normalize_input_references(response, json.dumps(payload), set())
    assert invalid == ["unresolved_typed_evidence_ref:" + near.key]
    hidden = _payload({k: v for k, v in view.items() if k != "design_example_index"})
    _, _, invalid = normalize_input_references(response, json.dumps(hidden), {near.key})
    assert invalid == ["unresolved_typed_evidence_ref:" + near.key]
    # A changed row hash is not the shown ref.
    other = {**near.to_dict(), "row_sha256": "0" * 64}
    _, _, invalid = normalize_input_references({"evidence_refs": [other]}, json.dumps(payload), {near.key})
    assert invalid and invalid[0].startswith("unresolved_typed_evidence_ref:")


def test_design_index_lines_supply_the_ref_but_no_row_component(modern):
    from trex.decision_context import evidence_view
    from trex.decision_dependencies import _visible_rows
    view = json.loads(json.dumps(evidence_view(_windowed(design_examples=_designs()))))
    shown = list(_visible_rows(_payload(view)))
    refs = [ref for ref, _ in shown]
    assert refs == [_ref("best1").to_dict(), _ref("near1").to_dict(), _ref("recent1").to_dict()]
    assert all(facts == {} for _, facts in shown)


def test_snapshot_exposure_inventory_counts_design_index_refs(modern):
    from trex.decision_context import evidence_view
    from trex.evidence_exposure import inventory
    view = json.loads(json.dumps(evidence_view(_windowed(design_examples=_designs()))))
    body = json.dumps(_payload(view))
    receipt = inventory({"validation_payload": body, "payload": body, "system": "s"})
    shown = {digest(r["ref"]) for r in receipt["records"]}
    assert {digest(_ref(i).to_dict()) for i in ("best1", "near1", "recent1")} <= shown
    assert receipt["inventory_valid"]


def test_reference_aliases_name_design_index_lines_and_restore_exactly(modern):
    from trex.decision_context import evidence_view
    from trex.evidence_exposure import inventory
    from trex.reference_transport import AliasDialogue, restore_input
    view = json.loads(json.dumps(evidence_view(_windowed(design_examples=_designs()))))
    body = _payload(view)
    body["task_context"]["detail_refs"] = [_ref("best1").to_dict(), _ref("near1").to_dict()]
    raw = json.dumps(body)
    dialogue = AliasDialogue({"snapshot_id": "snap", "detail_refs": body["task_context"]["detail_refs"]}, "planner")
    sent = dialogue.encode({"payload": raw, "validation_payload": raw, "system": "s"})
    alias = {digest(ref): name for name, ref in dialogue.aliases.items()}
    shown = json.loads(sent["payload"])["evidence"]["design_example_index"]
    assert shown["legend"]["columns"][0] == "ref" and "archive_id" not in shown["legend"]
    assert shown["groups"]["lifetime_best"][0][:2] == [alias[digest(_ref("best1").to_dict())], "bindcraft2"]
    assert [line[0] for line in shown["groups"]["lifetime_near_miss"]] == [alias[digest(_ref("near1").to_dict())],
                                                                          "unbound"]
    # A ref without an alias is sent whole, still exact.
    assert shown["groups"]["recent_pattern"][0][0] == _ref("recent1").to_dict()
    canonical = json.loads(sent["validation_payload"])["evidence"]["design_example_index"]
    assert canonical["groups"]["lifetime_best"][0][0] == _ref("best1").to_dict()
    assert json.loads(restore_input(sent["payload"], sent["reference_transport"])) == json.loads(
        sent["validation_payload"])
    exposed = sent["reference_transport"]["manifest"]["exposed"]
    assert set(exposed) == {alias[digest(_ref("best1").to_dict())], alias[digest(_ref("near1").to_dict())]}
    receipt = inventory({"validation_payload": sent["validation_payload"], "payload": sent["payload"], "system": "s"})
    assert {digest(_ref(i).to_dict()) for i in ("best1", "near1", "recent1")} <= {digest(r["ref"])
                                                                                  for r in receipt["records"]}
    assert receipt["inventory_valid"]


def test_unchanged_target_frame_view_has_no_compact_forms(target_frame):
    from trex.decision_context import evidence_view
    view = evidence_view(_windowed(diagnostic_metric_stats=_stats(), design_examples=_designs()))
    assert view["presentation"]["omitted_collections"] == ["design_examples"]
    assert "diagnostic_metric_table" not in view and "design_example_index" not in view


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_both_compact_forms_survive_into_the_packed_core(modern, role):
    """A request forced into the packed core (a maximal dependency block beside a late-scale view)
    still carries both compact forms whole: they are KEEP members of the core."""
    from trex import campaign_contract, planner, supervisor
    from trex.decision_dependencies import KEY, MAX_BYTES
    from trex.llm.context_packing import MAX_REQUEST_BYTES, fixed_cost, pack
    from trex.tests.fixtures import prompt_growth as growth
    context = growth.build_context(n_rows=2000, n_decisions=120, n_failing=30, n_open=10, n_cards=20,
                                   n_groups=12, n_plans=16)
    evidence = replace(growth.evidence(context), diagnostic_metric_stats=_stats(), design_examples=_designs())
    if role == "planner":
        body = json.loads(planner.build_user_prompt(evidence, growth.active_cards(20), []))
    else:
        hypotheses, candidates = growth.supervisor_inputs(context, families_per_card=2)
        body = json.loads(supervisor.build_user_prompt(evidence, hypotheses, candidates))
    system = campaign_contract.system_prompt(role)
    trial = {**body, KEY: {"rows": [{"ref": {"archive_id": growth.ARCHIVE, "kind": "result", "local_id": "big",
                                             "row_sha256": "0" * 64}, "facts": {"log": "x" * 60000}}]}}
    trial[KEY]["rows"][0]["facts"]["log"] = "x" * (60000 + MAX_BYTES - 8 - fixed_cost(trial, system))
    payload, _ = pack(trial, system, max_bytes=MAX_REQUEST_BYTES + (16384 if role == "supervisor" else 0))
    sent = json.loads(payload)
    assert sent["evidence"].get("packed_core") is True
    assert sent["evidence"]["design_example_index"] == body["evidence"]["design_example_index"]
    assert sent["evidence"]["diagnostic_metric_table"] == body["evidence"]["diagnostic_metric_table"]

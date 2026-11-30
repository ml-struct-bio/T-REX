"""Alternate observation layouts cannot authorize facts by reference alone."""
from copy import deepcopy
import pytest

from trex.observations.memory import row_view, snapshot_row, mouse_metrics_view
from trex.tests.fixtures.parent_advisory_retention import source_context, assessment, exact


@pytest.mark.parametrize("advisory_present", [False, True])
@pytest.mark.parametrize("related", [False, True])
@pytest.mark.parametrize("layout", ["R", "mouse"])
def test_malformed_optional_memory_does_not_discard_valid_decision(advisory_present, related, layout):
    context, row = source_context()
    ref = row["advisory"][0]["detail_ref"]
    bad = {"kind": "complex_prediction" if layout == "R" else "mouse",
           "detail_ref": deepcopy(ref) if related else exact("receipt", "unrelated", {"other": 1}),
           layout: "malformed optional view"}
    if not advisory_present:
        row.pop("advisory")
    body = {"task_context": {"input_rows": [deepcopy(row)]},
            "evidence": {"advisory_prediction_designs": {"items": [bad]}}}
    assert assessment(context, row, body)["eligible"]
    if advisory_present:
        body["task_context"]["input_rows"][0].pop("advisory")
        assert not assessment(context, row, body)["eligible"]


@pytest.mark.parametrize("layout", ["memory", "receipt"])
def test_mouse_equivalent_projection_supplies_exact_existing_facts(layout):
    context, row = source_context()
    record = {"kind": 'mouse_refold', "protocol_id": "fixture_mouse", "status": "complete",
              "observation_id": "mouse", "input_ref": row["ref"]}
    receipt = {"metrics": {"pLDDT": 42.0, "RMSD_A": 3.2},
               "cross_reactivity": "unmeasured", "protocol_id": "fixture_mouse"}
    raw = snapshot_row(record, receipt)
    ref = exact("receipt", "observation:mouse", raw)
    memory = {**record, "detail_ref": ref,
              "mouse": {**mouse_metrics_view(receipt), "cross_reactivity": "unmeasured"}}
    row["advisory"] = [row_view(memory)]
    shown = deepcopy(row)
    shown.pop("advisory")
    body = {"task_context": {"input_rows": [shown]}}
    if layout == "memory":
        body["evidence"] = {"advisory_mouse_designs": {"items": [memory]}}
    else:
        body["context_expansions"] = [{"ref": ref, "row": raw}]
    assert assessment(context, row, body)["eligible"]


def test_full_receipt_does_not_invent_unshown_derived_canonical_consistency():
    context, row = source_context()
    record = {"kind": "complex_prediction", "protocol_id": "fixture_models", "status": "complete",
              "observation_id": "model", "input_ref": row["ref"]}
    receipt = {"pose_support": "support", "samples": [{"mapping_status": "complete"}]}
    raw = snapshot_row(record, receipt)
    ref = exact("receipt", "observation:model", raw)
    row["advisory"] = [{"kind": record["kind"], "protocol_id": record["protocol_id"],
        "status": "complete", "detail_ref": ref, "pose_support": "support", "invalid_samples": 0,
        "model_verdicts": {"canonical_af2": "no_support", "model": "support"}}]
    shown = deepcopy(row)
    shown.pop("advisory")
    body = {"task_context": {"input_rows": [shown]},
            "context_expansions": [{"ref": ref, "row": raw}]}
    assert not assessment(context, row, body)["eligible"]


def test_nested_boolean_cannot_match_observed_number_in_list():
    context, row = source_context()
    row["advisory"][0]["comparison"]["samples"] = [{"count": 1}]
    shown = deepcopy(row)
    shown["advisory"][0]["comparison"]["samples"][0]["count"] = True
    assert not assessment(context, row, {"task_context": {"input_rows": [shown]}})["eligible"]


@pytest.mark.parametrize("ref", [None, {"local_id": "observation:parent-panel"}])
def test_unbound_observation_stays_inline_but_cannot_use_external_shortcut(ref):
    context, row = source_context()
    row["advisory"][0]["detail_ref"] = ref
    shown = deepcopy(row)
    body = {"task_context": {"input_rows": [shown]}}
    assert assessment(context, row, body)["eligible"]
    item = shown.pop("advisory")[0]
    body["task_context"]["advisory_observations"] = {"items": [item]}
    assert not assessment(context, row, body)["eligible"]


def test_malformed_matching_raw_receipt_uses_missing_fact_path():
    context, row = source_context()
    record = {"kind": 'mouse_refold', "protocol_id": "fixture_mouse", "status": "complete",
              "observation_id": "bad", "input_ref": row["ref"]}
    raw = snapshot_row(record, {"metrics": "bad optional receipt"})
    ref = exact("receipt", "observation:bad", raw)
    row["advisory"] = [{"kind": 'mouse_refold', "protocol_id": "fixture_mouse", "status": "complete",
                        "detail_ref": ref, "metrics": {"pLDDT": 42.0}}]
    shown = deepcopy(row)
    shown.pop("advisory")
    body = {"task_context": {"input_rows": [shown]}, "context_expansions": [{"ref": ref, "row": raw}]}
    assert not assessment(context, row, body)["eligible"]

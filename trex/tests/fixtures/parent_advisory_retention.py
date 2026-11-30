"""Fixtures and helpers that ``test_parent_advisory_retention.py`` shares with other test modules."""

from copy import deepcopy
import json
from trex import decision_dependencies as dep
from trex.identity import digest


ORIGIN = "11111111-1111-4111-8111-111111111111"


def exact(kind, local_id, value):
    return {"archive_id": ORIGIN, "kind": kind, "local_id": local_id, "row_sha256": digest(value)}


def advisory(status="complete"):
    item = {"kind": "complex_prediction", "protocol_id": "fixture_panel", "status": status}
    if status in {"complete", "incomplete"}:
        item.update(
            target_panel={"states": ["on", "off"]},
            comparison={"parent_contrary_marker": -0.25, "measured_affinity": None, "sample_count": 1},
            state_failures={"off": {"failure_class": "oom"}} if status == "incomplete" else {})
    if status == "failed":
        item["failure_reason"] = "Fixture parser failure, not a nonbinding verdict"
    item["detail_ref"] = exact("receipt", "observation:parent-panel", item)
    return item


def source_context(status="complete"):
    row = {"ref": exact("result", "parent", {"raw": "parent"}),
           "family": "proteinmpnn_redesign", "batch_id": "parent-batch",
           "metrics": {"pLDDT": 95.0, "iPAE": 3.0, "binder_scRMSD": 1.0},
           "bins": {"canonical_evaluation_class": "strict", "observation_profile": "structural_binder"},
           "execution_history": {"dispatched_batches": 2},
           "display_reason": "active_question_dependency",
           "advisory": [advisory(status)]}
    context = {
        "archive_id": ORIGIN, "snapshot_id": digest({"snapshot": "fixture"}),
        "profile": "structural_campaign", "context_efficiency_profile": "goal_context",
        "input_rows": [row], "input_row_coverage": {"total": 1},
        "advisory_observations": {"items": [
            {"id": "newer-one"}, {"id": "newer-two"},
            deepcopy(row["advisory"][0])]},
    }
    context["context_sha256"] = digest(context)
    return context, row


def decision(row):
    return {"cards": [{"comparison_refs": [row["ref"]]}]}


def assessment(context, row, body):
    return dep.assess(decision(row), role="planner", context=context,
                      payload=json.dumps(body))["proposals"][0]

import copy
import json
from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from trex import campaign_contract, context_discovery as discovery, planner
from trex.decision_context import prompt_view

MODERN_PROFILE = "structural_campaign"
from trex.execution import campaign_runtime as runtime
from trex.identity import EvidenceSnapshot, RecordRef, digest
from trex.schemas import ResultRecord
from trex.tests.fixtures.campaign_control import bridge, campaign, card  # noqa: F401
from trex.tests.test_dependency_redecision import gated, final
from trex.tests.fixtures.output_contract_v2 import response


def request(**where):
    return {"collection": "parents", "where": where, "offset": 0, "limit": 4}


def test_early_parent_beyond_full_and_index_views_discovered_in_one_round(campaign, monkeypatch):
    adapter, evidence = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id="early_parent"))
    for i in range(110):
        adapter.archive.append(replace(original, result_id=f"later_{i:03}"))
    ctx = runtime.project(adapter, evidence)
    ctx["profile"] = MODERN_PROFILE
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", MODERN_PROFILE)
    evidence = gated(replace(evidence, task_context=ctx))
    ctx = evidence.task_context
    early = next(row["ref"] for row in ctx["input_rows"] if row["ref"]["local_id"] == "early_parent")
    view = prompt_view(ctx)
    assert early not in [row["ref"] for row in view["input_rows"]]
    assert "early_parent" not in [row[0] for row in view["input_row_index"]["rows"]]
    value = card(evidence)
    value["comparison_refs"] = [{"ref": early, "primary": True}]
    value["proposals"][0]["execution_parent_ref"] = early
    lookup = {"snapshot_id": ctx["snapshot_id"], discovery.REQUEST: [request(local_id="early_parent")],
              "rationale": "Compare the early parent and its recorded attempts."}
    client = MagicMock()
    client.chat.side_effect = [response(lookup), response(final(value))]
    monkeypatch.setattr(planner, "create_client", lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1,
        context_resolver=lambda refs: runtime.resolve_context_refs(adapter, ctx, refs))
    assert out.valid and out.cards, out.fail_reason
    assert client.chat.call_count == 2
    assert campaign_contract.build_candidates(out.cards, evidence)[0].parent_result_id == "early_parent"
    bundle = json.loads(client.chat.call_args_list[1].args[0][0]["content"])[discovery.KEY][0]
    assert bundle["rows"][0]["ref"] == early
    assert bundle["total_matching"] == bundle["shown"] == 1
    assert out.usage["decision_dependencies"]["proposals"][0]["eligible"]
    assert len(out.usage["context_calls"]) == 2


def test_method_and_config_select_the_same_attempt_not_separate_hits():
    origin = "00000000-0000-0000-0000-000000000001"
    row = {"metrics": {"pLDDT": 73}}
    ref = RecordRef(origin, "result", "parent", digest(row))
    h = {"attempts": [{"method_family": "a", "config_delta_sha256": digest(1)},
                      {"method_family": "b", "config_delta_sha256": digest(2)}]}
    href = RecordRef(origin, "receipt", "history", digest(h))
    snapshot = EvidenceSnapshot([(ref, row), (href, h)])
    ctx = {"context_efficiency_profile": "shared_evidence", "snapshot_id": snapshot.snapshot_id,
           "input_rows": [{"ref": ref.to_dict(), **row, "execution_history": {"detail_ref": href.to_dict()}}]}
    ctx["context_sha256"] = digest(ctx)
    assert discovery.resolve(request(attempt_method="a", config_delta_sha256=digest(2)), ctx, snapshot)["total_matching"] == 0
    found = discovery.resolve(request(attempt_method="a", config_delta_sha256=digest(1)), ctx, snapshot)
    assert found["rows"][0]["ref"] == ref.to_dict()
    discovery.verify(found, ctx, request(attempt_method="a", config_delta_sha256=digest(1)))
    found["rows"][0]["facts"]["metrics"]["pLDDT"] = 99
    with pytest.raises(ValueError, match="hash"):
        discovery.verify(found, ctx, found["request"])


@pytest.mark.parametrize("change", [{"limit": 5}, {"offset": -1}, {"collection": "files"},
    {"where": {"path": "/etc/passwd"}}, {"where": {"config_delta_sha256": "unknown"}}])
def test_scope_selector_is_typed_and_bounded(change):
    with pytest.raises(ValueError):
        discovery.validate({**request(), **change})


def test_duplicate_rich_route_cannot_hide_another_route_or_recorded_root():
    from trex.llm.row_priority import priority_order
    rows = []
    for i in range(32):
        rows.append({"ref": {"local_id": str(i)}, "family": "a" if i < 31 else "b",
                     "bins": {"root_cluster_id": "dominant" if i < 30 else "other"},
                     "structural_progress": {"status": "strict" if i < 30 else "native_only"}})
    legacy = priority_order(rows, set())
    assert all(row["family"] == "a" for row, _, _ in legacy[:24])
    modern = priority_order(rows, set(), diverse=True)
    assert {row["family"] for row, _, _ in modern[:3]} == {"a", "b"}
    assert {row["bins"]["root_cluster_id"] for row, _, _ in modern[:3]} == {"dominant", "other"}
    protected = digest(rows[10]["ref"])
    assert priority_order(rows, {protected}, diverse=True)[0][0] == rows[10]

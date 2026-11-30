"""Exact excluded-result discovery and delivery; CPU/mock, not native qualification."""
import json
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from trex import context_discovery as discovery, planner, supervisor
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
from trex.context_profiles import SHARED_EVIDENCE
from trex.decision_dependencies import _visible_rows
from trex.execution import campaign_runtime as runtime
from trex.identity import EvidenceSnapshot, RecordRef, digest
from trex.methods.evidence import evaluation_feedback
from trex.schemas import ResultRecord, to_jsonable
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401
from trex.tests.fixtures.lookup_dialogue import reply
from trex.tests.fixtures.planner_reply import planner_reply


ORIGIN = "00000000-0000-0000-0000-000000000001"


from trex.tests.fixtures.excluded_evaluation_lookup import record  # noqa: F401


def context(records):
    entries = [(RecordRef(ORIGIN, "result", r.result_id, digest(to_jsonable(r))), to_jsonable(r))
               for r in records]
    snapshot = EvidenceSnapshot(entries)
    ctx = {"snapshot_id": snapshot.snapshot_id,
           "input_rows": [{"ref": ref.to_dict()} for ref, row in entries]}
    ctx["context_sha256"] = digest(ctx)
    return ctx, snapshot


def request(group, **changes):
    where = {k: group[k] for k in ("family", "protocol_sha256", "target_scope_sha256", "critic_usage")}
    out = {"collection": "results", "where": {**where, "verification": "excluded_unverified"},
           "offset": 0, "limit": 4}
    out.update(changes)
    return out


def excluded(name, key="output_chain_identity"):
    item = record(name)
    return replace(item, bins={**item.bins, key: "unverified"})


def test_same_groups_and_exclusions_preserve_status_missingness_and_exact_sources():
    both = excluded("both")
    missing = record("missing", bins={"scoring_protocol_sha256": digest("protocol"),
                     "target_sequence_sha256": digest("target"), "critic_usage": "evaluation_only"})
    rows = [excluded("identity"), excluded("protocol", "scoring_protocol_status"),
            replace(both, bins={**both.bins, "scoring_protocol_status": "unverified"}),
            record("broken_map", artifacts={"output_chain_map": "{"}), missing,
            record("empty_hash", artifacts={"output_chain_map": json.dumps({
                "binder_chain": "B", "sequence_sha256": {"B": ""}})}),
            record("empty_metrics", metrics={}), record("low_score", metrics={"esmfold2_fast_iptm": .1}),
            record("failure", exit_status="nonzero_exit"),
            record("settlement", exit_status="no_artifacts", bins={**record("x").bins, "accounting_only": "1"}),
            record("native", method_family="rfd4_proteina"),
            replace(excluded("other_protocol"), bins={**record("x").bins, "output_chain_identity": "unverified", "scoring_protocol_sha256": digest("other")}),
            replace(excluded("other_target"), target_id="other"),
            replace(excluded("other_construct"), bins={**excluded("x").bins, "target_sequence_sha256": digest("other")}),
            replace(excluded("other_usage"), bins={**excluded("x").bins, "critic_usage": "outer_loop_selection"})]
    ctx, snapshot = context(rows)
    summary = evaluation_feedback(rows)
    for group in summary["protocols"]:
        selected = []
        req = request(group, limit=2)
        while True:
            bundle = discovery.resolve(req, ctx, snapshot)
            discovery.verify(bundle, ctx, req)
            assert bundle["total_matching"] == group["excluded_unverified"]
            selected.extend(bundle["rows"])
            if bundle["next_offset"] is None:
                break
            req = {**req, "offset": bundle["next_offset"]}
        assert len(selected) == group["excluded_unverified"]
        assert len({r["ref"]["local_id"] for r in selected}) == len(selected)
        for row in selected:
            raw = snapshot.resolve(RecordRef.from_json(row["ref"]))
            assert digest(raw) == row["ref"]["row_sha256"]
            assert row["facts"]["scope"] == {k: raw["bins"][k] for k in
                ("output_chain_identity", "scoring_protocol_status") if k in raw["bins"]}
            assert "metrics" not in row["facts"]
    main = next(g for g in summary["protocols"] if g["completed_evaluations"] == 8)
    req = request(main)
    first = discovery.resolve(req, ctx, snapshot)
    second = discovery.resolve({**req, "offset": first["next_offset"]}, ctx, snapshot)
    found = {r["ref"]["local_id"]: r["facts"] for r in first["rows"] + second["rows"]}
    assert set(found) == {"identity", "protocol", "both", "broken_map", "missing", "empty_hash"}
    assert found["broken_map"]["scope"]["output_chain_identity"] == "verified"
    assert found["broken_map"]["binder_sequence_sha256"] is None
    assert found["missing"]["scope"] == {}
    assert found["empty_hash"]["binder_sequence_sha256"] is None
    assert found["protocol"]["binder_sequence_sha256"] == digest("protocol")
    # Projection copies cannot replace the exact frozen record.
    for row in ctx["input_rows"]:
        row.update(bins={"scoring_protocol_status": "verified"}, metrics={"pLDDT": 99})
    ctx["context_sha256"] = digest({k: v for k, v in ctx.items() if k != "context_sha256"})
    assert discovery.resolve(req, ctx, snapshot)["total_matching"] == 6
    with pytest.raises(ValueError, match="outside"):
        discovery.resolve({**req, "offset": 7}, ctx, snapshot)
    first["rows"][0]["facts"]["binder_sequence_sha256"] = "invented"
    with pytest.raises(ValueError, match="hash"):
        discovery.verify(first, ctx, req)


def test_recorded_fallback_groups_and_dynamic_evaluator_use_same_predicate(monkeypatch):
    monkeypatch.setattr("trex.backend_extensions.load_backend_adapters",
                        lambda: {"custom_evaluator": SimpleNamespace(evidence_kind="independent_evaluation")})
    rows = [record("fallback", method_family="custom_evaluator", bins={})]
    ctx, snapshot = context(rows)
    group = evaluation_feedback(rows)["protocols"][0]
    assert group["protocol_sha256"] == "unrecorded" and group["critic_usage"] == "legacy_diagnostic"
    assert discovery.resolve(request(group), ctx, snapshot)["rows"][0]["ref"]["local_id"] == "fallback"


@pytest.mark.parametrize("change", [
    {"where": {}}, {"where": {"family": "esmfold2_fast"}}, {"offset": True}, {"limit": 2.0},
    {"limit": 5}, {"offset": -1},
])
def test_result_selectors_keep_existing_typed_bounds(change):
    group = evaluation_feedback([excluded("x")])["protocols"][0]
    with pytest.raises(ValueError):
        discovery.validate(request(group, **change))


def test_exact_group_selector_rejects_unknown_filters_and_snapshot_revision():
    row = excluded("x")
    ctx, snapshot = context([row])
    group = evaluation_feedback([row])["protocols"][0]
    req = request(group)
    for change in ({"unknown": "value"}, {"verification": "all"},
                   {"family": True}, {"target_scope_sha256": "bad"}):
        with pytest.raises(ValueError):
            discovery.validate({**req, "where": {**req["where"], **change}})
    ctx["input_rows"][0]["ref"]["row_sha256"] = digest("different revision")
    with pytest.raises(ValueError, match="revision mismatch"):
        discovery.resolve(req, ctx, snapshot)


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("summary_first", [False, True])
@pytest.mark.parametrize("bridge", [STRUCTURAL_BINDER_PROFILE], indirect=True)
def test_both_roles_find_excluded_sources_inside_existing_two_round_budget(campaign, monkeypatch, role, summary_first):
    adapter, evidence = campaign
    adapter.config["campaign"]["context_profile"] = SHARED_EVIDENCE
    original = next(adapter.archive.iter_records(ResultRecord))
    rows = [excluded("early_identity"), excluded("early_protocol", "scoring_protocol_status"),
            *[record("later_" + str(i)) for i in range(24)]]
    rows = [replace(r, result_id="esmfold2_fast_" + digest(r.result_id)[:24], target_id=original.target_id,
                    artifacts={**original.artifacts, **r.artifacts}) for r in rows]
    for row in rows:
        adapter.archive.append(row)
    block = evaluation_feedback(rows)
    group = block["protocols"][0]
    assert group["excluded_unverified"] == 2
    evidence = replace(evidence, independent_evaluations=block)
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    ctx = evidence.task_context
    resolve = partial(runtime.resolve_context_refs, adapter, ctx)
    req = request(group, limit=2)
    final = {"abstain": True, "rationale": "CPU/mock source traceability check."}
    if role == "planner":
        final = planner_reply(**final)
    else:
        final.update(mode_mixture={}, candidate_decisions=[], actions=[])
    observed = []

    def chat(messages, **kwargs):
        body = json.loads(messages[0]["content"])
        observed.append(body)
        if len(observed) == 1:
            lookup = ({"needs_context_refs": [ctx["summary_ref"]]} if summary_first else
                      {discovery.REQUEST: [req]})
            return reply({"snapshot_id": ctx["snapshot_id"], **lookup, "rationale": "Inspect excluded evaluation sources."})
        if len(observed) == 2:
            lookup = ({discovery.REQUEST: [req]} if summary_first else
                      {"needs_context_refs": [r["ref"] for r in body[discovery.KEY][0]["rows"]]})
            return reply({"snapshot_id": ctx["snapshot_id"], **lookup, "rationale": "Inspect exact validation records."})
        return reply(final)

    client = MagicMock()
    client.chat.side_effect = chat
    module = planner if role == "planner" else supervisor
    monkeypatch.setattr(module, "create_client", lambda *a, **kw: client)
    if role == "planner":
        out = module.call_planner(evidence, [], [], tick_id_int=1, context_resolver=resolve)
    else:
        out = module.call_supervisor(evidence, [], [], context_resolver=resolve)
    assert out.valid and (len(out.cards) == 1 if role == "planner" else out.abstain), out.fail_reason
    assert len(observed) == 3 and observed[-1]["context_lookup_rounds_remaining"] == 0
    assert discovery.legend(ctx)["collections"]["results"]["where"]["verification"].startswith("excluded_unverified")
    bundle = observed[-1][discovery.KEY][0]
    discovery.verify(bundle, ctx, req)
    refs = [r["ref"] for r in bundle["rows"]]
    assert {r["local_id"] for r in refs} == {r.result_id for r in rows[:2]}
    visible = {digest(ref): facts for ref, facts in _visible_rows(observed[-1])}
    for row in bundle["rows"]:
        assert "metrics" not in row["facts"]
        if summary_first:
            assert visible[digest(row["ref"])] == row["facts"]
    receipt = out.usage["evidence_exposure"]
    assert receipt["inventory_valid"], receipt["invalid_locations"]
    for ref in refs:
        item = next(r for r in receipt["records"] if r["ref"] == ref)
        assert any(o["representation"] == "contract_projection" for o in item["occurrences"])
    if not summary_first:
        fetched = {item["ref"]["local_id"]: item["row"] for item in observed[-1]["context_expansions"]}
        for row in rows[:2]:
            assert fetched[row.result_id] == to_jsonable(row)

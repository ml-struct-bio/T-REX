"""Shared route ownership and actual optional lookup delivery; synthetic CPU facts."""
from copy import deepcopy
from dataclasses import replace
from functools import partial
import json
from unittest.mock import MagicMock, patch

import pytest

from trex import context_discovery as discovery, planner, supervisor, live_tick
from trex.archive import Archive
from trex.evidence import route_ledger as routes
from trex.evidence.route_views import FAMILY_COUNTS, family_accounting, query_routes
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.llm import context_packing as packing
from trex.schemas import EvidenceSummary, to_jsonable
from trex.tests.fixtures.decision_context_self_describing_view import _cand, _canonical_L, _rec, STRICT
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.tests.fixtures.lookup_dialogue import reply, final_card


def mixed_cost_case(unknown=False):
    """Built under the campaign pair in force; the score row is that pair's complete canonical L."""
    from trex.af2_protocol import selected_observation_profile
    a = _cand("A", "complexa_beam", {"beam_width": 8})
    b = _cand("B", "complexa_beam", {"beam_width": 16})
    native = _rec("dA", "complexa_beam", 1.)
    score = _canonical_L(_rec("LA", "structure_refilter", .5, STRICT,
        {"refilter_source": "dA", "refilter_role": "canonical_score_conversion", "foldseek_su": "one"}),
        selected_observation_profile())
    return routes.build([native, score], {"dA": a}, {"A": a, "B": b},
        {"A": {"dispatch_state": "claimed", "final_rows": 1},
         "B": {"dispatch_state": "closed", "final_rows": 0}},
        {"A": {"charged_gpu_h": 1.}, "B": {"charged_gpu_h": None if unknown else 1.}})


@pytest.mark.parametrize("unknown", [False, True])
def test_cost_uses_full_routes_and_counts_have_only_one_stored_owner(unknown, tmp_path):
    data = mixed_cost_case(unknown)
    raw = data["family_route_accounting"]["complexa_beam"]
    assert not set(FAMILY_COUNTS) & set(raw)
    assert raw["su_per_route_gpu_h"] == (None if unknown else .4)
    value = family_accounting(data)["complexa_beam"]
    assert value["owned_su"] == value["strict_rows"] == 1
    assert value["near_miss_rows"] == 0
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    ev = replace(_empty_evidence(), route_ledger=data["route_ledger"], family_route_accounting={**data["family_route_accounting"],
        "complexa_beam": {**raw, "owned_su": 999}})
    assert not set(FAMILY_COUNTS) & set(ev.family_route_accounting["complexa_beam"])
    archive = Archive(tmp_path/"archive")
    archive.append(ev)
    restored, = Archive(archive.root).iter_records(EvidenceSummary)
    assert family_accounting(to_jsonable(restored)) == family_accounting(data)
    assert not set(FAMILY_COUNTS) & set(json.loads((archive.root/"evidence_summaries.jsonl").read_text())["family_route_accounting"]["complexa_beam"])


def test_unavailable_or_capped_routes_never_become_zero_totals():
    data = mixed_cost_case()
    for ledger in ({}, {"status": "unavailable"}, routes.view(data["route_ledger"], 1)):
        source = {**data, "route_ledger": ledger}
        assert all(family_accounting(source)["complexa_beam"][key] is None for key in FAMILY_COUNTS)
    before = deepcopy(data)
    result = family_accounting(data)
    result["complexa_beam"]["root_credit"]["su"] = 999
    assert data == before


def test_exact_requested_config_input_scope_and_settings_are_not_conflated():
    a = _cand("A", "complexa_beam", {"beam_width": 8})
    b = _cand("B", "complexa_beam", {"beam_width": 8}, parent="R1")
    rows = [_rec("a", "complexa_beam", .1, bins={"effective_launch_config": json.dumps({"effective_config": {"beam_width": 16}})}),
            _rec("b", "complexa_beam", .2)]
    data = routes.build(rows, {"a": a, "b": b}, {"A": a, "B": b}, {})
    ledger = data["route_ledger"]
    assert query_routes(ledger, {"family": "complexa_beam", "config": {"beam_width": 8}})["total_matching"] == 2
    exact = query_routes(ledger, {"family": "complexa_beam", "config": {"beam_width": 8}, "execution_scope": None})
    assert exact["shown"] == 1 and exact["rows"][0]["route_id"] == routes.candidate_route_id(a)
    assert query_routes(ledger, {"config": {"beam_width": 16}})["total_matching"] == 0
    assert query_routes(ledger, {"config": {}})["total_matching"] == 0
    assert query_routes(ledger, {"config": {"beam_width": 8.0}})["total_matching"] == 2
    assert query_routes(ledger, {"config": {"beam_width": True}})["total_matching"] == 0
    unrecorded = routes.build([_rec("unknown", "complexa_beam", .1)], {}, {}, {})["route_ledger"]
    assert query_routes(unrecorded, {"family": "complexa_beam"})["total_matching"] == 1
    assert query_routes(unrecorded, {"config": {}})["total_matching"] == 0
    assert routes.candidate_history(a, ledger)["row"] == exact["rows"][0]["row"]
    assert "operator_id" not in exact["rows"][0]["row"]


def prepare(campaign, context_profile=None):
    adapter, evidence = campaign
    actions = [_cand("c"+str(i), "complexa_beam", {"beam_width": 8, "nsteps": 200+i}) for i in range(35)]
    from trex.af2_protocol import selected_observation_profile
    generated = [_rec("r"+str(i), "complexa_beam", .1) for i in range(35)]
    # Each design's strict SU evidence is its complete canonical L row under the campaign's pair.
    scored = [_canonical_L(_rec("L"+str(i), "structure_refilter", .05, STRICT,
                                {"refilter_source": row.result_id, "refilter_role": "canonical_score_conversion",
                                 "foldseek_su": "unique-"+str(i)}, parent_ids=["chain"+str(i), row.result_id]),
                           selected_observation_profile()) for i, row in enumerate(generated)]
    records = generated + scored
    data = routes.build(records, {row.result_id: c for row,c in zip(generated, actions)}, {c.candidate_id:c for c in actions}, {})
    if context_profile is not None:
        adapter.config["campaign"]["context_profile"] = context_profile
    evidence = replace(evidence, route_ledger=data["route_ledger"], family_route_accounting=data["family_route_accounting"])
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    rid = list(data["route_ledger"]["routes"])[-1]
    candidate = next(c for c in actions if routes.candidate_route_id(c) == rid)
    return adapter, evidence, data, rid, candidate


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("context_profile", ["legacy", "shared_evidence", "goal_context"])
def test_optional_lookup_reaches_actual_role_and_survives_packing_and_reopen(campaign, monkeypatch, role, context_profile):
    adapter, evidence, data, rid, candidate = prepare(campaign, context_profile)
    selector = {"collection": "routes", "where": {"family": candidate.method_family, "config": candidate.config_delta},
                "offset": 0, "limit": 1}
    ask = {"snapshot_id": evidence.task_context["snapshot_id"], "needs_context_scopes": [selector],
           "rationale": "Inspect this requested setup before proposing or ranking work."}
    resolver = MagicMock(wraps=partial(runtime.resolve_context_refs, adapter, evidence.task_context))
    client = MagicMock()
    final = final_card(evidence) if role == "planner" else {"abstain": True, "candidate_decisions": [], "actions": [], "rationale": "Fixture review"}
    citation = "context_scope_results[0].rows[0].row.owned_su"
    if role == "planner":
        final["cards"][0]["evidence_refs"] = [citation]
    client.chat.side_effect = [reply(ask), reply(final)]
    module = planner if role == "planner" else supervisor
    monkeypatch.setattr(module, "create_client", lambda *a, **kw: client)
    shared = {}
    if role == "planner":
        out = planner.call_planner(evidence, [], [], tick_id_int=1, context_resolver=resolver, shared_context=shared)
    else:
        out = supervisor.call_supervisor(evidence, [], [], context_resolver=resolver, shared_context=shared)
    assert out.valid, out.fail_reason
    assert client.chat.call_count == 2 and resolver.call_count == 1
    messages = client.chat.call_args_list[-1].args[0]
    body = json.loads(next(m["content"] for m in messages if m["role"] == "user"))
    bundle, = body[discovery.KEY]
    assert bundle["rows"][0]["route_id"] == rid
    assert bundle["source_ref"] == evidence.task_context["summary_ref"]
    assert bundle["source_field"] == "route_ledger" and bundle["total_matching"] == 1
    discovery.verify(bundle, evidence.task_context, selector)
    assert bundle["rows"][0]["row"]["owned_su"] == 1
    if role == "planner":
        assert out.cards[0].evidence_refs == [citation]
        reviewing = MagicMock()
        reviewing.chat.return_value = reply({"abstain": True, "candidate_decisions": [], "actions": [], "rationale": "Use received history."})
        monkeypatch.setattr(supervisor, "create_client", lambda *a, **kw: reviewing)
        reviewed = supervisor.call_supervisor(evidence, [], [], context_resolver=resolver, shared_context=shared)
        assert reviewed.valid, reviewed.fail_reason
        assert resolver.call_count == 1 and reviewing.chat.call_count == 1
        received = json.loads(next(m["content"] for m in reviewing.chat.call_args.args[0] if m["role"] == "user"))
        assert received[discovery.KEY][0] == bundle
    for name, step in packing.STEPS:
        step(body)
        assert body[discovery.KEY][0] == bundle, name
    assert routes.candidate_history(candidate, evidence.route_ledger)["status"] == "recorded"
    # Newer source cannot replace this exact old snapshot after a restart.
    runtime.project(adapter, replace(evidence, tick_id="new", route_ledger={"status": "unavailable"}))
    archive = Archive(adapter.archive.root)
    adapter.archive = archive
    again, = runtime.resolve_context_refs(adapter, evidence.task_context, [selector])
    assert again == bundle
    corrupted = deepcopy(bundle);corrupted["rows"][0]["row"]["owned_su"] = 99
    with pytest.raises(ValueError):
        discovery.verify(corrupted, evidence.task_context, selector)


def test_family_counts_use_all_routes_before_display_cap(campaign):
    _, evidence, data, _, _ = prepare(campaign)
    before = to_jsonable(evidence)
    body = planner.build_evidence_for_prompt(evidence)
    assert family_accounting(before)["complexa_beam"]["owned_su"] == 35
    assert body["family_route_accounting"]["complexa_beam"]["owned_su"] == 35
    displayed = body.get("route_ledger")
    if displayed and len(displayed["routes"]) < 35:
        assert sum(routes.ledger_row(displayed, rid)["owned_su"] for rid in displayed["routes"]) < 35
    assert to_jsonable(evidence) == before


@pytest.mark.parametrize("value", [None, {}, {"complexa_beam": None}, {"complexa_beam": {"native_gpu_h": None}}])
def test_other_stored_unknown_observations_keep_their_exact_shape(value):
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    evidence = replace(_empty_evidence(), family_route_accounting=value)
    assert to_jsonable(evidence)["family_route_accounting"] == value

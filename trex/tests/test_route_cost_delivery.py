"""The recorded route denominator survives storage, packing and exact lookup."""
from copy import deepcopy
from dataclasses import replace
import json
from unittest.mock import patch

import pytest

from trex import campaign_contract, planner, supervisor
from trex.evidence import route_ledger as routes
from trex.identity import digest
from trex.llm import context_packing as packing
from trex.tests.fixtures.decision_context_self_describing_view import _ledger_campaign
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401


def cost_case():
    """The ledger campaign under the campaign pair in force: its L rows carry that pair's canonical bins."""
    from trex.af2_protocol import selected_observation_profile
    results, spawning, candidates, batches, leases, _ = _ledger_campaign(canonical=selected_observation_profile())
    results = [replace(row, gpu_h=0.5) if row.method_family == "pxdesign" else row
               for row in results]
    before = deepcopy((results, spawning, candidates, batches, leases))
    built = routes.build(results, spawning, candidates, batches, leases)
    assert (results, spawning, candidates, batches, leases) == before
    rid = routes.candidate_route_id(candidates["candidate_px1"])
    return built, rid, candidates


def assert_route_costs(table, rid):
    row = routes.ledger_row(table, rid)
    assert row["owned_su"] == 1
    assert row["native_gpu_h"] == 1.0
    # The new fields carry the actual 2 + 0.5 denominator, not 1 + 0.5.
    assert row["route_gpu_h"] == pytest.approx(2.5)
    assert row["su_per_route_gpu_h"] == pytest.approx(0.4)
    return row


def test_stored_route_uses_the_existing_charged_cost_denominator():
    built, rid, _ = cost_case()
    assert_route_costs(built["route_ledger"], rid)
    family = built["family_route_accounting"]["pxdesign"]
    assert family["native_charged_gpu_h"] == 2.0
    assert family["su_per_route_gpu_h"] == pytest.approx(0.4)
    assert {"route_gpu_h", "su_per_route_gpu_h"}.issubset(routes.COLUMNS)


def test_candidate_history_retains_the_route_cost_without_the_global_top_rows():
    built, rid, candidates = cost_case()
    original = deepcopy(built)
    history = routes.candidate_history(candidates["candidate_px1"], built["route_ledger"])
    assert history["route_id"] == rid and history["status"] == "recorded"
    assert history["row"]["route_gpu_h"] == 2.5
    assert history["row"]["su_per_route_gpu_h"] == pytest.approx(0.4)
    assert built == original


@pytest.mark.parametrize("header", [True, False])
def test_old_column_prefix_is_read_without_inventing_new_costs(header):
    built, rid, candidates = cost_case()
    old = deepcopy(built["route_ledger"])
    cut = old["columns"].index("route_gpu_h")
    old["columns"] = old["columns"][:cut]
    old["routes"] = {key: row[:cut] for key, row in old["routes"].items()}
    if not header:
        old.pop("columns")
    original = deepcopy(old)
    row = routes.ledger_row(old, rid)
    assert row["native_gpu_h"] == 1.0
    assert "route_gpu_h" not in row and "su_per_route_gpu_h" not in row
    history = routes.candidate_history(candidates["candidate_px1"], old)
    if header:
        assert "route_gpu_h" not in history["row"]
    else:
        assert history["status"] == "unavailable" and history["row"] is None
    assert old == original


def test_old_explicit_column_table_has_unknown_omitted_total():
    built, _, _ = cost_case()
    old = deepcopy(built["route_ledger"])
    cut = old["columns"].index("route_gpu_h")
    old["columns"] = old["columns"][:cut]
    old["routes"] = {key: row[:cut] for key, row in old["routes"].items()}
    original = deepcopy(old)
    shown = routes.view(old, 1)
    assert shown["omitted_routes"]["route_gpu_h"] is None
    assert "su_per_route_gpu_h" not in shown["omitted_routes"]
    assert old == original


def test_capped_routes_sum_known_denominators_without_summing_rates():
    built, _, _ = cost_case()
    table = built["route_ledger"]
    # Unknown closed native charge stays unknown, including below the cap.
    shown = routes.view(table, 0)
    assert shown["omitted_routes"]["owned_su"] == 1
    assert shown["omitted_routes"]["route_gpu_h"] is None
    assert "su_per_route_gpu_h" not in shown["omitted_routes"]
    known = deepcopy(table)
    known["routes"] = {rid: row for rid, row in table["routes"].items()
                       if routes.ledger_row(table, rid)["route_gpu_h"] is not None}
    shown = routes.view(known, 0)
    assert shown["omitted_routes"]["route_gpu_h"] == pytest.approx(2.5)
    assert "su_per_route_gpu_h" not in shown["omitted_routes"]


def test_closed_launch_without_any_output_still_has_cost_and_zero_yield():
    _, _, candidates, _, _, _ = _ledger_campaign()
    candidate = candidates["candidate_px1"]
    cid = candidate.candidate_id
    built = routes.build([], {}, {cid: candidate},
                         {cid: {"dispatch_state": "closed", "final_rows": 0}},
                         {cid: {"charged_gpu_h": 2.0}})
    row = routes.ledger_row(built["route_ledger"], routes.candidate_route_id(candidate))
    assert row["launches"]["closed_without_finals"] == 1
    assert row["closed_without_finals_gpu_h"] == 2.0
    assert row["route_gpu_h"] == 2.0 and row["su_per_route_gpu_h"] == 0.0


def test_known_zero_cost_does_not_create_a_finite_rate():
    results, spawning, candidates, batches, leases, _ = _ledger_campaign()
    results = [replace(row, gpu_h=0.0) for row in results]
    leases["candidate_px1"]["charged_gpu_h"] = 0.0
    built = routes.build(results, spawning, candidates, batches, leases)
    row = routes.ledger_row(built["route_ledger"], routes.candidate_route_id(candidates["candidate_px1"]))
    assert row["route_gpu_h"] == 0.0 and row["su_per_route_gpu_h"] is None


@pytest.mark.parametrize("unknown", [None, True, "not-a-cost", float("nan")])
def test_unknown_closed_launch_cost_remains_unknown(unknown):
    results, spawning, candidates, batches, leases, _ = _ledger_campaign()
    leases["candidate_px1"]["charged_gpu_h"] = unknown
    built = routes.build(results, spawning, candidates, batches, leases)
    row = routes.ledger_row(built["route_ledger"], routes.candidate_route_id(candidates["candidate_px1"]))
    assert row["route_gpu_h"] is None and row["su_per_route_gpu_h"] is None
    json.dumps(row, allow_nan=False)


def test_exact_denominator_is_not_rounded_away_from_its_rate():
    results, spawning, candidates, batches, leases, _ = _ledger_campaign()
    leases["candidate_px1"]["charged_gpu_h"] = 2.12345678
    built = routes.build(results, spawning, candidates, batches, leases)
    row = routes.ledger_row(built["route_ledger"], routes.candidate_route_id(candidates["candidate_px1"]))
    assert row["route_gpu_h"] == 2.12345678 + 0.5
    assert row["su_per_route_gpu_h"] == row["owned_su"] / row["route_gpu_h"]


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("stage", ["full", "core", "emergency"])
def test_route_costs_reach_both_role_inputs_after_packing(role, stage, monkeypatch):
    from trex.tests.fixtures import prompt_growth as growth
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    context = growth.build_context(n_rows=100, n_decisions=8, n_cards=4)
    built, rid, _ = cost_case()
    ev = replace(growth.evidence(context), family_route_accounting=built["family_route_accounting"],
                 route_ledger=built["route_ledger"])
    if role == "planner":
        body = json.loads(planner.build_user_prompt(ev, growth.active_cards(2), []))
    else:
        cards, candidates = growth.supervisor_inputs(context, families_per_card=2)
        body = json.loads(supervisor.build_user_prompt(ev, cards, candidates))
    original = deepcopy(body)
    out = deepcopy(body)
    if stage in {"core", "emergency"}:
        from trex.decision_context import core_view
        out["task_context"] = core_view(out["task_context"], supervisor=role == "supervisor")
        packing._core_evidence(out)
        packing._core_minimum(out)
    if stage == "emergency":
        packing._core_emergency(out)
        assert out["task_context"]["presentation"]["emergency"]
    request = packing.pack_request(out, "Fixture system", max_bytes=270000, role=role)
    displayed = json.loads(request["validation_payload"])
    assert_route_costs(displayed["evidence"]["route_ledger"], rid)
    assert body == original


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_full_summary_lookup_preserves_exact_route_costs_and_source_hash(role):
    built, rid, _ = cost_case()
    source = {"route_ledger": built["route_ledger"]}
    ref = {"archive_id": "10000000-0000-0000-0000-000000000001", "kind": "evidence",
           "local_id": "tick-7", "row_sha256": digest(source)}
    body = {"task_context": {"profile": "structural_campaign", "snapshot_id": digest("snapshot"),
                            "detail_refs": [ref]}, "context_expansions": [{"ref": ref, "row": source}]}
    original = deepcopy(body)
    request = packing.pack_request(body, "Fixture system", max_bytes=270000, role=role)
    shown = json.loads(request["validation_payload"])["context_expansions"][0]
    assert shown["ref"] == ref and digest(shown["row"]) == ref["row_sha256"]
    assert_route_costs(shown["row"]["route_ledger"], rid)
    assert body == original


def test_finite_component_cost_overflow_is_unknown_in_route_and_family():
    from trex.tests.fixtures.operator_free_route_identity import candidate, result
    gen = candidate()
    records = [result("design", cost=1e308),
               result("evaluation", "structure_refilter", 1e308, source="design", su="one")]
    original = deepcopy(records)
    built = routes.build(records, {"design": gen}, {gen.candidate_id: gen}, {})
    row = routes.ledger_row(built["route_ledger"], routes.candidate_route_id(gen))
    family = built["family_route_accounting"][gen.method_family]
    assert row["native_gpu_h"] == row["canonical_evaluation_gpu_h"] == 1e308
    assert row["route_gpu_h"] is None and row["su_per_route_gpu_h"] is None
    assert family["su_per_route_gpu_h"] is None
    assert records == original
    json.dumps(built, allow_nan=False)
    # The additive helper also serves omitted integer counts; keep their type.
    assert type(routes._sum_cost([1, 2])) is int

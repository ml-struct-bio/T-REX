"""Frozen diagnostics reach both roles through real projection/packing; synthetic worker receipts.

Run imports/tests only in CPU Slurm. No provider, native tool or throughput claim.
"""
from copy import deepcopy
from dataclasses import replace
import json
import socket
import time

import pytest

from trex import campaign_contract, live_tick, planner, supervisor
from trex.archive import Archive
from trex.decision_context import core_view
from trex.evidence import refinement_cost as rc
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import refreshed_context
from trex.execution_diagnostics import failure_summary
from trex.execution.tranche_controller import TrancheController
from trex.identity import RecordRef, digest
from trex.llm import context_packing as packing
from trex.schemas import EvidenceSummary, PlannerOutput, ResultRecord, SupervisorOutput, to_jsonable
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401
from trex.tests.fixtures.refinement_cost_evidence import _caps, _launch
from trex.tests.fixtures.route_snapshot_consistency import _capture, _config
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Runtime delivery probes must not call the network")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)


@pytest.fixture
def delivery(campaign, target_campaign, tmp_path, monkeypatch):
    adapter, evidence = campaign
    target_campaign(adapter.target.target_id)
    monkeypatch.setenv("TREX_COMPLEXA_MCTS_DEFAULT", "paper_app_i4_v1")
    monkeypatch.setenv("TREX_COMPLEXA_REWARD_CONTRACT", "confidence_reward")
    monkeypatch.delenv("TREX_COMPLEXA_MAX_BATCH_SIZE", raising=False)
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)
    adapter.config["campaign"]["context_profile"] = "shared_evidence"
    caps = _caps()
    for family, entry in caps.items():
        model = rc.static_model(family)
        if model is not None:
            entry["refinement_cost_model"] = model
    monkeypatch.setattr(runtime, "capabilities", lambda adapter: deepcopy(caps))
    records = [_launch(tmp_path / "worker_receipts", "measured-beam", "complexa_beam",
                       config={"refinement_algorithm": "sequence_hallucination"},
                       gpu_h=16 * 300 / 3600, refined=[100.] * 16)]
    for row in records:
        adapter.archive.append(row)
    results = list(adapter.archive.iter_records(ResultRecord))
    prepared = runtime.project_evidence(adapter, replace(evidence, task_context={}),
                                        slots=2, classified_results=results)
    return adapter, prepared, caps, records, results


def diagnostics(evidence):
    raw = to_jsonable(evidence)
    assert "complexa_refinement_cost" not in raw, "new evidence still writes the retired top-level owner"
    health = raw["execution_realization"]["by_family"]
    out = {}
    for family in rc.FINAL_COUNT_FACTORS:
        assert family in health, f"enabled {family} has no health entry before it emits results"
        assert "runtime_diagnostics" in health[family], f"{family} diagnostics were stored outside execution_realization.by_family"
        out[family] = health[family]["runtime_diagnostics"]
    return out


def assert_measurements(evidence, caps, records):
    shown = diagnostics(evidence)
    expected = rc.build(caps, records)
    for family, entry in shown.items():
        for key, value in expected["families"][family].items():
            assert entry[key] == value, (family, key)
        for key in ("meaning", "reference_applicability", "refinement_reference_s_per_final"):
            assert entry[key] == expected[key], (family, key)
    beam = shown["complexa_beam"]
    assert beam["search_s_per_final"] == {"median": 200., "n": 1 if len(records) == 1 else 2}
    assert beam["initial_defaults"]["refinement_basis"] == "campaign"
    assert shown["complexa_best_of_n"]["refinement_s_per_final"][0]["pooled"] is True
    assert shown["complexa_fk_steering"]["search_s_per_final"] == {"median": None, "n": 0}
    assert shown["complexa_mcts"]["receipt_launch_s_per_final"]["n"] == 2
    assert shown["complexa_mcts"]["initial_defaults"]["refinement_greedy"]["greedy_percentage"] == 5
    return shown


def _source(adapter, context):
    ref = context["summary_ref"]
    return {"ref": ref, "row": runtime.load_snapshot(adapter, context["snapshot_id"]).resolve(RecordRef(**ref))}


def assert_view(evidence_body, evidence, expected):
    """execution_realization is report-only: the role sees each family's lease floor in the failure
    summary; the frozen summary row keeps every runtime diagnostic."""
    assert "execution_realization" not in evidence_body
    assert "complexa_refinement_cost" not in evidence_body
    summary = evidence_body["execution_failure_summary"]
    assert summary == failure_summary(to_jsonable(evidence)["execution_realization"])
    floors = 0
    for family, entry in expected.items():
        defaults = entry.get("initial_defaults") or {}
        if defaults.get("lease_floor_gpu_h") is not None:
            floors += 1
            assert summary["families"][family]["lease_floor_gpu_h"] == [
                defaults["lease_floor_gpu_h"], defaults.get("lease_floor_gpu_h_if_refined")], family
    assert floors


def assert_source(adapter, evidence):
    expanded = _source(adapter, evidence.task_context)
    assert digest(expanded["row"]) == expanded["ref"]["row_sha256"]
    assert "complexa_refinement_cost" not in expanded["row"]
    assert expanded["row"]["execution_realization"]["by_family"] == to_jsonable(evidence)["execution_realization"]["by_family"]
    return expanded


@pytest.mark.parametrize("reopen", [False, True], ids=["initial", "reopened"])
def test_actual_initial_live_tick_both_roles_share_exact_frozen_diagnostics(delivery, monkeypatch, reopen):
    adapter, evidence, caps, records, _ = delivery
    if reopen:
        path = adapter.archive.root / "tranche_controller_config.json"
        original_config = path.read_bytes()
        adapter = TrancheController(Archive(adapter.archive.root), target=adapter.target,
            target_pdb=adapter.target_pdb, config=json.loads(original_config))
        assert path.read_bytes() == original_config
    before = {p.name: p.read_bytes() for p in (adapter.archive.root / "evidence_snapshots").glob("*.json")}
    seen = []
    def planner_answer(evidence, **kwargs):
        seen.append(_capture("planner", adapter, evidence, kwargs))
        return PlannerOutput(True, True,  None, [], "Keep the existing budget.", "{}",
                             {"resolved_model_status": "verified"})
    def supervisor_answer(evidence, hypotheses, candidates, **kwargs):
        seen.append(_capture("supervisor", adapter, evidence, kwargs, hypotheses, candidates))
        return SupervisorOutput(True, True,  None, {}, [], "Keep the existing budget.", "{}",
                                {"resolved_model_status": "verified"}, [])
    monkeypatch.setattr(live_tick, "call_planner", planner_answer)
    monkeypatch.setattr(live_tick, "call_supervisor", supervisor_answer)
    live_tick.run_live_tick(adapter.archive, adapter.target, tick_id="runtime-delivery-live", tick_id_int=2,
        elapsed_wall_h=.01, remaining_wall_h=1., available_slots_override=1, cfg=_config())
    assert [item["role"] for item in seen] == ["planner", "supervisor"]
    for item in seen:
        expected = assert_measurements(item["evidence"], caps, records)
        assert expected["complexa_beam"]["refinement_s_per_final"][0]["median"] == 100.
        assert item["source"]["execution_realization"]["by_family"] == to_jsonable(item["evidence"])["execution_realization"]["by_family"]
        assert "complexa_refinement_cost" not in item["source"]
        assert_view(item["body"]["evidence"], item["evidence"], expected)
    archived = list(adapter.archive.iter_records(EvidenceSummary))[-1]
    assert diagnostics(archived) == diagnostics(seen[-1]["evidence"])
    assert {name: (adapter.archive.root / "evidence_snapshots" / name).read_bytes() for name in before} == before


def test_refresh_rebuilds_new_measurements_and_preserves_old_source(delivery, tmp_path):
    adapter, evidence, caps, records, results = delivery
    old = assert_source(adapter, evidence)
    old_diagnostics = deepcopy(diagnostics(evidence))
    more = _launch(tmp_path / "new_receipts", "second-measured-beam", "complexa_beam",
        config={"refinement_algorithm": "sequence_hallucination"},
        gpu_h=16 * 500 / 3600, refined=[300.] * 16)
    adapter.archive.append(more)
    fresh = refreshed_context(adapter, evidence, classified_results=results)
    expected = assert_measurements(fresh, caps, [*records, more])
    assert expected["complexa_beam"]["refinement_s_per_final"][0]["median"] == 200.
    assert fresh.task_context["snapshot_id"] != evidence.task_context["snapshot_id"]
    assert_source(adapter, fresh)
    assert _source(adapter, evidence.task_context) == old
    assert diagnostics(evidence) == old_diagnostics


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_both_roles_keep_all_diagnostic_facts_through_every_packing_tier(delivery, role):
    adapter, evidence, caps, records, _ = delivery
    expected = assert_measurements(evidence, caps, records)
    module = planner if role == "planner" else supervisor
    body = json.loads(module.build_user_prompt(evidence, [], []))
    original = deepcopy(body)
    def check():
        assert_view(body["evidence"], evidence, expected)
    check()
    assert "method_health" not in body["evidence"]
    check()
    body["task_context"] = core_view(body["task_context"], supervisor=role == "supervisor")
    for stage in (packing._core_evidence, packing._core_minimum, packing._core_emergency):
        stage(body)
        check()
    assert body["task_context"]["presentation"]["emergency"]
    packed = packing.pack_request(original, campaign_contract.system_prompt(role), role=role, max_bytes=270000)
    assert packed["receipt"]["request_bytes"] <= 270000
    assert packed["evidence_exposure"]["inventory_valid"]
    assert_view(json.loads(packed["validation_payload"])["evidence"], evidence, expected)
    assert_source(adapter, evidence)


def test_running_global_count_and_shown_coverage_survive_family_split(delivery, tmp_path):
    adapter, evidence, _, _, results = delivery
    now = time.time()
    launches, records = [], []
    for i in range(10):
        family = "complexa_beam" if i % 2 == 0 else "complexa_mcts"
        cid = f"running-{i}"
        launches.append({"candidate_id": cid, "native_cap_gpu_h": .1,
                         "lease_expires_at": now + 3600 + i})
        records.append(_launch(tmp_path / "running_receipts", cid, family,
            config={"refinement_algorithm": "sequence_hallucination", "greedy_percentage": 5},
            gpu_h=0., rc_code=None, enabled=True, started=now - 1))
    adapter.ledger.reserve_wave(request_id="runtime-running-probe", launches=launches,
        families={record.candidate_id: record.method_family for record in records})
    for record in records:
        adapter.ledger.dispatch_generation(record.candidate_id, token="probe-" + record.candidate_id)
        adapter.archive.append(record)
    fresh = refreshed_context(adapter, evidence, classified_results=results)
    shown = diagnostics(fresh)
    all_running = []
    for family, entry in shown.items():
        assert entry["running_refinement_launches_global_total"] == 10
        assert entry["running_refinement_launches_global_shown"] == 8
        rows = entry.get("running_refinement_launches", [])
        assert all(row["family"] == family for row in rows)
        assert all(row["est_basis"] in {"campaign", "campaign_pooled", "reference"} for row in rows)
        all_running.extend(rows)
    assert len(all_running) == 8
    assert len({row["candidate_id"] for row in all_running}) == 8
    assert_source(adapter, fresh)


def test_failed_refresh_replaces_stale_measurements_with_explicit_unavailability(delivery, monkeypatch):
    adapter, evidence, _, _, results = delivery
    before = deepcopy(diagnostics(evidence))
    def failed(*args, **kwargs):
        raise RuntimeError("probe current runtime receipts unavailable")
    monkeypatch.setattr(rc, "build", failed)
    fresh = refreshed_context(adapter, evidence, classified_results=results)
    for family, entry in diagnostics(fresh).items():
        assert entry["status"] == "unavailable"
        assert "probe current runtime receipts unavailable" in entry["reason"]
        assert "refinement_s_per_final" not in entry
    assert diagnostics(evidence) == before
    assert_source(adapter, fresh)

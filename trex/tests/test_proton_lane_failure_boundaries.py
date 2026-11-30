"""Proton lane failure boundaries: optional-lane drift, stale plans, budgets, indexing, preparation.

Synthetic fixtures only: no GPU, no Proton/AF2 inference, no LLM. The Stage A
preparation tests run the real controller-side service and wrapper processes
against a fake Proton interpreter that writes runner-shaped receipts.
"""
from trex.decision_rule_profiles import a5x_decision_rules
import copy
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.af2_observation import file_sha256
from trex.archive import Archive
from trex.execution.tranche_controller import TrancheController
from trex.identity import RecordRef, digest
from trex.output_identity import chain_sequences
from trex.proton import cache, preparation
from trex.proton import registry as reg
from trex.proton.contracts import arm_key, paired_arms
from trex.proton.profiles import FROZEN_SHA256
from trex.schemas import ResultRecord, TargetConstraint
from trex.tests.fixtures.proton_auto_admission import (PH_P1, STRICT, Roots, add_design, admitted, complete_L,
                                                   prepared, review)
from trex.tests.fixtures.proton_multichain import write_complex

from trex.tests.fixtures.proton_lane_failure_boundaries import (  # noqa: F401
    PROTON,
    build_trimer,
    admit_parents,
    proton_python,
    FAKE_RUNNER,
    lane_available,
    production_config,
    registered_plan,
)


# Blinding and the tau calibration panel are off unless the campaign enables them.
CALIBRATED = {"prospective_tau_blinding": True, "tau_calibration": {"enabled": True}}


@pytest.fixture(autouse=True)
def _fresh_cache():
    cache.clear()
    preparation._PROCS.clear()
    yield
    for proc in list(preparation._PROCS.values()):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    preparation._PROCS.clear()


def run_until_settled(controller, job_id, *, timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        result = preparation.service(controller)
        state = json.loads((preparation._jobs_root(controller) / job_id / "state.json").read_text())
        if state["status"] == "settled":
            assert result["status"] == "settled" and job_id in result["job_ids"]  # one step per pass
            return state, result
        time.sleep(.2)
    raise AssertionError("preparation job did not settle")


# ---------------------------------------------------------------------------
# Optional-lane drift never blocks core start/resume
# ---------------------------------------------------------------------------

from trex.tests.fixtures.tranche_controller import bridge  # noqa: E402,F401


def test_proton_drift_does_not_block_production_start_and_records_reason(bridge, tmp_path, monkeypatch):
    from trex.execution import campaign_runtime, tranche_controller
    adapter, _, _ = bridge
    config = production_config(adapter, tmp_path, monkeypatch)
    drift = {"executable": False, "availability": "unavailable",
             "unavailable_reason": "qualification_or_runtime_drift: Runtime file changed"}
    monkeypatch.setattr(campaign_runtime, "capabilities",
                        lambda a: {"fixture": {"executable": True}, PROTON: dict(drift)})
    started = tranche_controller.TrancheController(Archive(tmp_path / "prod"), target=adapter.target,
                                                   target_pdb=adapter.target_pdb, config=config)
    assert started.optional_lanes[PROTON]["unavailable_reason"].startswith("qualification_or_runtime_drift")
    assert not started.optional_lanes[PROTON]["executable"]
    # Core drift still fails closed; a pH lane alone is not a core campaign.
    monkeypatch.setattr(campaign_runtime, "capabilities",
                        lambda a: {"fixture": {"executable": False}, PROTON: dict(drift)})
    with pytest.raises(ValueError, match="non-executable core method"):
        tranche_controller.TrancheController(Archive(tmp_path / "prod2"), target=adapter.target,
                                             target_pdb=adapter.target_pdb, config=config)
    monkeypatch.setattr(campaign_runtime, "capabilities", lambda a: {PROTON: {"executable": True}})
    with pytest.raises(ValueError, match="non-executable core method"):
        tranche_controller.TrancheController(Archive(tmp_path / "prod3"), target=adapter.target,
                                             target_pdb=adapter.target_pdb, config=config)


# ---------------------------------------------------------------------------
# Stale plans, explicit retirement, caps over non-retired plans
# ---------------------------------------------------------------------------

def test_stale_plan_is_unavailable_never_executable_and_retired_explicitly(tmp_path, monkeypatch):
    controller, parent, plan = registered_plan(tmp_path, monkeypatch)
    gid = plan["center_plan_id"]
    assert plan["adapter_source_hashes"] == reg.current_source_hashes()
    assert [p["center_plan_id"] for p in reg.registry_view(controller)["plans"]] == [gid]
    monkeypatch.setattr(reg, "current_source_hashes", lambda: {"runner.py": digest("edited")})
    view = reg.registry_view(controller)
    assert not view["plans"] and view["unavailable"][0]["stale"] is True
    candidate = SimpleNamespace(config_delta={"center_plan_id": gid, "max_outputs": 8},
                                parent_result_id=parent["local_ref"]["local_id"], intent_contract={})
    with pytest.raises(reg.PlanStale):
        reg.execution_contract(controller, candidate)  # refused before any reservation/dispatch
    # Evidence of executed groups is not hidden by staleness.
    reg.load_plan(controller, gid, execution=False)
    # Source staleness blocks execution, while a fresh plan may register independently.
    assert reg.register_plan(controller, parent_id=parent["registration_id"], family="H",
                             prepared_root=prepared_again(controller, parent, tmp_path, "H", "rev2a"))
    [retired] = reg.retire_unusable_plans(controller)
    assert retired["reason"] == "adapter_source_changed" and retired["center_plan_id"] == gid
    assert reg.retire_plan(controller, gid, reason="operator", detail="again") == retired  # immutable, idempotent
    view = reg.registry_view(controller)
    assert view["retired"][0]["center_plan_id"] == gid and not view["unavailable"]
    with pytest.raises(ValueError, match="retired"):
        reg.load_plan(controller, gid)
    # Re-preparation under the current source registers a new plan identity.
    new = reg.register_plan(controller, parent_id=parent["registration_id"], family="H",
                            prepared_root=prepared_again(controller, parent, tmp_path, "H", "rev2b"))
    assert new["center_plan_id"] != gid and new["source_revision"] == digest({"runner.py": digest("edited")})


def prepared_again(controller, parent, tmp_path, family, tag):
    """Preparation under the (patched) current source: a new encoded context identity."""
    root = prepared(controller, parent, tmp_path / tag, family)
    context = json.loads((root / "context.json").read_text())
    context.update(encoded_context_id=digest(["ctx", tag]), adapter_source_hashes=reg.current_source_hashes())
    (root / "context.json").write_text(json.dumps(context))
    plan = json.loads((root / family / "center_plan.json").read_text())
    plan.pop("comparison_group_id")
    plan["context_hash"] = context["encoded_context_id"]
    plan["comparison_group_id"] = digest(plan)
    (root / family / "center_plan.json").write_text(json.dumps(plan))
    diagnostics = json.loads((root / family / "normalization_diagnostics.json").read_text())
    diagnostics["comparison_group_id"] = plan["comparison_group_id"]
    (root / family / "normalization_diagnostics.json").write_text(json.dumps(diagnostics))
    return root


def test_historical_reserved_paired_plan_is_never_retired(tmp_path, monkeypatch):
    controller, parent, plan = registered_plan(tmp_path, monkeypatch)
    candidate = SimpleNamespace(config_delta={"center_plan_id": plan["center_plan_id"], "max_outputs": 8},
                                parent_result_id=parent["local_ref"]["local_id"], intent_contract={})
    candidate.intent_contract = {"proton_execution": reg.execution_contract(controller, candidate)}
    contract = {'comparison_group_id':plan['center_plan_id'],
        'design_keys':[arm_key(plan['center_plan_id'],a) for a in paired_arms()], 'cpu_cap_core_h':.04,
        'stage':'A','family':'H','origin_parent_key':parent['origin_parent_key']}
    controller.ledger.reserve_wave(request_id="paired", launches=[{"candidate_id": "ph", "native_cap_gpu_h": .01,
        "lease_expires_at": time.time() + 600, "paired_contract": contract}])
    with pytest.raises(ValueError, match="reserved paired plan cannot be retired"):
        reg.retire_plan(controller, plan["center_plan_id"], reason="operator", detail="x")
    monkeypatch.setattr(reg, "current_source_hashes", lambda: {"runner.py": digest("edited")})
    assert reg.retire_unusable_plans(controller) == []
    view = reg.registry_view(controller)
    assert view["unavailable"][0]["reservation_status"] == "already_reserved"


def test_geometry_and_qualification_do_not_retire_current_plans(tmp_path, monkeypatch):
    controller, parent, plan = registered_plan(tmp_path, monkeypatch)
    gid = plan["center_plan_id"]
    # PH-P1 qualification is not a campaign input requirement.
    controller.config["proton"]["ph_p1_qualification"] = {"path": str(tmp_path / "absent.json"),
                                                         "sha256": digest("absent")}
    assert reg.load_plan(controller, gid)
    assert reg.retire_unusable_plans(controller) == []
    controller.config["proton"].pop("ph_p1_qualification")
    # Geometry evidence also cannot retire an executable plan.
    review(controller, tmp_path, parent["frozen_parent"]["sha256"], "blocked", name="later_block")
    assert reg.retire_unusable_plans(controller) == []
    assert reg.load_plan(controller,gid)


def test_legacy_registration_reads_source_hashes_from_bound_context(tmp_path, monkeypatch):
    controller, parent, plan = registered_plan(tmp_path, monkeypatch)
    path = controller.archive.root / "proton_registry" / "plans" / f"{plan['center_plan_id']}.json"
    legacy = {k: v for k, v in json.loads(path.read_text()).items()
              if k not in {"adapter_source_hashes", "source_revision", "preparation_context"}}
    path.write_text(json.dumps(legacy))
    reg.load_plan(controller, plan["center_plan_id"])  # hashes from the preparation context.json
    context = Path(legacy["preparation_result"]).parent / "context.json"
    context.write_text(json.dumps({**json.loads(context.read_text()), "encoded_context_id": digest("other")}))
    with pytest.raises(reg.PlanStale, match="unverifiable"):
        reg.load_plan(controller, plan["center_plan_id"])


# ---------------------------------------------------------------------------
# Pilot budget status and committed ledger blocks
# ---------------------------------------------------------------------------

def test_unassessed_supply_is_unknown_not_no_eligible_parent(tmp_path, monkeypatch):
    from trex.execution.campaign_runtime import _pilot_budget
    controller, _, _ = build_trimer(tmp_path, monkeypatch)
    controller.config["proton"]["pilot_block_caps"] = {"native_gpu_h": .01, "native_cpu_core_h": .04}
    state = controller.ledger.read()
    failed = {"supply": None, "reasons": ["parent_admission: ValueError: corrupt"]}
    out = _pilot_budget(controller, state, failed)
    assert out["status"] == "historical_pilot" and out["ph_limits"] == state["ph_limits"]
    measured = {"supply": {"PH_admissible_parents": {"value": 0, "status": "measured"}},
                "admission_receipt": {"entries": []}, "reasons": []}
    assert _pilot_budget(controller, state, measured)["status"] == "historical_pilot"


def reserve_stage_a(ledger, pairs, name):
    launches = []
    for parent, family in pairs:
        group = digest([name, parent, family])
        launches.append({"candidate_id": f"{name}_{parent}_{family}", "native_cap_gpu_h": .001,
                         "lease_expires_at": time.time() + 600,
                         "paired_contract": {"comparison_group_id": group,
                                             "design_keys": [arm_key(group, a) for a in paired_arms()],
                                             "cpu_cap_core_h": .004, "stage": "A", "family": family,
                                             "origin_parent_key": parent}})
    ledger.reserve_wave(request_id=name, launches=launches)


def test_pilot_receipt_subtracts_stage_A_blocks_already_in_ledger(tmp_path):
    from trex.proton.budget import pilot_level_budget_receipt
    from trex.tests.fixtures.proton_admission import ph_ledger
    ledger = ph_ledger(tmp_path)  # pH 1 GPU-h, L .01 GPU-h, 2 attempts -> .161 GPU-h per block
    reserve_stage_a(ledger, [("p0", "H"), ("p0", "D"), ("p0", "E"), ("p1", "H")], "wave")
    state = ledger.read()
    kw = dict(native_gpu_cap_h_per_block=.001, native_cpu_cap_core_h_per_block=.004)
    one = pilot_level_budget_receipt(state, parents=1, parent_keys=["p0"], **kw)
    assert one["existing_stage_A_blocks_in_ledger"] == 4 and one["new_blocks_to_reserve"] == 0
    assert one["pilot_status"] == "no_new_stage_A_blocks" and one["blocks_reduced_by"] == 0
    # p1 needs only its two missing families; committed blocks are not re-planned.
    two = pilot_level_budget_receipt(state, parents=2, parent_keys=["p0", "p1"], **kw)
    assert two["new_blocks_to_reserve"] == 2 and two["planned_blocks"] == 6
    assert two["admissible_blocks"] == 2 and two["pilot_status"] == "fits" and two["admission_possible"]
    count_only = pilot_level_budget_receipt(state, parents=2, **kw)
    assert count_only["new_blocks_to_reserve"] == 2 and count_only["admission_possible"]
    # 4 committed blocks use .644 of 1 GPU-h: of 5 new blocks only 2 more fit (whole blocks).
    three = pilot_level_budget_receipt(state, parents=3, parent_keys=["p0", "p1", "p2"], **kw)
    assert three["new_blocks_to_reserve"] == 5 and three["admissible_blocks"] == 2
    assert three["pilot_status"] == "reduced_whole_blocks" and three["arms_dropped"] == 0


# ---------------------------------------------------------------------------
# One index per projection, nothing heavy under the ledger flock
# ---------------------------------------------------------------------------

def test_projection_builds_one_result_index_and_reservation_rescans_nothing(tmp_path, monkeypatch):
    from trex.execution import campaign_runtime
    controller, parent, plan = registered_plan(tmp_path, monkeypatch)
    monkeypatch.setattr(campaign_runtime, "_root_map", lambda adapter: (None, "fixture"))
    calls = []
    original = controller.archive.iter_records

    def counting(cls):
        if cls is ResultRecord:
            calls.append(cls)
        return original(cls)
    monkeypatch.setattr(controller.archive, "iter_records", counting)
    cache.clear()
    lane = campaign_runtime.proton_lane(controller, controller.ledger.read())
    assert lane["plans"] and len(calls) == 1
    campaign_runtime.proton_lane(controller, controller.ledger.read())
    assert len(calls) == 1  # same archive revision: the index is reused
    candidate = SimpleNamespace(config_delta={"center_plan_id": plan["center_plan_id"], "max_outputs": 1},
                                parent_result_id=parent["local_ref"]["local_id"],
                                intent_contract={"proton_execution": lane["plans"][0]["proton_execution"]})
    hashed = []
    monkeypatch.setattr(cache, "file_sha256", lambda path: hashed.append(path) or file_sha256(path))
    # A worker appends an unrelated row between the projection and the transaction.
    controller.archive.append(ResultRecord("unrelated", [], "trimer_fixture", "complexa_beam",  {},
                                            0., "ok", {}, {}))
    from trex.identity import exclusive_lock
    with exclusive_lock(controller.ledger.lock):  # as inside a reservation transaction
        assert reg.execution_contract(controller, candidate) == candidate.intent_contract['proton_execution']
    assert len(calls) == 1 and hashed == []  # no rescan, no rehash under the flock
    campaign_runtime.proton_lane(controller, controller.ledger.read())
    assert len(calls) == 2  # the next projection indexes the grown archive once


def test_file_identity_cache_detects_rewrites_and_observation_inputs(tmp_path, monkeypatch):
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps({"a": 1}))
    sha = cache.sha256(path)
    stat = path.stat()
    # This fixture tests a changed ctime signature, not an unchanged-signature
    # overwrite. Node-local filesystems can coalesce two sub-jiffy writes.
    time.sleep(.02)
    path.write_text(json.dumps({"a": 2}))  # same size
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))  # mtime restored; ctime still moves
    assert path.stat().st_ctime_ns != stat.st_ctime_ns
    assert cache.sha256(path) != sha and cache.sha256(path) == file_sha256(path)
    with pytest.raises(ValueError, match="changed"):
        cache.checked_json(path, sha)
    from trex import af2_observation
    seen = []
    monkeypatch.setattr(af2_observation, "verify_observation", lambda report, d: seen.append(1) or {"plddt": .9})
    confidence = tmp_path / "confidence.npz"
    confidence.write_bytes(b"a")
    report = tmp_path / "af2.json"
    report.write_text(json.dumps({"metric_audit": {"confidence_file": "confidence.npz"}}))
    cache.verified_observation(report, file_sha256(report))
    cache.verified_observation(report, file_sha256(report))
    assert len(seen) == 1
    confidence.write_bytes(b"bb")
    cache.verified_observation(report)
    assert len(seen) == 2


# ---------------------------------------------------------------------------
# Controller-dispatched, charged Stage A preparation
# ---------------------------------------------------------------------------

def test_requires_runtime_inputs_and_hook_only_for_adaptive_campaigns(tmp_path, monkeypatch):
    controller, target, binder = build_trimer(tmp_path, monkeypatch)
    assert preparation.settings(controller.config)["enabled"] is False
    assert "center_preparation" in preparation.settings(controller.config)["reason"]
    assert "proton_preparation" not in controller.maintain()  # fixed qualification: no hook
    controller.adaptive = True
    assert controller.maintain()["proton_preparation"]["status"] == "disabled"
    assert not preparation._jobs_root(controller).exists()
    controller.config["proton"]["auto_prepare_stage_a"] = "yes"
    assert preparation.settings(controller.config)["reason"].startswith("invalid_config")
    controller.config["proton"]["auto_prepare_stage_a"] = True
    assert "center_preparation" in preparation.settings(controller.config)["reason"]


def test_admitted_parent_becomes_llm_selectable_plans_with_unique_charges(tmp_path, monkeypatch):
    controller, target, binder = build_trimer(tmp_path, monkeypatch, total=100., ph_gpu=10.)
    entries = admit_parents(controller, target, binder, tmp_path, ["d0", "d1"])
    assert len(entries) == 2
    proton_python(controller, tmp_path)
    lane_available(monkeypatch)
    first = preparation.service(controller)
    assert first["status"] == "launched" and first["families"] == ["H", "D", "E", "H+D", "H+E", "D+E"] and first["attempt"] == 1
    state = controller.ledger.read()
    item = state["ph_auxiliary_costs"][f"center_preparation:{first['job_id']}"]
    # CPU-only preparation outside the worker pool reserves CPU core-h, 0 worker GPU-h.
    assert item["status"] == "reserved" and item["gpu_h"] == 0. and item["cpu_core_h"] == pytest.approx(90 * 2 / 3600)
    assert item["basis"] == preparation.CPU_OUTSIDE_WORKER_POOL
    assert controller.ledger.summary()["ph_spent_plus_committed"]["cpu_core_h"] >= item["cpu_core_h"]
    assert preparation.service(controller)["status"] in {"job_running", "launched"}  # one job at a time
    job_state, _ = run_until_settled(controller, first["job_id"])
    assert job_state["outcome"]["class"] == "prepared"
    assert [r["family"] for r in job_state["outcome"]["registered"]] == ["H", "D", "E", "H+D", "H+E", "D+E"]
    charged = controller.ledger.read()["ph_auxiliary_costs"][f"center_preparation:{first['job_id']}"]
    assert charged["status"] == "charged" and charged["gpu_h"] == 0. and 0 < charged["cpu_core_h"] < item["cpu_core_h"]
    assert controller.ledger.read()["spent_gpu_h"] == state["spent_gpu_h"]  # never in the SU/GPU-h denominator
    plans = reg.registry_view(controller)["plans"]
    assert {p["family"] for p in plans} == {"H", "D", "E", "H+D", "H+E", "D+E"}
    assert all(p["reservation_status"] == "available" for p in plans)  # the LLM chooses the block
    assert not controller.ledger.read()["batches"].keys() - {"cand_d0", "cand_d1"}  # nothing launched
    # Second parent: a distinct charge ID in the same archive (no replay collision).
    second = preparation.service(controller)
    assert second["status"] == "launched" and second["parent_key"] != first["parent_key"]
    run_until_settled(controller, second["job_id"])
    costs = controller.ledger.read()["ph_auxiliary_costs"]
    assert len([k for k in costs if k.startswith("center_preparation:")]) == 2
    assert len(reg.registry_view(controller)["plans"]) == 12
    # Settled and idempotent: further passes neither charge nor launch again.
    before = controller.ledger.read()
    assert preparation.service(controller)["status"] == "idle"
    assert controller.ledger.read()["ph_auxiliary_costs"] == before["ph_auxiliary_costs"]
    # The capability snapshot offers exactly these center plans.
    from trex.execution import campaign_runtime
    monkeypatch.setattr(campaign_runtime, "_root_map", lambda adapter: (None, "fixture"))
    lane = campaign_runtime.proton_lane(controller, controller.ledger.read())
    assert len(lane["plans"]) == 12 and lane["stage_A_preparation"]["jobs_total"] == 2


def test_lane_unavailable_or_budget_short_means_no_preparation(tmp_path, monkeypatch):
    controller, target, binder = build_trimer(tmp_path, monkeypatch)
    admit_parents(controller, target, binder, tmp_path, ["d0", "d1"])
    proton_python(controller, tmp_path)
    blocked = preparation.service(controller)  # real capability check: no receipt/plugin
    # The structural campaign discovers no Proton provider here, so the lane is unavailable
    # (MethodAllowlistError) and nothing is prepared.
    assert blocked["status"] == "blocked" and blocked["blocked_reason"].startswith("lane_unavailable: MethodAllowlistError")
    assert "ph_auxiliary_costs" not in controller.ledger.read()
    lane_available(monkeypatch)
    first = preparation.service(controller)
    run_until_settled(controller, first["job_id"])
    # Preparation reserves only its actual CPU work. The native designs and
    # their evaluations are selected and reserved separately after preparation.
    second = preparation.service(controller)
    assert second["status"] == "launched"
    run_until_settled(controller, second["job_id"])
    assert len([k for k in controller.ledger.read()["ph_auxiliary_costs"]]) == 2
    controller.ledger.release_ph_reservation(request_id="op", reason="operator", evidence_sha256=digest("op"))
    assert preparation.service(controller)["blocked_reason"].startswith("pH_reservation_returned")


def test_terminal_family_failure_registers_the_rest_and_never_retries(tmp_path, monkeypatch):
    controller, target, binder = build_trimer(tmp_path, monkeypatch)
    admit_parents(controller, target, binder, tmp_path, ["d0"])
    proton_python(controller, tmp_path, behavior={"mode": "ok", "fail": ["E"]})
    lane_available(monkeypatch)
    first = preparation.service(controller)
    job_state, _ = run_until_settled(controller, first["job_id"])
    assert job_state["outcome"]["class"] == "partial"
    assert [r["family"] for r in job_state["outcome"]["registered"]] == ["H", "D", "H+D", "H+E", "D+E"]
    assert job_state["outcome"]["terminal_failures_keyed"][0]["family"] == "E"
    assert preparation.service(controller)["status"] == "idle"


def test_transient_failure_can_recover_after_two_attempts(tmp_path, monkeypatch):
    controller, target, binder = build_trimer(tmp_path, monkeypatch)
    admit_parents(controller, target, binder, tmp_path, ["d0"])
    python = proton_python(controller, tmp_path, behavior={"mode": "crash"})
    lane_available(monkeypatch)
    first = preparation.service(controller)
    state, _ = run_until_settled(controller, first["job_id"])
    assert state["outcome"]["transient"] and state["charged"]["measurement"] == "wrapper_measured_runner_wall_interval"
    second = preparation.service(controller)
    assert second["status"] == "launched" and second["attempt"] == 2 and second["job_id"] != first["job_id"]
    run_until_settled(controller, second["job_id"])
    (python.parent/'behavior.json').write_text(json.dumps({'mode':'ok'}))
    third = preparation.service(controller)
    assert third['status'] == 'launched' and third['attempt'] == 3
    state, _ = run_until_settled(controller, third['job_id'])
    assert state['outcome']['class'] == 'prepared'


def test_restart_recovers_a_vanished_wrapper_without_double_charge(tmp_path, monkeypatch):
    controller, target, binder = build_trimer(tmp_path, monkeypatch)
    admit_parents(controller, target, binder, tmp_path, ["d0"])
    proton_python(controller, tmp_path, behavior={"mode": "sleep", "seconds": 60})
    lane_available(monkeypatch)
    first = preparation.service(controller)
    directory = preparation._jobs_root(controller) / first["job_id"]
    deadline = time.time() + 30
    while not (directory / "started.json").exists() and time.time() < deadline:
        time.sleep(.1)
    proc = preparation._PROCS.pop(first["job_id"])  # controller restart: the in-memory handle is gone
    assert preparation.service(controller)["status"] == "job_running"  # tracked by pid/start ticks/boot id
    os.killpg(proc.pid, signal.SIGKILL)  # the allocation ended with the wrapper and runner
    proc.wait()
    state, _ = run_until_settled(controller, first["job_id"])
    charge = controller.ledger.read()["ph_auxiliary_costs"][f"center_preparation:{first['job_id']}"]
    assert state["charged"]["measurement"] == "exited_without_receipt_charged_reserved_cap"
    assert charge["status"] == "charged" and charge["gpu_h"] == 0. and charge["cpu_core_h"] == pytest.approx(90 * 2 / 3600)
    assert state["outcome"]["transient"]
    spent = controller.ledger.read()["spent_gpu_h"]
    preparation.service(controller)  # may start attempt 2 (a reservation, not a spend)
    assert controller.ledger.read()["spent_gpu_h"] == spent
    assert controller.ledger.read()["ph_auxiliary_costs"][f"center_preparation:{first['job_id']}"] == charge


def test_reserved_but_never_started_is_released_with_zero_charge(tmp_path, monkeypatch):
    controller, target, binder = build_trimer(tmp_path, monkeypatch)
    admit_parents(controller, target, binder, tmp_path, ["d0"])
    proton_python(controller, tmp_path)
    lane_available(monkeypatch)
    monkeypatch.setattr(preparation.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(OSError("no fork")))
    with pytest.raises(OSError):
        preparation.service(controller)
    [entry] = preparation._load_jobs(controller)
    charge_id = entry["job"]["charge_id"]
    assert entry["state"]["status"] == "reserved"
    assert controller.ledger.read()["ph_auxiliary_costs"][charge_id]["status"] == "reserved"
    assert preparation.service(controller)["status"] == "job_running"  # within the launch grace
    result = preparation.service(controller, now=time.time() + preparation.LAUNCH_GRACE_S + 1)
    assert result["status"] == "settled"
    [entry] = preparation._load_jobs(controller)
    assert entry["state"]["charged"]["gpu_h"] == 0.
    charge = controller.ledger.read()["ph_auxiliary_costs"][charge_id]
    assert charge["status"] == "charged" and charge["gpu_h"] == 0. and charge["cpu_core_h"] == 0.
    assert charge["reserved_cpu_core_h"] > 0


# ---------------------------------------------------------------------------
# Representation, supply and registry details
# ---------------------------------------------------------------------------

def test_low_target_representation_mismatch_is_unresolved_not_a_confirmed_failure(tmp_path, monkeypatch):
    controller, target, binder = build_trimer(tmp_path, monkeypatch)
    add_design(controller, target, binder, tmp_path, "d0")
    _, obs = complete_L(controller, tmp_path, STRICT, "d0")
    review(controller, tmp_path, obs["frozen_input"]["file_sha256"], "clear")
    state = controller.ledger.read()
    oid = obs["obligation_id"]
    changed = copy.deepcopy(state)
    from trex.execution.tranches import obligation_frozen_input
    frozen = obligation_frozen_input(changed, changed["obligations"][oid])  # the referenced final row
    sequences = frozen["identity"]["chain_sequences"]
    first_target = frozen["chain_map"]["target_chains"][0]
    sequences[first_target] = sequences[first_target][:-1]
    [entry] = reg.campaign_parent_entries(reg.CampaignView.from_adapter(controller, changed))
    assert entry["status"] == "review_required" and entry["tier"] == "PH-P0"
    assert "target_chain_multiset_representation_mismatch_unresolved" in entry["admission"]["reasons"]
    frozen["request_identity"]["target"] = {"another": "profile"}
    [entry] = reg.campaign_parent_entries(reg.CampaignView.from_adapter(controller, changed))
    assert entry["status"] == "blocked"


def test_low_root_lookup_failures_and_supply_errors_never_raise(tmp_path, monkeypatch):
    class Broken:
        receipt = {}

        def __init__(self, value):
            self.value = value

        def cluster_of(self, ref):
            if isinstance(self.value, Exception):
                raise self.value
            return self.value
    ref = {"archive_id": "00000000-0000-4000-8000-000000000001", "kind": "result", "local_id": "x",
           "row_sha256": digest("x")}
    assert reg._cluster(Broken(ValueError("bad id")), ref) is None
    assert reg._cluster(Broken(["unhashable"]), ref) is None
    assert reg._cluster(Broken("c1"), ref) == "c1"
    from trex.execution import campaign_runtime
    controller, target, binder = build_trimer(tmp_path, monkeypatch)
    admit_parents(controller, target, binder, tmp_path, ["d0"])
    monkeypatch.setattr(campaign_runtime, "_root_map", lambda adapter: (Broken(ValueError("x")), None))
    monkeypatch.setattr(reg, "supply_from_entries", lambda *a: (_ for _ in ()).throw(ValueError("unhashable")))
    lane = campaign_runtime.proton_lane(controller, controller.ledger.read())
    assert lane["status"] == "unavailable" and any(r.startswith("supply:") for r in lane["reasons"])


def test_low_admission_snapshot_stores_qualification_once_and_pose_identity_by_digest(tmp_path, monkeypatch):
    controller, target, binder = build_trimer(tmp_path, monkeypatch)
    admit_parents(controller, target, binder, tmp_path, ["d0", "d1"])
    latest = json.loads((controller.archive.root / "proton_registry" / "admission_snapshots"
                         / "latest.json").read_text())
    snapshot = json.loads((controller.archive.root / "proton_registry" / "admission_snapshots"
                           / f"{latest['snapshot_id']}.json").read_text())
    assert snapshot["schema"] == "trex.ph-admission-snapshot.v2" and snapshot["qualification"] == {}
    for entry in snapshot["entries"]:
        assert "identity" not in entry and entry["identity_ref"]["identity_sha256"]
        assert entry["admission"]["qualification"] == {"snapshot_field": "qualification",
                                                       "sha256": digest(snapshot["qualification"])}
    # The registration (execution authority) keeps the full admission and identity.
    parent = reg.load_parent(controller, snapshot["entries"][0]["registration_id"])
    assert parent["identity"]["chain_sequences"] and parent["admission"]["qualification"] == {}


def test_low_inadmissible_arm_is_terminal_for_pH_lane_completeness():
    from trex.execution.proton_evidence import _coverage
    keys = [arm_key(digest("g"), a) for a in paired_arms()]
    summary = {"batch_sealed": True, "tranche_evaluation_complete": True, "paired_missing_design_keys": keys[-1:],
               "paired_canonical_evaluation_complete": False}
    adapter = SimpleNamespace(ledger=SimpleNamespace(_batch_summary=lambda *_: dict(summary)))
    arms = [{"design_key": k, "native_status": "complete"} for k in keys[:-1]]
    arms.append({"design_key": keys[-1], "native_status": "inadmissible"})
    coverage = _coverage(adapter, {}, {"candidate_id": "b"}, arms)
    assert not coverage["paired_canonical_evaluation_complete"]  # ledger view unchanged (tranches.py)
    assert coverage["paired_L_complete_excluding_inadmissible"] and coverage["inadmissible_design_keys"] == keys[-1:]
    arms[-1]["native_status"] = "not_observed"
    assert not _coverage(adapter, {}, {"candidate_id": "b"}, arms)["paired_L_complete_excluding_inadmissible"]


def test_low_report_chain_order_is_not_identity_and_cost_is_labelled_cumulative():
    assert reg._same_chain_set("B,A,C", ["A", "B", "C"])
    assert not reg._same_chain_set("A,A,B", ["A", "B"]) and not reg._same_chain_set("A,B", ["A", "B", "C"])
    out = reg.supply_from_entries([{"status": "admissible", "tier": "PH-P0", "root_cluster": "c1"}],
                                  Roots({}), {"spent_gpu_h": 2., "revision": 1})
    assert out["cost_gpu_h_per_new_eligible_root"]["aggregation"] == "cumulative_average_not_marginal"


def test_low_unresolved_reason_holds_numeric_tier_but_never_upgrades_ph_p3():
    from trex.proton.admission import classify_parent
    common = {"campaign_denovo": True, "known_control": False, "sequence_mapping_valid": True,
              "target_unchanged": True, "complete_L": True, "same_L_profile": True, "files_verified": True,
              "geometry_status": "clear"}
    qualified = {"status": "qualified"}
    held = classify_parent(metrics={"pLDDT": 85., "ipTM": .83, "scRMSD": 2., "iPAE": .4}, common=common,
                           qualification=qualified, unresolved=("representation",))
    assert held["status"] == "review_required" and "representation" in held["reasons"]
    weak = classify_parent(metrics={"pLDDT": 60., "ipTM": .3, "scRMSD": 6., "iPAE": .9}, common=common,
                           qualification=qualified, unresolved=("representation",))
    assert weak["tier"] == "PH-P3" and weak["status"] == "ineligible"


from trex.tests.fixtures.campaign_control import campaign  # noqa: E402,F401


def test_low_supply_count_and_registry_count_are_labelled_separately(campaign, monkeypatch):
    from trex.tests.fixtures.selected_goals import unavailable_proton
    unavailable_proton(monkeypatch, campaign[0])
    from trex.execution import campaign_runtime as runtime
    adapter, evidence = campaign
    adapter.config["proton"] = {"limits": {"gpu_h": 1.}, "L_cpu_threads": 4}
    supply = runtime.project(adapter, evidence)["parent_supply"]
    assert supply["PH_admissible_parent_count_source"] == "canonical_L_admission_supply_summary"
    assert supply["PH_admissible_parent_count"] == supply["supply_summary"]["PH_admissible_parents"]["value"]
    assert supply["registered_admissible_parent_count"] == 0
    assert supply["stage_A_preparation"]["enabled"] is False and supply["retired_center_plans"] == []


@pytest.mark.parametrize("ph_gpu, calibration", [(1.2, True), (1.3, True), (1.2, False)])
def test_preparation_does_not_reserve_future_calibration_blocks(tmp_path, monkeypatch, ph_gpu, calibration):
    """Matched calibration settings do not pre-reserve unchosen designs."""
    from trex.proton import tau_calibration
    proton = CALIBRATED if calibration else {"prospective_tau_blinding": False, "tau_calibration": {"enabled": False}}
    controller, target, binder = build_trimer(tmp_path, monkeypatch, ph_gpu=ph_gpu, proton=proton)
    admit_parents(controller, target, binder, tmp_path, ["d0"])
    proton_python(controller, tmp_path)
    lane_available(monkeypatch)
    assert (tau_calibration.panel_commitment_rule(controller.ledger.read()) is not None) is calibration
    result = preparation.service(controller)
    assert result["status"] == "launched" and result["families"] == ["H", "D", "E", "H+D", "H+E", "D+E"]
    run_until_settled(controller, result["job_id"])

# --------------------------------------------------------------------------- lane_exhausted

CAPS = {"pilot_block_caps": {"native_gpu_h": .001, "native_cpu_core_h": .004}}


def _review_context(eligible=1):
    return {"capabilities": {PROTON: {"qualification_status": "qualified", "executable": True,
                                      "availability": "available"}},
            "parent_supply": {"supply_summary": {"PH_admissible_parents": {
                "status": "measured", "value": eligible, "by_admission_status": {"review_required": 0}}},
                "admissions": []},
            "proton_plans": [], "snapshot_id": "snapshot"}


def _settle_paired_blocks(ledger):
    # Each open paired block ends through the launch-end path (its rounds seal with
    # launch_final_enumeration_closed); no test seals a round directly.
    for bid, batch in ledger.read()["batches"].items():
        if batch.get("admission_mode") == "paired_block" and not batch["batch_sealed"]:
            ledger.charge_generation(bid, cumulative_gpu_h=.001, cumulative_cpu_core_h=0., final=True, full_launch_evaluation=a5x_decision_rules())


def _terminal_failure(controller, parent, family):
    from trex.proton.registry import source_revision
    directory = preparation._jobs_root(controller) / digest(["fixture_job", parent, family])
    directory.mkdir(parents=True)
    (directory / "job.json").write_text(json.dumps({"schema": preparation.JOB_SCHEMA, "job_id": directory.name,
                                                   "source_revision": source_revision()}))
    (directory / "state.json").write_text(json.dumps({"status": "settled", "outcome": {
        "terminal_failures_keyed": [{"parent_key": parent, "family": family}]}}))


def test_an_idle_lane_with_an_eligible_parent_keeps_its_reservation(tmp_path, monkeypatch):
    """One eligible parent, no block ever launched: not exhausted (a block
    can still be admitted); releasing an idle lane needs a policy decision (no threshold here)."""
    controller, _, _ = build_trimer(tmp_path, monkeypatch, total=100., ph_gpu=10., proton=CAPS)
    assert controller.ph_lane_exhausted(controller.ledger.read()) is None
    assert controller.review_ph_reservation(_review_context()) is None
    assert controller.ledger.read().get("ph_reservation_release") is None


def test_old_stage_counts_do_not_exhaust_the_lane(tmp_path, monkeypatch):
    """Completed paired-stage counts do not close the lane to further parents or plans."""
    controller, _, _ = build_trimer(tmp_path, monkeypatch, total=100., ph_gpu=10., proton=CAPS)
    ledger = controller.ledger
    reserve_stage_a(ledger, [(p, f) for p in ("p0", "p1", "p2") for f in "HDE"], "wave_a")
    _settle_paired_blocks(ledger)
    assert controller.ph_lane_exhausted(ledger.read()) is None  # a fourth parent can still start
    reserve_stage_a(ledger, [("p3", "H"), ("p3", "D")], "wave_b")
    assert controller.ph_lane_exhausted(ledger.read()) is None  # two blocks in flight
    _settle_paired_blocks(ledger)
    assert controller.ph_lane_exhausted(ledger.read()) is None  # p3 may still run family E
    _terminal_failure(controller, "p3", "E")  # E cannot be prepared again under this source
    exhausted = controller.ph_lane_exhausted(ledger.read())
    assert exhausted is None  # Further parents remain available; there is no stage cap.
    assert controller.review_ph_reservation(_review_context()) is None
    assert ledger.read().get('ph_reservation_release') is None


def test_a_reservation_too_small_for_one_more_block_is_returned(tmp_path, monkeypatch):
    """Budget exhaustion: nothing in flight and the remaining pH reservation cannot cover the cheapest
    complete block (.001 native + 8 x 2 x 60 s L + .133 calibration repeats = .40 GPU-h)."""
    controller, _, _ = build_trimer(tmp_path, monkeypatch, total=15., ph_gpu=.5, proton={**CAPS, **CALIBRATED})
    assert controller.ph_lane_exhausted(controller.ledger.read()) is None  # .5 covers one block
    reserve_stage_a(controller.ledger, [("p0", "H")], "wave")
    _settle_paired_blocks(controller.ledger)  # .001 GPU-h charged per sealed block
    state = controller.ledger.read()
    exhausted = controller.ph_lane_exhausted(state)
    assert exhausted is None  # .5 - .001 still covers a block
    controller.ledger._mutate("fixture_spend", {}, lambda s: s["batches"]["wave_p0_H"].update(charged_gpu_h=.2))
    exhausted = controller.ph_lane_exhausted(controller.ledger.read())
    assert exhausted["basis"] == "budget"
    assert exhausted["cheapest_block_commitment"]["gpu_h"] == pytest.approx(.001 + 16 * 60 / 3600 + 4 * 120 / 3600)
    assert controller.review_ph_reservation(_review_context())["reason"] == "lane_exhausted"


def test_returned_reservation_admits_no_new_paired_block(tmp_path, monkeypatch):
    """After the pH reservation is returned, a new paired block is refused like auxiliary pH
    work and Stage A preparation ("no new pH work"), and the lane projection says why; committed
    blocks keep their accounting."""
    from trex.execution import campaign_runtime
    controller, _, _ = build_trimer(tmp_path, monkeypatch, total=100., ph_gpu=10., proton=CAPS)
    reserve_stage_a(controller.ledger, [("p0", "H")], "before")  # committed before the release
    controller.ledger.release_ph_reservation(request_id="op", reason="operator", evidence_sha256=digest("op"))
    with pytest.raises(ValueError, match=r"pH reservation already returned \(operator\); no new pH work"):
        reserve_stage_a(controller.ledger, [("p0", "D")], "after")
    state = controller.ledger.read()
    assert "before_p0_H" in state["batches"] and "after_p0_D" not in state["batches"]
    lane = campaign_runtime.proton_lane(controller, state)
    assert lane["status"] == "unavailable" and "pH_reservation_returned: operator" in lane["reasons"]

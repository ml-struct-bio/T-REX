"""One tick parser, one in-flight definition, durable kill reason,
the campaign->design hotspot map, a reuse-path rebind that does not
abort prepare, and no inferred PXDesign query-only MSA fallback.

CPU-only fixtures (the kill-reason test starts one short real subprocess under the real resource watcher).
"""
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex import controller
from trex import structure_summary as ss
from trex.campaign.runtime.worker import WorkerSlot
from trex.schemas import EvidenceSummary, LaunchDecision, RouteValueSummary
from trex.tests.fixtures.adaptive_timeout_and_backfill import _route_value_evidence
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401 - pytest fixture
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401 - pytest fixture
from trex.tests.fixtures.tranche_loop_async import VALID, harness  # noqa: F401 - pytest fixture
from trex.tests.fixtures.worker_supervision import FakeProcess

ROOT = Path(__file__).resolve().parents[2]


def _capture_ticks(monkeypatch):
    seen = {}

    def tick(_archive, _target, *, tick_id, **kwargs):
        seen[tick_id] = kwargs
        return VALID
    monkeypatch.setattr(controller, "run_live_tick", tick)
    return seen


# --------------------------------------------------------------------------- one tick parser

def test_resume_counts_an_archived_control_review_so_the_next_review_id_is_new(harness, monkeypatch):
    seen = _capture_ticks(monkeypatch)
    archive = harness.archive
    row = RouteValueSummary(strategy_key="family::complexa_beam", scope="family", family="complexa_beam",
                            root_family="complexa", action_family="complexa_beam", scoring_family=None,
                            operator_id=None, config_signature="")
    archive.append(replace(_route_value_evidence(row), tick_id="tick011", elapsed_wall_h=1.0))
    archive.append(LaunchDecision(launch_id="L", tick_id="tick011", candidate_id="c", status='selected',
                                  mode=None, system_reason="fixture"))
    archive.append(replace(_route_value_evidence(row), tick_id="tick012_control", elapsed_wall_h=1.1))
    round_base, _ = controller._archive_resume_state(archive)
    assert round_base == 12
    loop = harness.make("sync")
    loop.round_id = round_base
    loop._start_review(["batch"], 1.1, {})
    archived = {e.tick_id for e in archive.iter_records(EvidenceSummary)}
    assert list(seen) == ["tick013_control"] and "tick013_control" not in archived


def test_tick_sort_value_is_the_evidence_tick_parser():
    from trex.tick.evidence import _tick_to_int
    for tick_id in ("tick012_control", "checkpoint007", "tick012", "12"):
        assert controller._tick_sort_value(tick_id) == _tick_to_int(tick_id)
    # Unparseable ids keep the "sort oldest" contract.
    assert controller._tick_sort_value(None) == controller._tick_sort_value("t20261019_101010") == -1


# --------------------------------------------------------------------------- hotspot map

def test_structure_summary_of_a_renumbered_design_shows_the_hotspot_map(tmp_path):
    from trex.tests.fixtures.structure_summary import _row
    row = _row(tmp_path)
    translation = json.dumps({"A39": "A11", "A69": "A41", "A91": "A63"}, sort_keys=True)
    row["bins"].update(af2_site_distances_A=json.dumps({"A11": 4.1, "A41": 5.0, "A63": 7.2}),
                       af2_site_cleft_engaged="A11,A41", af2_site_hotspot_map=translation)
    bins = ss.summarize(row)["record_bins"]
    assert "A11" in bins["af2_site_distances_A"]
    assert bins.get("af2_site_hotspot_map") == translation


# --------------------------------------------------------------------------- one in-flight definition

def test_an_ended_worker_counts_in_flight_only_up_to_its_recorded_end():
    from trex.execution.worker_accounting import inflight_gpu_h
    now = time.time()
    ended = WorkerSlot(slot_id=0, gpu_id="0", proc=FakeProcess(return_code=0), launched_at=now - 3 * 3600.0,
                       cand=SimpleNamespace(candidate_id="c_end", method_family="complexa_beam", config_delta={}),
                       final_elapsed_gpu_h=1.0, archived_elapsed_gpu_h=0.25)  # settlement pending
    assert inflight_gpu_h([ended], now) == pytest.approx(0.75, abs=1e-3)  # counted to its end, not to now
    snapshot = controller._current_work_snapshot([ended], [], {})
    assert snapshot["items"] == {"c_end": {"status": "running", "family": "complexa_beam"}}


def test_planning_and_review_see_detached_unsettled_work_and_one_family_load(harness, monkeypatch):
    seen = _capture_ticks(monkeypatch)
    loop = harness.make("sync")
    now = time.time()
    running = loop.pool[0]
    running.proc, running.launched_at, running.archived_elapsed_gpu_h = FakeProcess(return_code=None), now - 3600., .25
    running.cand = SimpleNamespace(candidate_id="c_run", method_family="complexa_beam", config_delta={})
    # Adaptive mode: a finished worker detached from the pool, settlement pending (0.5 GPU-h ran, 0.1 charged).
    loop.unsettled.append(WorkerSlot(slot_id=1, gpu_id="1", proc=FakeProcess(return_code=0),
                                     launched_at=now - 2 * 3600.0, final_elapsed_gpu_h=0.5, archived_elapsed_gpu_h=0.1,
                                     cand=SimpleNamespace(candidate_id="c_end", method_family="complexa_beam",
                                                          config_delta={})))
    loop._start_planning(0.5, {})
    loop._collect_decision()
    loop._start_review(["batch"], 0.5, {})
    plan, review = seen["tick001"], seen["tick002_control"]
    assert plan["inflight_gpu_h"] == pytest.approx(0.75 + 0.4, abs=.01)  # the unsettled copy is still counted
    assert review["inflight_gpu_h"] == pytest.approx(plan["inflight_gpu_h"], abs=.01)
    items = plan["current_work"]["items"]
    assert items == {"c_run": {"status": "running", "family": "complexa_beam"}}
    assert review["current_work"]["items"] == items


# --------------------------------------------------------------------------- durable kill reason

@pytest.mark.parametrize("administrative,expected", [(False, "resource_lease_expired"),
                                                     (True, "allocation_deadline")])
def test_a_supervision_kill_reason_reaches_the_durable_completion_marker(tmp_path, administrative, expected):
    from trex.backends.process_management import terminate_process_group
    from trex.execution import resource_watch, worker_supervision
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        slot = WorkerSlot(slot_id=0, gpu_id="0", proc=proc, out_dir=tmp_path / "out", tick_id="tick001",
                          launched_at=time.time() - 50.0,
                          cand=SimpleNamespace(candidate_id="c1", method_family="af2",
                                               config_delta={"tranche_obligation_id": "o1"}))
        adapter = SimpleNamespace(config={"canonical_evaluation_attempt_cap_s": 1000.0}, archive=SimpleNamespace(root=tmp_path))
        resource_watch.start(adapter, slot)  # its own deadline (launch + 1000 s) is far away
        campaign_deadline = slot.launched_at + 100.0 if administrative else None
        observed_at = slot.launched_at + (100.0 if administrative else 1000.0)
        reason, _ = worker_supervision._lease_timeout_reason(slot, adapter, observed_at=observed_at,
                                                             campaign_deadline=campaign_deadline)
        assert reason == resource_watch.RESOURCE_LEASE_EXPIRED
        terminate_process_group(proc)  # supervision stops the worker first
        proc._trex_resource_watch.join(15)
        assert slot.interruption_reason.startswith(expected + ":supervision:")
        marker = json.loads(resource_watch.marker_path(adapter, slot).read_text())
        assert marker["termination_reason"] == expected
        # After a restart the slot is rebuilt without its in-memory reason; the marker is what remains.
        fresh = replace(slot, interruption_reason="")
        assert resource_watch.completed_observation(adapter, fresh)["termination_reason"] == expected
    finally:
        if proc.poll() is None:
            proc.kill()


# --------------------------------------------------------------------------- reuse-path rebind

def test_a_stale_common_receipt_on_the_reuse_path_is_unavailable_and_prepare_continues(target_campaign, tmp_path):
    from trex import campaign_entry as ce
    from trex.af2_observation import file_sha256
    from trex.campaign import target_assets as assets
    from trex.observations import protocols
    from trex.tests.fixtures.common_observation_input_binding import EVALUATOR, PIDS, setup
    valid_pid, stale_pid = PIDS[0], PIDS[2]
    definition, profile, registry, receipt, _ = setup(target_campaign(), tmp_path, valid_pid)
    definition.template["observations"][stale_pid] = dict(definition.template["observations"][valid_pid])
    stale = {**receipt, "protocol_id": stale_pid, "protocol_spec_sha256": protocols.spec_sha256(stale_pid),
             "source_files": protocols.source_hashes(protocols.DEFAULT_SOURCES[stale_pid]),
             "predictor_runtime": {}}
    stale["source_files"][next(iter(stale["source_files"]))] = "0" * 64  # issued before a source changed
    stale_path = tmp_path / "stale_qualification.json"
    stale_path.write_text(json.dumps(stale))
    registry["observations"][stale_pid] = {**assets._ref(stale_path), "config": {"attempt_cap_s": 600}}
    run = tmp_path / "run"
    bound, files = assets.bind_observation_qualifications(definition, registry, run, target_profile=profile,
                                                           evaluator=EVALUATOR)
    assert valid_pid in bound["observations"] and stale_pid not in bound["observations"]
    assert list(files) == ["observation_qualification:" + valid_pid]
    assert not (run / "native_inputs/observation_qualifications" / (stale_pid + ".json")).exists()
    assert file_sha256(stale_path) == registry["observations"][stale_pid]["sha256"]  # original untouched
    _, status = ce.select_observations(definition, bound, {}, target_profile=profile,
                                       evaluator={"profile": EVALUATOR}, canonical_evaluation_attempt_cap_s=180)
    assert status[valid_pid]["status"] == "configured"
    assert status[stale_pid]["status"] == "unavailable"
    assert "observation source differs from qualification" in status[stale_pid]["reason"]


# --------------------------------------------------------------------------- PXDesign official MSA

from trex.tests.fixtures.controller_tick_ids_and_inflight_work import (  # noqa: F401
    _authored_msa_definition,
    _px_registry,
)


def test_pxdesign_refuses_a_query_only_target_msa_instead_of_inferring_a_fallback(bridge, tmp_path):
    from trex.campaign import target_assets as assets
    authored = _authored_msa_definition(bridge, tmp_path, ["AGC"])
    authored.methods = {"pxdesign": {}}
    with pytest.raises(ValueError, match="searched mode needs a homology-searched non-pairing target MSA"):
        assets.bind_registry(authored, _px_registry(tmp_path), tmp_path / "run")


def test_a_searched_target_msa_binds_and_the_selection_row_shows_its_mode(bridge, tmp_path):
    from trex import campaign_entry as ce
    from trex.campaign import target_assets as assets
    from trex.tests.fixtures.campaign_entry_prepare_and_approve import EVALUATOR, cd45_with
    authored = _authored_msa_definition(bridge, tmp_path, ["AGC", "AGC", "A-C"])
    authored.methods = {"pxdesign": {}}
    bound, _, _ = assets.bind_registry(authored, _px_registry(tmp_path), tmp_path / "run")
    runtime = json.loads(Path(bound["methods_runtime"]["path"]).read_text())["methods"]["pxdesign"]
    assert next(iter(runtime["target_msas"].values()))["msa_mode"] == "searched"
    rows = ce.select_methods(cd45_with(tmp_path, ["complexa_beam", "complexa_mcts", "pxdesign"]),
                             {"methods": {}, "methods_runtime": bound["methods_runtime"]},
                             target_profile={}, evaluator={"profile": EVALUATOR}, source_root=ROOT)
    assert rows["pxdesign"]["msa_mode"] == "searched"
    assert "msa_mode" not in rows["complexa_mcts"]


def test_a_query_only_target_msa_still_binds_when_pxdesign_is_not_a_campaign_method(bridge, tmp_path):
    from trex.campaign import target_assets as assets
    authored = _authored_msa_definition(bridge, tmp_path, ["AGC"])
    registry = _px_registry(tmp_path)
    bound, files, generated = assets.bind_registry(authored, registry, tmp_path / "run")
    assert len(generated) == 1 and files
    assert bound["methods_runtime"] == registry["methods_runtime"]  # PXDesign's runtime is not rebound

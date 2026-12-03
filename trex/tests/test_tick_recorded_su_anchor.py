"""The SU anchor dated by its record, final-SU drain and acknowledgement handling, the in-flight
GPU-h set of the progress checkpoint, the PXDesign official MSA and the drain kill reason.

``ticks_since_last_su`` counts from the same record anchor as ``gpu_h_since_last_su`` (the
archive-last strict record that founded a cluster under the current clustering, or an SU high-water-mark
rise), from the evidence tick that first observed that anchor. Each EvidenceSummary records the anchor
(``su_anchor_result_id``) and that tick (``su_anchor_tick``), so a proton-blinded row revealed later at
its earlier archive position is not dated by the GPU-h totals of ticks that could not see it.
``gpu_h_since_last_su`` does not depend on this dating. CPU-only fixtures; every GPU-h is a multiple of 1/4 (exact).
"""
import dataclasses
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from trex import final_su
from trex.archive import Archive
from trex.campaign.runtime.worker import WorkerSlot
from trex.live_tick import (
    LiveTickConfig,
)
from trex.tests.fixtures.evidence_quality import _record_evidence_tick as run_live_tick
from trex.output_identity import prepare_archive_results
from trex.tests.fixtures.provided_clusters import provided_clustering
from trex.schemas import EvidenceSummary, ResultRecord, TargetConstraint
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401 - pytest fixtures
from trex.tests.fixtures.live_tick import _canonical_refilter, _planner_ok, _result, _sup_ok, STRUCTURAL_PAIR
from trex.tests.fixtures.final_su_denominator_and_integrity import _cluster, _record, _run

TARGET = TargetConstraint(target_id="t1", target_class="test")
ANCHOR_FIELDS = ("su_anchor_result_id", "su_anchor_tick")


# =========================================================================== SU anchor under proton blinding

class _Run:
    """One archive; ``hidden`` result_ids are withheld from the tick as proton blinding withholds them."""

    def __init__(self, root):
        self.arc = Archive(root)
        self.hidden: set[str] = set()
        self.evidence: list[EvidenceSummary] = []

    def add(self, rid, su, *, gpu_h=.25, tick="tick001"):
        self.arc.append(_canonical_refilter(rid, su_bin=su, gpu_h=gpu_h, tick=tick))

    def add_plain(self, rid, gpu_h):
        self.arc.append(dataclasses.replace(_result(rid, pLDDT=None, iPAE=None, scRMSD=None, family="complexa_beam"),
                                            gpu_h=gpu_h))

    def tick(self, number, *, inflight=0.):
        hidden = set(self.hidden)

        def prepared(records, root):  # trex.proton.blinding.visible_results drops rows until tau is frozen
            return [r for r in prepare_archive_results(records, root) if r.result_id not in hidden]

        with patch.dict("os.environ", STRUCTURAL_PAIR),\
             patch("trex.live_tick.prepare_archive_results", prepared),\
             patch("trex.live_tick.cluster_evidence_results", side_effect=provided_clustering),\
             patch("trex.live_tick.call_planner", return_value=_planner_ok()),\
             patch("trex.live_tick.call_supervisor", return_value=_sup_ok()):
            run_live_tick(self.arc, TARGET, tick_id=f"tick{number:03d}", tick_id_int=number,
                          elapsed_wall_h=float(number), remaining_wall_h=48., cfg=LiveTickConfig(),
                          inflight_gpu_h=inflight)
        self.evidence.append(list(self.arc.iter_records(EvidenceSummary))[-1])
        return self.evidence[-1]

    def ticks(self):
        return [e.ticks_since_last_su for e in self.evidence]

    def gpu_h(self):
        return [e.gpu_h_since_last_su for e in self.evidence]

    def anchors(self):
        return [tuple(getattr(e, name, "absent") for name in ANCHOR_FIELDS) for e in self.evidence]


def _late_founder(root, *, through=5):
    """Founder f is blinded at ticks 2-3 and revealed at tick 4 (the high-water mark rises)."""
    run = _Run(root)
    run.add("a", "suA")
    run.tick(1)
    run.add("f", "suF")
    run.hidden = {"f"}
    run.add_plain("g1", 1.0)
    run.tick(2)
    run.add_plain("g2", 1.0)
    run.tick(3)
    run.hidden = set()
    run.tick(4)
    if through >= 5:
        run.tick(5)
    return run


def _zero_gpu_h_founder(root):
    """A founder that adds no GPU-h: no earlier GPU-h total can tell it apart."""
    run = _Run(root)
    run.add("a", "suA")
    run.tick(1)
    run.add("f", "suF", gpu_h=0.0)
    run.tick(2)
    run.tick(3)
    return run


def _reveal_before_founder(root):
    """A blinded non-strict row archived before the founder is revealed at tick 3: the anchor stays f."""
    run = _Run(root)
    run.add("a", "suA")
    run.add_plain("h", 1.0)
    run.hidden = {"h"}
    run.tick(1)
    run.add("f", "suF")                  # first observed at tick 2
    run.tick(2)
    run.hidden = set()
    run.tick(3)
    run.tick(4)
    return run


def _revealed_founder_before_founder(root):
    """A blinded founder hf archived before the last founder f is revealed at tick 4 (the mark rises);
    f stays the archive-last founder, so from tick 5 both fields count from f again."""
    run = _Run(root)
    run.add("a", "suA")
    run.tick(1)
    run.add("hf", "suH")
    run.hidden = {"hf"}
    run.add("f", "suF")                  # first observed at tick 2
    run.tick(2)
    run.tick(3)
    run.hidden = set()
    run.tick(4)
    run.add_plain("g", 1.0)              # work after f in archive order
    run.tick(5)
    return run


SCENARIOS = {"late_founder": _late_founder, "zero_gpu_h_founder": _zero_gpu_h_founder,
             "reveal_before_founder": _reveal_before_founder,
             "revealed_founder_before_founder": _revealed_founder_before_founder}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return {name: build(tmp_path_factory.mktemp(name)) for name, build in SCENARIOS.items()}


def test_a_founder_revealed_late_counts_from_the_tick_that_observed_it(runs):
    run = runs["late_founder"]
    assert [e.run_su_hwm_delta for e in run.evidence] == [1, 0, 0, 1, 0]  # f observed at tick 4
    assert run.ticks() == [0, 1, 2, 0, 1]  # not dated to tick 2, which could not see f


def test_a_zero_gpu_h_founder_is_dated_to_the_tick_that_observed_it(runs):
    run = runs["zero_gpu_h_founder"]
    assert [e.run_su_hwm_delta for e in run.evidence] == [1, 1, 0]
    assert run.ticks() == [0, 0, 1]  # dated by the recorded anchor, not by tick 1's GPU-h total


def test_a_reveal_before_the_founder_keeps_counting_from_the_founder(runs):
    """The anchor is the founder f, not the revealed row; both fields count from f (tick 2)."""
    run = runs["reveal_before_founder"]
    assert run.ticks() == [0, 0, 1, 2]  # the reveal does not reset the tick count
    assert run.gpu_h() == [0., 0., 0., 0.]  # h is before f in archive order: never after the anchor


def test_a_revealed_founder_before_the_last_founder_resets_only_its_own_tick(runs):
    """The reveal raises the high-water mark at tick 4 (both 0 there, like a split). f stays the
    archive-last founder: at tick 5 both count from f again, observed at tick 2."""
    run = runs["revealed_founder_before_founder"]
    assert [e.run_su_hwm_delta for e in run.evidence] == [1, 1, 0, 1, 0]
    assert run.ticks() == [0, 0, 1, 0, 3]  # not dated by tick 4's GPU-h total
    assert run.gpu_h() == [0., 0., 0., 0., 1.]  # only g follows f in archive order


def test_each_evidence_row_records_its_anchor_and_the_tick_that_first_observed_it(runs):
    assert runs["late_founder"].anchors() == [("a", 1), ("a", 1), ("a", 1), ("f", 4), ("f", 4)]
    assert runs["zero_gpu_h_founder"].anchors() == [("a", 1), ("f", 2), ("f", 2)]
    assert runs["revealed_founder_before_founder"].anchors() == [("a", 1), ("f", 2), ("f", 2), ("f", 4), ("f", 2)]


def test_without_su_both_count_from_the_run_start(tmp_path):
    run = _Run(tmp_path)
    run.add_plain("g1", .25)
    run.tick(1, inflight=.5)
    run.tick(2)
    assert run.ticks() == [1, 2] and run.gpu_h() == [.75, .25]  # unchanged
    assert run.anchors() == [(None, 0), (None, 0)]  # anchored at the run start (tick 0)


def test_rows_written_before_r3_keep_the_gpu_h_coverage_rule(tmp_path):
    """Evidence rows without anchor fields cannot say which records they saw."""
    source = _late_founder(tmp_path / "source", through=4)
    run = _Run(tmp_path / "legacy")
    for result in source.arc.iter_records(ResultRecord):
        run.arc.append(result)
    for evidence in source.evidence:
        run.arc.append(replace(evidence, su_anchor_result_id=None, su_anchor_tick=None))
    run.tick(5)
    assert run.ticks() == [3] and run.gpu_h() == [2.]  # the GPU-h coverage rule: tick 2's total covers f's GPU-h
    assert run.anchors() == [("f", 2)]  # recorded from here on


# The GPU-h field does not depend on the tick dating (exact values).
GPU_H = {"late_founder": [0., 1., 2., 0., 2.], "zero_gpu_h_founder": [0., 0., 0.],
         "reveal_before_founder": [0., 0., 0., 0.], "revealed_founder_before_founder": [0., 0., 0., 0., 1.]}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_gpu_h_since_last_su_is_unchanged(runs, name):
    assert runs[name].gpu_h() == GPU_H[name]


def test_the_anchor_fields_never_reach_an_llm_prompt(campaign, monkeypatch):
    from trex import planner
    from trex.decision_context import evidence_view
    from trex.execution import campaign_runtime as runtime
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    adapter, evidence = campaign
    anchored = replace(evidence, su_anchor_result_id="r_anchor", su_anchor_tick=3, ticks_since_last_su=2)
    # Campaign profiles: the full EvidenceSummary is the summary_ref snapshot row an LLM can look up.
    context = runtime.project(adapter, anchored)
    snapshot = json.loads((adapter.archive.root / "evidence_snapshots" / f"{context['snapshot_id']}.json").read_text())
    (row,) = [entry["row"] for entry in snapshot["entries"] if entry["ref"]["kind"] == "evidence"]
    assert "ticks_since_last_su" in row and not set(ANCHOR_FIELDS) & set(row)
    assert "su_anchor" not in json.dumps(context) + json.dumps(evidence_view(anchored))
    # Public planner and supervisor view (generic over the record's fields).
    monkeypatch.delenv("TREX_CAMPAIGN_GOAL_PROFILE")
    legacy = replace(_empty_evidence(), su_anchor_result_id="r_anchor", su_anchor_tick=3)
    assert not set(ANCHOR_FIELDS) & set(planner.build_evidence_for_prompt(legacy))


# =========================================================================== advisory administrative closures

def test_an_advisory_observation_closed_without_budget_is_counted(tmp_path):
    from trex.observations import ledger as observation_ledger
    from trex.tests.fixtures.tranches_ledger_liveness import add_observation
    from trex.tests.fixtures.tranches_administrative_interrupt_ceiling import _ledger_with_obligation, _tighten_ceiling
    archive = _run(tmp_path)
    ledger, _ = _ledger_with_obligation(archive.root, rows=1)
    add_observation(ledger, "g", ledger.read()["batches"]["g"]["final_rows"][0])  # advisory_non_blocking (default)
    (obs_id,) = observation_ledger.records(ledger.read())
    _tighten_ceiling(ledger)
    observation_ledger.claim(ledger, obs_id, token="o1")
    observation_ledger.finish(ledger, obs_id, token="o1", cumulative_gpu_h=.004, failure_reason="allocation ended",
                              failure_class="administrative_interrupt")
    obs = observation_ledger.records(ledger.read())[obs_id]
    assert obs["status"] == "incomplete" and obs["terminal_basis"] == "administrative_no_budget"
    assert observation_ledger.auto_quarantine(ledger) == [] and not obs["quarantined"]  # advisory: never
    _, _, unevaluated = final_su._ledger_state(tmp_path)
    assert unevaluated["advisory_observations_unevaluated"] == {"administrative_no_budget": 1}
    assert unevaluated["admitted_L_unevaluated"] == {}  # L unchanged: none closed


# =========================================================================== acknowledgement file

def _acknowledgement(tmp_path, **changes):
    data = {"schema": final_su.ACKNOWLEDGEMENT_SCHEMA, "reviewer": "rev", "acknowledged_at": "2026-10-19T00:00:00",
            "entries": [{"file": "result_records.jsonl", "offset": 0, "line_sha256": "a" * 64,
                         "reason": "json_decode", "note": "n"}]}
    data["entries"][0].update(changes)
    (tmp_path / final_su.ACKNOWLEDGEMENTS).write_text(json.dumps(data))


@pytest.mark.parametrize("changes", [{"file": ["result_records.jsonl"]}, {"reason": ["json_decode"]},
                                     {"file": {"a": 1}}, {"line_sha256": ["a" * 64]}])
def test_an_unhashable_acknowledgement_entry_is_a_value_error(tmp_path, changes):
    archive = _run(tmp_path)
    archive.append(_record("r1"))
    _acknowledgement(tmp_path, **changes)
    with pytest.raises(ValueError, match="Invalid or duplicate final SU acknowledgement entry"):
        final_su.compute(tmp_path, foldseek_binary="unused", cluster=_cluster)


def _drain_run(tmp_path, monkeypatch):
    from trex import campaign_entry as ce
    from trex import controller
    from trex.tests.fixtures.release_lifecycle_config import _drain_fixture
    run, _ = _drain_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(controller, "supervise_worker_slots", lambda pool, **kwargs: [slot.free() for slot in pool])
    foldseek = tmp_path / "pinned" / "foldseek"
    foldseek.parent.mkdir()
    foldseek.write_text("#!/bin/sh\n")
    foldseek.chmod(0o755)
    (run / ce.FILES["executables"]).write_text(json.dumps({"schema": "trex.runtime-executables.v1", "executables": {
        "foldseek_binary": {**ce._ref(foldseek), "status": "bound", "declared": "foldseek"}}}))
    (run / ce.FILES["final_su"]).write_text(json.dumps({"status": "final", "su": 9, "stale": True}))  # earlier drain
    return run


@pytest.mark.parametrize("raw", [
    {"schema": final_su.ACKNOWLEDGEMENT_SCHEMA, "reviewer": "rev", "acknowledged_at": "yesterday", "entries": []},
    {"schema": final_su.ACKNOWLEDGEMENT_SCHEMA, "reviewer": "rev", "acknowledged_at": "2026-10-19T00:00:00",
     "entries": [{"file": ["result_records.jsonl"], "offset": 0, "line_sha256": "a" * 64, "reason": "json_decode",
                  "note": "n"}]},
    "{not json"])
def test_a_malformed_acknowledgement_after_a_drained_receipt_writes_an_unknown_final_su(
        tmp_path, monkeypatch, capsys, raw):
    from trex import campaign_entry as ce
    from trex.tests.fixtures.release_lifecycle_config import _receipt
    run = _drain_run(tmp_path, monkeypatch)
    (run / final_su.ACKNOWLEDGEMENTS).write_text(raw if isinstance(raw, str) else json.dumps(raw))
    code = ce.drain(SimpleNamespace(run=run, worker_gpus="0", max_wall_h=1.))
    assert _receipt(run)["status"] == "drained" and code == 0  # the drain's own exit code
    out = json.loads((run / ce.FILES["final_su"]).read_text())
    assert out["schema"] == final_su.SCHEMA and out["status"] == "unknown" and "stale" not in out
    assert out["su"] is None and out["by_tm"] == {} and out["run_su_per_allocated_worker_gpu_h_total"] is None
    (reason,) = out["unknown_reasons"]
    assert reason.startswith("acknowledgement file invalid: ") and final_su.ACKNOWLEDGEMENTS in reason
    assert json.loads(capsys.readouterr().out)["final_su_status"] == "unknown"
    assert final_su.status_warning(out).startswith("no final SU is reported: acknowledgement file invalid")


# =========================================================================== checkpoint in-flight GPU-h

def test_the_progress_checkpoint_counts_detached_unsettled_work_like_planning():
    from trex.execution.progress_checkpoint import ProgressCheckpointRequest, refresh_progress_checkpoint
    from trex.execution.worker_accounting import inflight_gpu_h
    from trex.tests.fixtures.progress_checkpoint import FakeArchive, _dependencies
    from trex.tests.fixtures.worker_supervision import FakeProcess
    now = 10_000.
    running = WorkerSlot(slot_id=0, gpu_id="0", proc=FakeProcess(return_code=None), launched_at=now - 3600.,
                         archived_elapsed_gpu_h=.25,
                         cand=SimpleNamespace(candidate_id="c_run", method_family="complexa_beam", config_delta={}))
    detached = WorkerSlot(slot_id=1, gpu_id="1", proc=FakeProcess(return_code=0), launched_at=now - 7200.,
                          final_elapsed_gpu_h=.5, archived_elapsed_gpu_h=.1,  # settlement pending
                          cand=SimpleNamespace(candidate_id="c_end", method_family="complexa_beam", config_delta={}))
    tick, load = MagicMock(return_value={"evidence": {}}), MagicMock(return_value={})
    deps = _dependencies(score_conversion_feedback_inflight=MagicMock(return_value=True), run_live_tick=tick,
                         capture_current_work=load)
    request = ProgressCheckpointRequest(  # the unsettled copy is counted
        archive=FakeArchive(), target=SimpleNamespace(target_id="T"), worker_slots=(running,),
        unsettled_slots=(detached,), pending_candidate_ids=(), live_tick_config=object(), round_id=2,
        elapsed_wall_hours=1., maximum_wall_hours=4., elapsed_offset_hours=0., controller_started_monotonic=0.,
        worker_gpu_count=2, latest_state=None, last_checkpoint_at=0., interval_seconds=0.)
    refresh_progress_checkpoint(request, deps, wall_clock=lambda: now, monotonic_clock=lambda: 3600.)
    planning = inflight_gpu_h([running, detached], now)  # what planning and review pass ([*pool, *unsettled])
    assert tick.call_args.kwargs["inflight_gpu_h"] == planning == pytest.approx(.75 + .4)
    assert load.call_args.args[0] == (running,)  # per-family load: running workers only (by design)
    assert tick.call_args.kwargs["pending_children"] == 1


# =========================================================================== PXDesign official MSA

def _bind_px(bridge, tmp_path, *, unpaired, paired=None, pxdesign_unpaired=None):
    from trex.campaign import target_assets as assets
    from trex.tests.fixtures.controller_tick_ids_and_inflight_work import _authored_msa_definition, _px_registry
    authored = _authored_msa_definition(bridge, tmp_path, unpaired)
    for key, rows in (("paired", paired), ("pxdesign_unpaired", pxdesign_unpaired)):
        if rows is not None:
            path = tmp_path / f"{key}.a3m"
            path.write_text("".join(f">{key}{i}\n{row}\n" for i, row in enumerate(rows)))
            authored.campaign.target.msa["A"][key] = path
    authored.methods = {"pxdesign": {}}
    bound, _, _ = assets.bind_registry(authored, _px_registry(tmp_path), tmp_path / "run")
    return json.loads(Path(bound["methods_runtime"]["path"]).read_text())["methods"]["pxdesign"]


@pytest.mark.parametrize("files", [
    {"unpaired": ["AGC"], "paired": ["AGC", "AGC"]},
    {"unpaired": ["AGC", "AGC", "A-C"], "pxdesign_unpaired": ["AGC"]},              # PXDesign's own file
    {"unpaired": ["AGC", "A-C"], "pxdesign_unpaired": ["AGC"], "paired": ["AGC", "A-C"]}])
def test_a_query_only_pxdesign_unpaired_msa_is_refused_whatever_the_paired_file(bridge, tmp_path, files):
    with pytest.raises(ValueError, match="searched mode needs a homology-searched non-pairing target MSA"):
        _bind_px(bridge, tmp_path, **files)


@pytest.mark.parametrize("files", [
    {"unpaired": ["AGC", "AGC", "A-C"]},
    {"unpaired": ["AGC"], "pxdesign_unpaired": ["AGC", "A-C"]}])
def test_a_searched_pxdesign_msa_binds_and_passes_the_plugins_own_check(bridge, tmp_path, files):
    from trex.methods.catalog import import_plugin
    runtime = _bind_px(bridge, tmp_path, **files)
    assert next(iter(runtime["target_msas"].values()))["msa_mode"] == "searched"
    provenance = import_plugin("trex_pxdesign.adapter").msa_provenance(runtime)  # the plugin's own check
    assert next(iter(provenance["target_msas"].values()))["sequence_counts"]["non_pairing.a3m"] == len(files.get("pxdesign_unpaired", files["unpaired"]))


# =========================================================================== drain kill reason

def test_a_drain_kill_reason_reaches_the_durable_completion_marker(tmp_path):
    from trex.backends.process_management import terminate_process_group
    from trex.execution import resource_watch, worker_supervision
    from trex.execution.worker_accounting import SettlementPending
    from trex.observations.evaluation import EvaluationFailure, classify_evaluation_failure
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        slot = WorkerSlot(slot_id=0, gpu_id="0", proc=proc, out_dir=tmp_path / "out", tick_id="tick001",
                          launched_at=time.time() - 50.0,
                          cand=SimpleNamespace(candidate_id="c1", method_family="af2",
                                               config_delta={"tranche_obligation_id": "o1"}))
        adapter = SimpleNamespace(config={"canonical_evaluation_attempt_cap_s": 1000.0}, archive=SimpleNamespace(root=tmp_path))
        resource_watch.start(adapter, slot)  # its own deadline (launch + 1000 s) is far away

        def parse(worker_slot, **kwargs):
            raise SettlementPending("archive write failed")  # the slot is kept for restart recovery
        dependencies = SimpleNamespace(parse_worker_output=parse, record_parse_failure=lambda *a, **k: None,
                                       terminate_worker_process=terminate_process_group,
                                       salvage_before_stop=lambda archive: False)
        archive = SimpleNamespace(root=tmp_path, _sequence_tranche_controller=object())  # tranche ledger active
        worker_supervision.drain_worker_slots([slot], grace_seconds_per_slot=0.0, archive=archive,
                                              target=SimpleNamespace(target_id="T"), auto_chain_sequence=[0],
                                              dependencies=dependencies, campaign_deadline=time.time())
        proc._trex_resource_watch.join(15)
        assert slot.busy and slot.interruption_reason == "campaign_drain_deadline"
        marker = json.loads(resource_watch.marker_path(adapter, slot).read_text())
        assert marker["termination_reason"] == "campaign_drain_deadline"
        # After a restart the slot is rebuilt without its in-memory reason; the marker is what remains.
        fresh = replace(slot, interruption_reason="")
        recovered = resource_watch.completed_observation(adapter, fresh)["termination_reason"] + ":resource_watch"
        fresh.interruption_reason = recovered  # as controller._parse_and_archive_slot fills the gap
        assert classify_evaluation_failure(fresh, EvaluationFailure("missing_receipt", "no AF2 receipt"))\
            == "administrative_interrupt"
    finally:
        if proc.poll() is None:
            proc.kill()


def test_native_accounting_fixture_restores_the_current_common_default(tmp_path, monkeypatch):
    from trex.af2_protocol import selected_observation_profile
    from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
    monkeypatch.delenv('TREX_CANONICAL_OBSERVATION_PROFILE', raising=False)
    assert selected_observation_profile() == 'canonical_af2_structural_target_aligned'
    run = _Run(tmp_path)
    run.tick(1)
    assert selected_observation_profile() == 'canonical_af2_structural_target_aligned'

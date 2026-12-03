"""Current archive records reach the actual role boundaries and compact model view."""
from trex.tests.fixtures.archive_views import append_all
from copy import deepcopy
from dataclasses import replace
import json
import hashlib
import re
import socket

import pytest

from trex import planner, supervisor
from trex.archive import Archive
from trex.candidate_hypotheses import hypothesis_ref
from trex.context_profiles import SHARED_EVIDENCE
from trex.campaign_profiles import STRUCTURAL_GOAL_PROFILE, STRUCTURAL_BINDER_PROFILE
from trex.decision_context import core_view
from trex.execution import campaign_runtime as runtime
from trex.execution.tranche_controller import TrancheController
from trex.identity import digest
from trex.llm import context_packing as packing
from trex.llm.decision_sharing import expand as expand_decision_values
from trex.memory_presentation import LINK, TEXT, compact, questions
from trex.output_identity import chain_sequences
from trex.schemas import ActionCandidate, EvidenceSummary, HypothesisCard,  TargetConstraint, to_jsonable
from trex.af2_observation import file_sha256

from trex.tests.fixtures.current_role_record_delivery import (  # noqa: F401
    DESCRIPTION,
    ready_current_campaign,
    _body,
)


def _description_rows(body):
    rows = [row for row, _ in questions(body) if row.get("hypothesis_id") == "H-current-role"]
    assert rows
    return rows


def _expand_descriptions(body):
    restored = expand_decision_values(deepcopy(body))
    for row, _ in questions(restored):
        if LINK not in row:
            continue
        source = restored
        for part in re.findall(r"[^.\[\]]+", row[LINK].removeprefix("input:")):
            source = source[int(part)] if isinstance(source, list) else source[part]
        assert isinstance(source, str)
        del row[LINK]
        row[TEXT] = source
    return restored


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("reopen", [False, True], ids=["fresh", "reopened"])
def test_current_archived_sources_reach_actual_role_boundary(ready_current_campaign, role, reopen):
    _, body, hypothesis, candidate, ref = _body(ready_current_campaign, role, reopen)
    assert body["task_context"]["profile"] == STRUCTURAL_GOAL_PROFILE
    assert body["task_context"]["context_efficiency_profile"] == SHARED_EVIDENCE
    assert body["task_context"]["archive_id"] == ref.archive_id
    assert all(row["description"] == DESCRIPTION for row in _description_rows(body))
    if role == "planner":
        active = body["active_hypotheses"]
        assert isinstance(active, dict) and not isinstance(active, bool)
        row, = active["items"]
        assert row["description"] == DESCRIPTION
        assert row["proposals"] == hypothesis.proposals
        assert row["detail_ref"] == ref.to_dict()
    else:
        row, = body["hypotheses"]
        assert row["description"] == DESCRIPTION and row["proposals"] == hypothesis.proposals
        assert row["ref"] == ref.to_dict()
        requested, = body["candidates"]
        assert requested["candidate_id"] == candidate.candidate_id
        assert requested["hypothesis_refs"] == [ref.to_dict()]
        assert requested["config_delta"] == candidate.config_delta


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("reopen", [False, True], ids=["fresh", "reopened"])
def test_current_description_refs_and_packing_preserve_source(ready_current_campaign, role, reopen):
    _, body, hypothesis, candidate, ref = _body(ready_current_campaign, role, reopen)
    for reduced in (False, True):
        shown = deepcopy(body)
        if reduced:
            shown["task_context"] = core_view(shown["task_context"], supervisor=role == "supervisor")
            if role == "supervisor":
                packing._hypotheses(shown)
                packing._core_hypotheses(shown)
        before = deepcopy(shown)
        changes = compact(shown)
        assert changes, "Actual current role descriptions must be eligible for exact sharing"
        assert any(LINK in row for row in _description_rows(shown))
        assert _expand_descriptions(shown) == before
        assert all(row["description"] == DESCRIPTION for row in _description_rows(_expand_descriptions(shown)))
    packed = packing.pack_request(body, "Offline current record delivery contract.",
        role=role, max_bytes=2_000_000)
    restored = _expand_descriptions(json.loads(packed["validation_payload"]))
    assert all(row["description"] == DESCRIPTION for row in _description_rows(restored))
    assert ref.to_dict() in [row.get("detail_ref", row.get("ref")) for row in _description_rows(restored)]
    assert body == _expand_descriptions(body)


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_single_evidence_owners_reach_both_roles_and_exact_lookup(ready_current_campaign, role, monkeypatch):
    adapter, evidence, hypothesis, candidate = ready_current_campaign
    from trex.live_tick import _execution_realization_summary
    from trex.schemas import LaunchDecision, DispatchRecord
    launch = LaunchDecision("L-shared-owner", "T-selected", candidate.candidate_id,
                            "selected", "explore", "Offline fixture selection")
    dispatch = DispatchRecord("D-shared-owner", "T-dispatched", candidate.candidate_id,
        "dispatch_deferred", launch_id=launch.launch_id,
        method_family=candidate.method_family, system_reason="OSError: fixture executable unavailable")
    append_all(adapter.archive, [launch, dispatch])
    evidence = replace(evidence, execution_realization=_execution_realization_summary(
        [candidate], [launch], [dispatch], [], recent_started_window_k=4))
    evidence = replace(evidence, execution_realization={**evidence.execution_realization,
        "work_records": {"current_observed_at":1000., "entries":[{"candidate_id":candidate.candidate_id,
            "family":candidate.method_family,"current_status":"queued"}]}})
    evidence = replace(evidence, strict_count=12, run_su_count=4,
        run_su_count_delta=1, structural_diversity_profile="tm_score_0_6",
         recorded_gpu_h_total=5.,
        worker_wall_gpu_count=4., allocated_worker_gpu_h_total=8.,
        run_su_per_recorded_gpu_h_total=.8,
        run_su_per_allocated_worker_gpu_h_total=.5, charged_gpu_h_total=10.)
    project = runtime.project_evidence
    controller_context = {}
    def capture(*args, **kwargs):
        prepared = project(*args, **kwargs)
        controller_context.update(prepared.task_context)
        return prepared
    monkeypatch.setattr(runtime, "project_evidence", capture)
    adapter, body, _, _, _ = _body((adapter, evidence, hypothesis, candidate), role, True)
    shown = body["evidence"]
    assert shown["run_su_count"] == 4 and shown["strict_count"] == 12
    assert shown["structural_diversity_profile"] == "tm_score_0_6"
    assert "state_label_profile" not in shown and "state_label" not in shown
    assert shown["allocated_worker_gpu_h_total"] == 8.
    assert shown["run_su_per_allocated_worker_gpu_h_total"] == .5
    assert shown["recorded_gpu_h_total"] == 5.
    assert shown["run_su_per_recorded_gpu_h_total"] == .8
    summary_ref = shown["presentation"]["full_summary_ref"]
    raw = runtime.load_snapshot(adapter, controller_context["snapshot_id"]).resolve(runtime.RecordRef(**summary_ref))
    assert digest(raw) == summary_ref["row_sha256"]
    assert raw["run_su_count"] == 4 and raw["run_su_count_delta"] == 1
    execution = raw["execution_realization"]
    assert execution["by_family"][candidate.method_family]["dispatch_deferred"] == 1
    assert execution["mode_summary"]["dispatch_deferred_by_mode"]["explore"] == 1
    assert execution["mode_summary"]["dispatch_defer_reason_counts"] == {"OSError": 1}
    assert execution["recent_started"] == {"window_k": 4, "items": []}
    # execution_realization is report-only: the role sees the deferred count in its failure summary;
    # the deferral is queued work, so it is not a failure line.
    assert "execution_realization" not in shown
    summary = shown["execution_failure_summary"]
    assert summary["families"][candidate.method_family]["dispatch_deferred"] == 1
    history = execution["work_records"]["entries"]
    assert history[0]["state"] == "dispatch_deferred"
    assert history[0]["system_reason"] == dispatch.system_reason
    assert history[0]["current_status"] == "queued"
    assert [candidate.method_family, "dispatch_deferred", dispatch.system_reason, history[0]["route_id"],
            None, None] not in summary["recent"]["rows"]
    assert [raw[k] for k in ("recorded_gpu_h_total", "allocated_worker_gpu_h_total",
                             "charged_gpu_h_total")] == [5., 8., 10.]
    packed = packing.pack_request(body, "Single-owner evidence contract.",
                                  role=role, max_bytes=2_000_000)
    transmitted = json.loads(packed["validation_payload"])
    def keys(value):
        if isinstance(value, dict):
            return set(value).union(*(keys(child) for child in value.values()))
        if isinstance(value, list):
            return set().union(*(keys(child) for child in value))
        return set()
    for value in (body, raw, transmitted):
        assert not keys(value) & {"global_new_strict", "state_classifier_profile", "dispatch_realization"}

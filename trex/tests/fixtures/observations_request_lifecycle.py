"""Fixtures and helpers that ``test_observations_request_lifecycle.py`` shares with other test modules."""

import json
from dataclasses import replace
import pytest
from trex.af2_observation import file_sha256
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.identity import digest
from trex.observations import protocols
from trex.schemas import ActionCandidate
from trex.tests.fixtures.campaign_control import action, campaign
from trex.tests.fixtures.tranche_controller import bridge


R_ID, MOUSE_ID, LINK_ID = "esmfold2_complex_prediction", "mouse_af2_refold", "proton_energy_decomposition"


RUNTIME = {k: digest(k) for k in ("asset_digest", "environment_sha256", "plugin_source_sha256",
                                  "integration_sha256", "worker_sha256")}


def qualify(adapter, tmp_path, pid, *, status="qualified", **extra):
    spec = protocols.spec(pid)
    receipt = {"schema": protocols.QUALIFICATION_SCHEMA, "protocol_id": pid, "kind": spec["kind"], "status": status,
               "protocol_spec_sha256": protocols.spec_sha256(pid), "target_profile_sha256": digest(adapter.target_profile),
               "evaluator_profile_sha256": digest(adapter.evaluator), "reviewer": "fixture", "rationale": "fixture only",
               "source_files": protocols.source_hashes(protocols.DEFAULT_SOURCES[pid]), **extra}
    path = tmp_path / f"{pid}_{status}_qualification.json"
    path.write_text(json.dumps(receipt))
    return {"kind": spec["kind"], "qualification_receipt": str(path), "qualification_sha256": file_sha256(path)}


def campaign_agnostic(monkeypatch, protocol_ids=None):
    """The fixture campaign is target-frame: use the generic protocols without their
    binder-aligned campaign scope, so the request lifecycle is exercised unchanged."""
    real = protocols.bundle

    def bundle():
        value = real()
        for pid in (protocol_ids or [k for k, v in value["protocols"].items()
                                     if "campaign_observation_profile" in v and k != MOUSE_ID]):
            value["protocols"][pid] = {k: v for k, v in value["protocols"][pid].items()
                                       if k != "campaign_observation_profile"}
        return value
    monkeypatch.setattr(protocols, "bundle", bundle)


@pytest.fixture
def obs(campaign, tmp_path, monkeypatch):
    adapter, evidence = campaign
    candidate = next(c for c in adapter.archive.iter_records(ActionCandidate) if c.candidate_id == "g")
    adapter.observe_generation(candidate, cumulative_gpu_h=0., final=True)
    # The fixed fixture batch "g" (reserve_wave) records no method_family; decision episodes
    # take it from the archived ActionCandidate, no workaround.
    monkeypatch.setattr(protocols, "_adapter_registered", lambda family: True)
    campaign_agnostic(monkeypatch)
    adapter.config["campaign"]["observation_protocols"][R_ID] = {
        **qualify(adapter, tmp_path, R_ID, runtime_identity=RUNTIME), "attempt_cap_s": 600}
    return adapter, reproject(adapter, evidence)


def reproject(adapter, evidence):
    return replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={})))


def ref_of(evidence, local="r"):
    return next(r["ref"] for r in evidence.task_context["input_rows"] if r["ref"]["local_id"] == local)


def item(ref, pid=R_ID, kind="complex_prediction", rid="o1", **extra):
    return {"request_id": rid, "kind": kind, "protocol_id": pid, "input_ref": ref, **extra}


def request(evidence, items, rid):
    proposal = action(evidence, None, verb="evaluate_more", kind="batch", local="g")
    proposal["request_id"] = rid
    proposal["observation_requests"] = items
    return proposal


def admit(adapter, evidence, items, rid, decision):
    result = apply_actions(adapter, evidence.task_context, [request(evidence, items, rid)], [], decision_id=decision)
    return result.responses[rid]


def admitted(obs_fixture):
    adapter, evidence = obs_fixture
    entry = admit(adapter, evidence, [item(ref_of(evidence))], "r1", "d1")["observation_requests"][0]
    return adapter, entry["observation_id"]

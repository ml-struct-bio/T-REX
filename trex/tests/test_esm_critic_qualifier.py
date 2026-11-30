"""CPU driver-contract checks with a fake GPU/worker/parser; no native qualification."""
from dataclasses import replace
import json
import sys
from types import SimpleNamespace

import pytest

from trex.methods.evidence import evaluation_feedback
from trex.schemas import ResultRecord
from trex.tests.fixtures.evidence_methods import pdb_file, record


@pytest.mark.parametrize("family", ["esmfold2_full", "esmfold2_fast"])
@pytest.mark.parametrize("lost_evidence", [False, True])
def test_qualifier_checks_reduced_evidence_without_initial_role_input(
        tmp_path, monkeypatch, family, lost_evidence):
    from scripts import qualify_esm_critic as harness
    from trex import controller, evidence_reducer, planner, supervisor

    target = pdb_file(tmp_path / "target.pdb", binder=False)
    parent = pdb_file(tmp_path / "parent.pdb")
    output = tmp_path / "qualification"
    row = record("critic1", method_family=family,
                 target_id="esm_critic_qualification_target",
                 parent_ids=["launch1", "qualified_parent"], gpu_h=.25,
                 metrics={family + "_iptm": .81234567})
    row = replace(row, artifacts={**row.artifacts, "pdb_path": str(parent)},
                  bins={**row.bins, "critic_usage": "outer_loop_selection",
                        "held_out_evaluation": "false"})
    monkeypatch.setattr(sys, "argv", ["qualify", "--family", family,
        "--target-pdb", str(target), "--parent-pdb", str(parent), "--output", str(output)])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    clock = iter([1000., 1900.])
    monkeypatch.setattr(harness, "time", SimpleNamespace(time=lambda: next(clock)))
    process = SimpleNamespace(poll=lambda: 0)
    monkeypatch.setattr(harness, "subprocess", SimpleNamespace(
        check_output=lambda *a, **k: "fixture H100, driver", Popen=lambda *a, **k: process,
        STDOUT=-2))
    monkeypatch.setattr(harness, "wait_worker", lambda *a: (0, False))
    # Restore this global after the operator driver sets it, so other tests are isolated.
    monkeypatch.setattr(controller, "TARGET_PDB_PATH", controller.TARGET_PDB_PATH)

    protocol = {key: "fixture" for key in (
        "integration_sha256", "environment_sha256", "asset_digest",
        "worker_sha256", "plugin_source_sha256")}
    protocol["search_parameters"] = {"critic_usage": "outer_loop_selection"}

    def launch(context, *, qualification_smoke):
        assert qualification_smoke is True
        assert context.candidate.method_family == family
        context.output_root.mkdir()
        (context.output_root / "launch.json").write_text(json.dumps(
            {"protocol": protocol, "protocol_sha256": "fixture_protocol"}))
        return SimpleNamespace(output_dir=context.output_root, argv=["fake_worker"],
                               cwd=tmp_path, env={})

    monkeypatch.setattr(harness.adapters, "build_launch", launch)

    def parse_slot(slot, *, archive, **kwargs):
        if list(archive.iter_records(ResultRecord)):
            return 0
        archive.append(row)
        return 1

    monkeypatch.setattr(controller, "_parse_and_archive_slot", parse_slot)

    def unexpected_prompt(*args, **kwargs):
        raise AssertionError("Native qualification must not format initial role input")

    monkeypatch.setattr(planner, "build_evidence_for_prompt", unexpected_prompt)
    monkeypatch.setattr(supervisor, "build_user_prompt", unexpected_prompt)
    if lost_evidence:
        real_reduce = evidence_reducer.reduce_evidence
        monkeypatch.setattr(evidence_reducer, "reduce_evidence", lambda **kwargs:
            replace(real_reduce(**kwargs), independent_evaluations={}))

    assert harness.main() == (1 if lost_evidence else 0)
    report = json.loads((output / "report.json").read_text())
    assert "planner_supervisor_evidence_verified" not in report
    assert not report["canonical_su_claimed"]
    if lost_evidence:
        assert report["status"] == "failed"
        assert "EvidenceSummary lost or changed" in report["error"]
        assert not (output / "gpu_qualification.json").exists()
        assert not (output / "evidence.json").exists()
        return
    saved = json.loads((output / "evidence.json").read_text())
    assert saved == evaluation_feedback([row])
    assert saved["protocols"][0]["examples"][0]["model_metrics"] == row.metrics
    assert saved["protocols"][0]["recorded_gpu_h"] == .25
    assert "critic1" in saved["evidence_refs"]
    assert report["status"] == "passed" and report["llm_api_call_made"] is False
    assert report["restart_replay_idempotent"] is True
    assert report["worker_gpu_h"] == report["archived_gpu_h"] == .25
    receipt = json.loads((output / "gpu_qualification.json").read_text())
    assert receipt["status"] == "passed" and receipt["family"] == family
    assert receipt["evidence_report_sha256"] == harness.sha256(output / "report.json")
    assert "no campaign soak, role-input verification or LLM API call" in receipt["limitation"]

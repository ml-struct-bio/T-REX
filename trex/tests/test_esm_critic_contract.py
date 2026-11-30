"""Mocked CPU integration only; this does not qualify ESMFold2 on a GPU."""
from trex.methods.catalog import definition_for
import json
from dataclasses import replace

import pytest

from trex.backend_extensions import BackendLaunchContext
from trex.methods import adapters
from trex.methods.contracts import digest, sha256, write_json
from trex.methods.critic import CONTRACT, critic_policy
from trex.methods.evidence import evaluation_feedback
from trex.methods.worker import publish
from trex.schemas import TargetConstraint
from trex.tests.fixtures.evidence_methods import assert_current_feedback_lookup, candidate, completed, pdb_file


@pytest.mark.parametrize("family", ["esmfold2_full", "esmfold2_fast"])
@pytest.mark.parametrize("usage", ["evaluation_only", "outer_loop_selection"])
def test_opt_in_is_hashed_in_real_launch(monkeypatch, tmp_path, family, usage):
    runtime = {"python": "/env/python", "repo": "/repo", "revision": "sha",
               "hf_hub_cache": "/cache", "ccd_path": "/cache/ccd.pkl"}
    monkeypatch.setattr(adapters, "check_runtime", lambda *a, **k: (runtime, "assets"))
    monkeypatch.setattr(adapters, "environment_hash", lambda _: "fixture")
    target = pdb_file(tmp_path / "target.pdb", False)
    parent = pdb_file(tmp_path / "parent.pdb")
    ctx = BackendLaunchContext(
        candidate(family, config_delta={"critic_usage": usage}, parent_result_id="parent1"),
        tmp_path / "output", TargetConstraint("toy", "protein", chain_ids=["A"]),
        target, "0", (60, 120), parent_pdb=parent, parent_result_id="parent1")
    cmd = adapters.build_launch(ctx, qualification_smoke=True)
    launch = json.loads((cmd.output_dir / "launch.json").read_text())
    assert launch["protocol"]["search_parameters"]["critic_usage"] == usage
    assert critic_policy(launch)["usage"] == usage
    other = {**launch["protocol"], "search_parameters": {"critic_usage": "joint_gradient"}}
    assert digest(other) != launch["protocol_sha256"]
    with pytest.raises(ValueError, match="Unreviewed"):
        adapters.build_launch(replace(ctx, candidate=replace(ctx.candidate,
            config_delta={"critic_usage": "joint_gradient"})), qualification_smoke=True)


def enable_critic(completed, usage):
    root, launch, context = completed
    launch["protocol"] = {**launch["protocol"], "critic_contract": CONTRACT,
                          "search_parameters": {"critic_usage": usage}}
    launch["search_parameters"] = {"critic_usage": usage}
    launch["protocol_sha256"] = digest(launch["protocol"])
    write_json(root / "launch.json", launch)
    publish(root, launch, 0, "KG", root / "parent.pdb", {"iptm": .8}, {}, [])
    return root, launch, context


@pytest.mark.parametrize("usage", ["evaluation_only", "outer_loop_selection"])
def test_policy_survives_worker_parser_evidence(completed, usage):
    root, launch, context = enable_critic(completed, usage)
    row = replace(adapters.parse_output(root, context)[0], gpu_h=.25)
    assert row.bins["critic_usage"] == usage
    assert row.bins["held_out_evaluation"] == "false"
    assert not hasattr(row, "panel_ready") and "ipTM" not in row.metrics
    assessment = json.loads((root / "assessment_0.json").read_text())
    assert assessment["critic_policy"] == critic_policy(launch)
    summary = evaluation_feedback([row, row])
    group = summary["protocols"][0]
    assert group["recorded_gpu_h"] == .25
    assert "allocation_credit" not in summary
    assert "held_out_evaluation" not in group
    assert group["critic_usage"] == usage
    assert group["examples"][0]["model_metrics"] == {"esmfold2_full_iptm": .8}
    assert row.result_id in summary["evidence_refs"]
    assert "canonical_metrics" not in group["examples"][0]


def test_usage_and_species_are_not_pooled(completed):
    root, _, ctx = enable_critic(completed, "outer_loop_selection")
    row = adapters.parse_output(root, ctx)[0]
    evaluation = replace(row, result_id="evaluation", bins={**row.bins, "critic_usage": "evaluation_only"})
    mouse = replace(row, result_id="mouse", target_id="mouse")
    summary = evaluation_feedback([row, evaluation, mouse])
    assert len(summary["protocols"]) == 3


def test_rehashed_false_heldout_claim_is_rejected(completed):
    root, _, ctx = enable_critic(completed, "outer_loop_selection")
    report = json.loads((root / "assessment_0.json").read_text())
    report["critic_policy"]["held_out_evaluation"] = True
    write_json(root / "assessment_0.json", report)
    marker = json.loads((root / "completed_0000.json").read_text())
    marker["files"]["assessment_0.json"] = sha256(root / "assessment_0.json")
    write_json(root / "completed_0000.json", marker)
    with pytest.raises(ValueError, match="critic policy"):
        adapters.parse_output(root, ctx)


@pytest.mark.parametrize("usage", ["evaluation_only", "outer_loop_selection"])
def test_missing_or_failed_critic_does_not_make_good_or_bad_reward(completed, usage):
    root, _, ctx = enable_critic(completed, usage)
    row = replace(adapters.parse_output(root, ctx)[0], metrics={}, exit_status="nonzero_exit", gpu_h=.2)
    summary = evaluation_feedback([row])
    group = summary["protocols"][0]
    assert group["examples"] == [] and group["metrics"] == {}
    assert sum(group["failures"]["by_category"].values()) == 1 and group["recorded_gpu_h"] == .2
    assert "allocation_credit" not in summary


@pytest.mark.parametrize("usage", ["evaluation_only", "outer_loop_selection"])
def test_independent_evidence_reaches_planner_and_supervisor(completed, monkeypatch, usage):
    from trex.evidence_reducer import reduce_evidence
    from trex import planner, supervisor
    root, _, ctx = enable_critic(completed, usage)
    row = replace(adapters.parse_output(root, ctx)[0], gpu_h=.25)
    parent = replace(row, result_id="parent1", method_family="rfd4_proteina",
                     parent_ids=["native_launch"], metrics={"rfd4_proteina_iptm": .7}, gpu_h=0.)
    rows = [parent, row]
    evidence = reduce_evidence(
        tick_id="t1", target_id="toy", target_class="protein", elapsed_wall_h=1,
        remaining_wall_h=4, pending_children=0, recorded_gpu_h_total=.25,
        all_results=rows, window_results=rows, run_su_count=0, run_su_count_delta=0,
        duplicate_fraction=None, near_miss_count=0, top_bin_share=None)
    block = evaluation_feedback(rows)
    assert evidence.independent_evaluations == block
    [example] = block["protocols"][0]["examples"]
    assert example["parent_result_id"] == parent.result_id
    assert "canonical_metrics" not in example and "canonical_strict" not in example
    assert set(block["evidence_refs"]) == {parent.result_id, row.result_id}
    assert evidence.run_su_count == 0
    evidence = assert_current_feedback_lookup(root, rows, evidence, monkeypatch)
    for allowed in (planner._allowed_evidence_refs(evidence, []),
                    supervisor._allowed_evidence_refs(evidence, [], [])):
        assert {row.result_id, parent.result_id} <= allowed

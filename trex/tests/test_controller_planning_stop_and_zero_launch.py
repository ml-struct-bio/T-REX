"""Planning-stop reporting, zero-launch causes, Foldseek profile checks and the objective prompt.

A: a permanent planning stop exits 3 and the launch loop reports it, not "job done".
B: the selector's reason for a tick that launched nothing survives archive compaction,
   the tick summary and the controller log line.
C: Foldseek thresholds that disagree with a declared diversity profile fail at load.
D: the objective prompt does not name a goal.execution_scope field.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.tests.fixtures.campaign_entry_lifecycle import _restart_script
from trex.tests.fixtures.campaign_profiles_default_path_parity import CAMPAIGN_EXECUTION, _campaign, legacy  # noqa: F401 (fixture)

ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- A

def test_a_loop_exit_code_marks_a_permanent_planning_stop(capsys):
    from trex import controller
    assert controller._loop_exit_code(SimpleNamespace(llm_stop=None)) is None
    stopped = SimpleNamespace(llm_stop="planning_tick_errors: 10 consecutive planning-tick exceptions")
    assert controller._loop_exit_code(stopped) == controller.PLANNING_STOP_EXIT_CODE == 3
    assert "[planning_stop] exit 3: planning_tick_errors" in capsys.readouterr().out


def test_a_launch_loop_reports_planning_stop_reason_and_does_not_restart(tmp_path):
    import os
    import subprocess
    from trex import campaign_entry as ce
    from trex.tests.fixtures.campaign_entry_lifecycle import FAKE_CONTROLLER
    run = tmp_path / "run"
    (run / "logs").mkdir(parents=True)
    (run / "archive").mkdir()
    # The receipt _record_planning_stop writes (atomic_json: sorted keys, indent 2).
    (run / "archive" / "context_integrity_stop.json").write_text(json.dumps(
        {"observed_at": 1.0, "reason": "planning_tick_errors: 10 consecutive planning-tick exceptions",
         "scope": "planning and new generation stopped; admitted L drains", "status": "stopped"},
        indent=2, sort_keys=True) + "\n")
    fake = run / "fake_python"
    fake.write_text(FAKE_CONTROLLER)
    fake.chmod(0o755)
    script = run / "loop.sh"
    script.write_text("\n".join(["#!/bin/bash", "set -euo pipefail", f"RUN={run}", f"PY={fake}",
                                 *ce.controller_restart_lines(48.0)]) + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TREX_", "SLURM_", "CONTROLLER_"))}
    env.update(FAKE_EXITS="3", FAKE_RUN=str(run), CONTROLLER_RESTART_BACKOFF_S="0", SLURM_JOB_ID="42")
    done = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=60)
    calls = (run / "calls.log").read_text().splitlines()
    log = (run / "logs" / "controller_restarts.log").read_text()
    assert done.returncode == 3
    assert sum("trex.cli design" in c for c in calls) == 1
    assert "controller exit 3: planning stopped: planning_tick_errors: 10 consecutive" in log
    assert "not restarted" in log and "intentional end" not in log


def test_a_launch_loop_without_a_receipt_still_reports_the_stop(tmp_path):
    done, calls, log = _restart_script(tmp_path, "3")
    assert done.returncode == 3 and sum("trex.cli design" in c for c in calls) == 1
    assert "planning stopped: see the controller log" in log


# --------------------------------------------------------------------------- B

def test_archive_keeps_the_zero_launch_cause():
    from trex.live_tick import _compact_selector_debug_for_archive
    debug = {"source": "supervisor", "clamp_log": [], "quotas_final": {},
             "ranked_without_continue": ["c1", "c2"],
             "launch_rule": "ranked candidates with a continue action, global_rank order, at most dispatch_slots"}
    compact = _compact_selector_debug_for_archive(debug)
    assert compact["ranked_without_continue"] == ["c1", "c2"]
    assert compact["launch_rule"].startswith("ranked candidates with a continue action")
    stopped = _compact_selector_debug_for_archive(
        {"source": "supervisor", "stop_reason": "unverified_provider_identity"})
    assert stopped["stop_reason"] == "unverified_provider_identity"


def _summary(selector_debug):
    from trex.tick.summary import LiveTickSummaryRequest, build_live_tick_summary
    return build_live_tick_summary(LiveTickSummaryRequest(
        tick_id="tick001", target_id="t", evidence=SimpleNamespace(axis_stats={}),
        all_result_count=0, window_result_count=0, strict_total=0, strict_window=0,
        planner_output=SimpleNamespace(state_label="low_evidence", valid=True, abstain=False,
                                       fail_reason=None, cards=[]),
        planner_latency_seconds=1.0, candidates=[],
        supervisor_output=SimpleNamespace(valid=True, mode_mixture={}, candidate_decisions=[]),
        supervisor_latency_seconds=1.0,
        selector_debug={"source": "supervisor", "clamp_log": [], "quotas_final": {},
                        "raw_mixture": {}, "clamped_mixture": {}, **selector_debug},
        launches=[], fallback_reason=None))


def test_summary_and_log_name_the_zero_launch_cause():
    from trex.controller import _zero_approval_cause
    ranked = _summary({"ranked_without_continue": ["c1", "c2"]})
    assert ranked["selector"]["ranked_without_continue"] == ["c1", "c2"]
    assert _zero_approval_cause(ranked) == " (ranked without continue: 2)"
    stopped = _summary({"stop_reason": "no_new_authority_on_llm_failure_or_abstention"})
    assert _zero_approval_cause(stopped) == " (no_new_authority_on_llm_failure_or_abstention)"
    plain = _summary({})
    assert "stop_reason" not in plain["selector"] and "ranked_without_continue" not in plain["selector"]
    assert _zero_approval_cause(plain) == ""


# --------------------------------------------------------------------------- C

@pytest.mark.parametrize("policy", [{"foldseek_su_tm_score": 0.5},
                                    {"foldseek_collapse_tm_score": 0.8},
                                    {"foldseek_su_tm_score": 0.5, "foldseek_collapse_tm_score": 0.5}])
def test_declared_profile_rejects_other_foldseek_thresholds_at_load(tmp_path, legacy, policy):
    from trex.campaign.config import ConfigError, parse_campaign
    run = {"max_wall_hours": 2.5, "worker_gpus": [0, 1], "llm_gpu": None}
    with pytest.raises(ConfigError, match="tm_score_0_6 requires policy.foldseek_su_tm_score 0.6"):
        parse_campaign(_campaign(tmp_path, run=run, execution=CAMPAIGN_EXECUTION, llm={"profile": "opus5_v1"},
                                 policy=policy))


def test_declared_profile_values_still_load(tmp_path, legacy):
    from trex.campaign.config import parse_campaign
    run = {"max_wall_hours": 2.5, "worker_gpus": [0, 1], "llm_gpu": None}
    for policy in (None, {"foldseek_su_tm_score": 0.6, "foldseek_collapse_tm_score": 0.6}):
        config = parse_campaign(_campaign(tmp_path, run=run, execution=CAMPAIGN_EXECUTION,
                                          llm={"profile": "opus5_v1"}, policy=policy))
        assert (config.policy.foldseek_su_tm_score, config.policy.foldseek_collapse_tm_score) == (0.6, 0.6)


# --------------------------------------------------------------------------- D

def test_objective_prompt_does_not_name_the_removed_execution_scope_field():
    text = (ROOT / "trex" / "data" / "config" / "prompts" / "objective.yaml").read_text()
    assert "execution_scope" not in text
    assert "Follow the configured completion policy." in text

#!/usr/bin/env python3
"""Render the campaign-scoped LLM system prompts of the release campaign definitions.

The catalog snapshots (``scripts/all_prompts.py``) render each role without a campaign context.
A prepared campaign renders them with its own environment and context: objective and goal
standing, strict profile, tranche size, the explicit_explanation output section and the Proton
lane scope. This script renders the Planner and Supervisor system prompts from the checked-in
definitions the way the role calls build them before packing (``trex.planner.call_planner``,
``trex.supervisor.call_supervisor``). CPU only: no LLM call, archive or prepare. The selected
variant is materialized in a temporary operator copy of the definition. The packer later
appends the run's STATIC CONTEXT block, which is run data and is not rendered here.

Writes ``trex/tests/fixtures/snapshots/release/<name>.txt``; ``trex/tests/test_release_prompt_snapshots.py``
compares each with ``render(name)``.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = SOURCE_ROOT / "trex" / "tests" / "fixtures" / "snapshots" / "release"
REGENERATE = "python scripts/release_prompts.py"
CD45 = "examples/publication_campaign/campaign.yaml"
#: snapshot name -> (checked-in definition, its variant section; a goal-list file path is relative
#: to the checkout, an inline goal list is used as written).
SNAPSHOTS = {
    "cd45_suonly": (CD45, {"selected": "su_only"}),
    "cd45_goals": (CD45, {"selected": "target_goals", "target_goals": {"secondary_goals": [
        {"id": "human_affinity",
         "description": "Improve binding affinity against the specified human target construct"}]}}),
}
PROTON = "proton_pottsmpnn_redesign"


def _discovery() -> dict:
    """The catalog snapshots' pinned plugin discovery (scripts/all_prompts.py)."""
    spec = importlib.util.spec_from_file_location("trex_docs_all_prompts", SOURCE_ROOT / "scripts" / "all_prompts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.SNAPSHOT_DISCOVERY)


@contextlib.contextmanager
def _clean_environment():
    """No inherited TREX_* value while rendering; the process environment is restored afterwards."""
    saved = dict(os.environ)
    for name in [n for n in os.environ if n.startswith("TREX_")]:
        del os.environ[name]
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _operator_copy(base: Path, variant: dict, directory: Path) -> Path:
    """The definition as an operator copy outside the checkout (absolute inputs) with ``variant``."""
    import yaml
    raw = yaml.safe_load(base.read_text())
    for section, key in (("target", "constraint"), ("execution", "tranche_config_path"),
                         ("memory", "target_context_path")):
        raw[section][key] = str((base.parent / raw[section][key]).resolve())
    goals = (variant.get("target_goals") or {}).get("secondary_goals")
    if isinstance(goals, str):
        variant = {**variant, "target_goals": {**variant["target_goals"],
                                               "secondary_goals": str(SOURCE_ROOT / goals)}}
    raw["variant"] = variant
    path = directory / base.name
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def _proton_context(proton: dict, observation_profile: str) -> dict:
    """Start-of-run Proton fields the role prompts read: the proton block prepare freezes
    (``campaign_entry.select_proton``) and the runtime views of a new ledger derived from it."""
    from trex.campaign_entry import _decision_value
    from trex.proton import blinding
    from trex.proton.preparation import stage_b_mode
    from trex.proton.profiles import FROZEN_SHA256, campaign_profile
    block = {"solver_profile_sha256": FROZEN_SHA256[proton["solver_profile_id"]]}
    for key in ("prospective_tau_blinding", "geometry_admission_policy", "stage_b_preparation"):
        if key in proton:
            block[key] = _decision_value(proton[key])
    if block.get("stage_b_preparation") == "disabled":
        del block["stage_b_preparation"]
    if "tau_calibration" in proton:
        block["tau_calibration"] = proton["tau_calibration"]
    config = {"proton": block}
    policy = blinding.policy(config, observation_profile)
    # The prompt states "disabled by policy" or points to these context fields; a new ledger with an
    # enabled policy is blinded_pending_tau_freeze (blinding.status_of), any calibration state renders alike.
    return {"capabilities": {PROTON: {
                "desired_direction": campaign_profile(observation_profile, block)["desired_direction"],
                "parent_admission_policy": block.get("geometry_admission_policy")}},
            "ph_tau": {"blinding_status": "blinded_pending_tau_freeze" if policy["enabled"] else "disabled_by_policy",
                       "calibration": {"status": "enabled" if policy["calibration_panel"]["enabled"]
                                       else "disabled_by_policy"}},
            "parent_supply": {"stage_A_preparation": {"stage_B_preparation": stage_b_mode(config)}}}


def render(name: str) -> str:
    """The snapshot text of one release definition: both campaign roles' system prompts."""
    if str(SOURCE_ROOT) not in sys.path:
        sys.path.insert(0, str(SOURCE_ROOT))
    base, variant = SNAPSHOTS[name]
    with tempfile.TemporaryDirectory(prefix="trex-release-prompts-") as directory, _clean_environment():
        os.environ.update(_discovery())  # before the first import of the prompt modules
        from trex.campaign.config import parse_campaign
        from trex.campaign.variants import materialize
        from trex.campaign_objective import configured
        from trex.context_profiles import (SUPERVISOR_EXPLANATION,
                                           uses_explicit_explanation, uses_supervisor_explanation)
        from trex.evaluation_policy import is_default, prompt_thresholds, resolve
        from trex.planner import planner_system_prompt
        from trex.supervisor import supervisor_system_prompt
        from trex.target_context import ENV, load_context
        campaign = parse_campaign(materialize(_operator_copy(SOURCE_ROOT / base, variant, Path(directory))))
        execution = campaign.execution
        os.environ.update(execution.environment())
        context_path = campaign.memory.target_context_path
        os.environ.update({ENV: str(context_path), ENV + "_SHA256": load_context(context_path)[1],
                           ENV + "_TARGET_ID": json.loads(campaign.target.constraint.read_text())["target_id"]})
        # The fields of the projected campaign context that the system prompts read.
        policy = resolve(execution.canonical_observation_profile, execution.strict_thresholds)
        context = {"output_profile": execution.output_profile,
                   "evaluation_state": {"evaluation_tranche_size": execution.evaluation_tranche_size}}
        if not is_default(policy):
            context["resolved_evaluation_policy"] = policy.document()
        goal = configured()
        if goal is not None:
            context["goal"] = goal
        if PROTON in campaign.run.enabled_families:
            template = json.loads(Path(execution.tranche_config_path).read_text())
            context.update(_proton_context(template["proton"], execution.canonical_observation_profile))
        prompts = {
            "planner": prompt_thresholds(planner_system_prompt(
                compact_output=uses_explicit_explanation(execution.output_profile), campaign_context=context), policy),
            "supervisor": supervisor_system_prompt(
                compact_output=uses_supervisor_explanation(execution.output_profile),
                output_profile=execution.output_profile or SUPERVISOR_EXPLANATION, campaign_context=context)}
    from trex.method_view import merge_method_view
    context_labels = merge_method_view(context)
    chunks = [
        f"T-REX release campaign prompts: {name}",
        f"Definition: {base}; variant: {json.dumps(variant, sort_keys=True)}",
        f"Profiles: goal={execution.campaign_goal_profile} observation={execution.canonical_observation_profile} "
        f"context_preset={execution.context_preset} output={execution.output_profile}",
        f"Regenerate: {REGENERATE}",
        "Scope: the system prompts the Planner and Supervisor calls build before packing. The packer appends "
        "the run's STATIC CONTEXT block (reviewed priors, per-method descriptions and receipt notes, constant action schema, "
        "legends), which is run data and not shown; each call's transmitted text is its input_artifact.",
        "Campaign context fields read (not prompt text): " + json.dumps(context_labels, sort_keys=True),
        "",
    ]
    for role, text in prompts.items():
        chunks.extend(["=" * 88, role.upper(), "=" * 88,
                       "System prompt SHA256: " + hashlib.sha256(text.encode("utf-8")).hexdigest(), "",
                       "[SYSTEM PROMPT]", text.rstrip(), ""])
    return "\n".join(chunks).rstrip() + "\n"


def main() -> int:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for name in SNAPSHOTS:
        (SNAPSHOT_DIR / f"{name}.txt").write_text(render(name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

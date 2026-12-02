#!/usr/bin/env python3
"""Render the model-visible decision guidance texts into a checked-in fixture.

The Supervisor's ``task_context.decision_instruction`` without and with standby launches, the
Planner's standby instruction, and the generation budget guidance
(``decision_focus.affordable_options.resource_increment_gpu_h_scope``) are built by
``trex/execution/campaign_runtime.py``. They reach the models in the campaign context, not in a
system prompt, so the prompt snapshots do not show them. ``trex/tests/test_decision_guidance_snapshot.py``
compares this render with ``trex/tests/fixtures/snapshots/decision_guidance.txt``, so a change to
these texts shows up in review. CPU only: no LLM call, archive or prepare.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = SOURCE_ROOT / "trex" / "tests" / "fixtures" / "snapshots" / "decision_guidance.txt"
REGENERATE = "python scripts/decision_guidance_snapshot.py"
EXAMPLE = SOURCE_ROOT / "examples" / "publication_campaign"
#: Standby counts (twice the GPU workers): none without standby; one worker two; the README's four-worker layout eight.
STANDBY_SLOTS = (0, 2, 8)
#: Remaining GPU-h for the budget guidance: ample, the initial-tranche boundary, tight, none.
REMAINING_GPU_H = (20.0, 0.8, 0.35, 0.0)
RULE = "=" * 88


def render() -> str:
    """The fixture text: every rendered instruction under a header naming its inputs."""
    if str(SOURCE_ROOT) not in sys.path:
        sys.path.insert(0, str(SOURCE_ROOT))
    import yaml
    from trex.execution.campaign_runtime import (decision_instruction, generation_budget_guidance,
                                                 planner_decision_instruction)
    from trex.execution.tranches import MAX_ATTEMPTS
    template = json.loads((EXAMPLE / "common.template.json").read_text())
    campaign = yaml.safe_load((EXAMPLE / "campaign.yaml").read_text())
    tranche_size = int(campaign["execution"]["evaluation_tranche_size"])
    # The initial AF2 reservation per unique sequence, priced as decision_focus prices it.
    cap_s = template["common"]["canonical_evaluation_attempt_cap_s"]
    unit = cap_s / 3600 * MAX_ATTEMPTS
    chunks = [
        "T-REX decision guidance: model-visible instruction texts outside the system prompts",
        f"Regenerate: {REGENERATE}",
        "Source: trex/execution/campaign_runtime.py (decision_instruction, planner_decision_instruction, "
        "generation_budget_guidance); budget inputs from examples/publication_campaign "
        f"(canonical_evaluation_attempt_cap_s={cap_s}, "
        f"max attempts {MAX_ATTEMPTS}, evaluation_tranche_size={tranche_size}).",
        "",
    ]
    for slots in STANDBY_SLOTS:
        supervisor = decision_instruction(slots)
        planner = planner_decision_instruction(supervisor)
        chunks += [RULE, f"SUPERVISOR task_context.decision_instruction (standby_slots={slots})", RULE,
                   supervisor, "",
                   RULE, f"PLANNER task_context.decision_instruction (standby_slots={slots})", RULE,
                   planner if planner is not None else "(absent: without standby the Planner view has no "
                                                       "decision_instruction)", ""]
    for remaining in REMAINING_GPU_H:
        chunks += [RULE, "decision_focus.affordable_options.resource_increment_gpu_h_scope "
                         f"(remaining={remaining:g} GPU-h, initial AF2 unit={unit:g} GPU-h, "
                         f"evaluation_tranche_size={tranche_size}, two launch slots)", RULE,
                   generation_budget_guidance(remaining, unit, tranche_size, show_pair=True), ""]
    return "\n".join(chunks).rstrip() + "\n"


def main() -> int:
    SNAPSHOT.write_text(render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

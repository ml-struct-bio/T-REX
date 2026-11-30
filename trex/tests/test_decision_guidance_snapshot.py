"""The model-visible decision guidance outside the system prompts equals its checked-in render.

``task_context.decision_instruction`` (with and without standby) and the generation budget guidance
are in no prompt snapshot; this fixture makes a change to their text visible in review.
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("trex_decision_guidance_snapshot",
                                              ROOT / "scripts" / "decision_guidance_snapshot.py")
guidance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guidance)


def test_decision_guidance_snapshot_equals_the_render():
    assert guidance.SNAPSHOT.read_bytes() == guidance.render().encode("utf-8"), (
        f"{guidance.SNAPSHOT.relative_to(ROOT)} is stale; regenerate with {guidance.REGENERATE}")


def test_the_render_covers_both_standby_and_both_budget_branches():
    from trex.execution.campaign_runtime import RANKED_DECISION_INSTRUCTION, decision_instruction
    text = guidance.render()
    assert 0 in guidance.STANDBY_SLOTS and any(n > 0 for n in guidance.STANDBY_SLOTS)
    assert all(decision_instruction(n) in text for n in guidance.STANDBY_SLOTS)
    assert text.count(RANKED_DECISION_INSTRUCTION) == len(guidance.STANDBY_SLOTS)
    # Ample budget (the general guidance) and the exact-count branch at or below one initial tranche.
    assert "Size generation to the shared balance" in text and "Exact-count GPU methods" in text

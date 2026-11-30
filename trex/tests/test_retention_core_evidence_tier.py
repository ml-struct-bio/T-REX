"""Retention rows for the cumulative R/mouse evidence agree with the context ladder.

Retention rows for the cumulative R/mouse evidence follow the ``core_evidence`` step at
tier 38: the rows must follow the ladder, or ``retention_policy.ordered_steps`` raises at
import and every LLM call fails.
"""
from trex.llm import context_packing
from trex.llm import retention_policy as rp


def test_advisory_evidence_rows_use_the_ctx2_core_evidence_tier():
    rp.ordered_steps(context_packing.STEP_IMPLEMENTATIONS)  # one tier per step, every step implemented
    core_tier = {step: tier for tier, _, step in rp.classify("evidence").stages}["core_evidence"]
    assert core_tier == 38
    for path in ("evidence.advisory_prediction_designs", "evidence.advisory_mouse_designs"):
        rule = rp.classify(path)
        assert rule.disposition == rp.COMPACT
        assert {step: tier for tier, _, step in rule.stages} == {
            "evidence_summaries_4": 1, "evidence_summaries_0": 3, "core_evidence": core_tier}
    assert rp.classify("evidence.advisory_observation_summary").disposition == rp.KEEP
    assert "core_evidence" in dict(context_packing.STEPS)

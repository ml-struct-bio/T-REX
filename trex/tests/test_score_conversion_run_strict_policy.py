"""Strict-like priorities use the run's strict policy; call IDs are unique.

CPU-only. The default policy keeps the default strict thresholds.
"""
from types import SimpleNamespace

import pytest

from trex.evaluation_policy import record_binding, resolve
from trex.schemas import ResultRecord


def _native(family, metrics, *, policy=None):
    bins = record_binding(policy) if policy is not None else {}
    return ResultRecord("r", ["c"], "T", family,  metrics,   .01, "ok", bins=bins)


COMPLEXA = {"complexa_native_pLDDT": 87.0, "complexa_native_iPAE": .1, "complexa_native_binder_scRMSD": 1.0}
LOWER_PLDDT = resolve("canonical_af2_binder_aligned", {"pLDDT": 85.0})


@pytest.mark.parametrize("family,metrics", [("complexa_beam", COMPLEXA)])
def test_native_strict_like_follows_the_run_policy(family, metrics):
    from trex.score_conversion import native_strict_like_pending_score_conversion
    assert not native_strict_like_pending_score_conversion(_native(family, metrics))  # default: pLDDT >= 90
    assert native_strict_like_pending_score_conversion(_native(family, metrics, policy=LOWER_PLDDT))  # the run's lower pLDDT threshold applies


def test_llm_call_ids_are_unique_within_one_second(monkeypatch):
    from trex import live_tick
    monkeypatch.setattr(live_tick.time, "time", lambda: 1_790_000_000.25)
    kwargs = dict(tick_id="tick001", cfg_model="claude-cli/claude-opus-5", prompt_text="p", raw_text="",
                  valid=False, fail_reason="call_error:auth", abstain=False, fallback=False,
                  latency_s=0.1, usage={})
    first = live_tick._llm_call_record("planner", **kwargs)
    second = live_tick._llm_call_record("planner", **kwargs)
    assert first.call_id != second.call_id  # equal IDs would let auth health skip the re-ask

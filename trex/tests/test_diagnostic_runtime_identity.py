"""Pure diagnostic grouping preserves the actual evaluator scope (observation profile and protocol).

Synthetic measured rows exercise grouping only; no backend or SU qualification
is claimed. Their shared AF2 settings intentionally have one protocol hash.
"""
import json

import pytest

from trex.af2_protocol import protocol_hash, refilter_protocol
from trex.diagnostic_progress import progress_summary
from trex.schemas import ResultRecord

AF2_PROTOCOL_SHA256 = protocol_hash(refilter_protocol(
    "af2_refold", model_names=["model_1_multimer_v3"], num_recycles=3,
    use_initial_guess=True))
TARGET_ALIGNED = "canonical_af2_target_aligned"
BINDER_ALIGNED = "canonical_af2_binder_aligned"


def measurement(index, profile):
    bins = {"output_chain_identity": "verified", "scoring_protocol_status": "verified",
            "scoring_protocol_sha256": AF2_PROTOCOL_SHA256,
            "generation_launch_id": f"launch-{index}"}
    if profile is not None:
        bins["observation_profile"] = profile
    return ResultRecord(
        result_id=str(index), parent_ids=[f"launch-{index}"], target_id="one-target",
        method_family="structure_refilter" if profile is not None else "complexa_beam",
        metrics={"ipTM": 0.2 if index < 3 else 0.8}, 
         gpu_h=0.1, exit_status="ok", bins=bins,
        artifacts={"output_chain_map": json.dumps({"binder_chain": "B",
            "sequence_sha256": {"B": f"sequence-{index}"}})})


def progress(records):
    return progress_summary(records, {"3", "4", "5"},
        {"ipTM": (None, 0.7, "increase", 0.1)}, lambda row, axis: row.metrics.get(axis))


@pytest.mark.parametrize("profile", [None, TARGET_ALIGNED, BINDER_ALIGNED])
def test_same_actual_evaluator_scope_preserves_diagnostic_comparison(profile):
    rows = [measurement(index, profile) for index in range(6)]
    summary = progress(rows)
    assert summary["credit"] == 0.5
    assert summary["excluded_unverified_records"] == 0
    assert len(summary["strata"]) == 1
    assert summary["strata"][0]["source"] == [
        "one-target", rows[0].method_family, profile or "", AF2_PROTOCOL_SHA256]
    axis = summary["strata"][0]["axes"][0]
    assert axis["prior_trials"] == axis["recent_trials"] == 3
    assert axis["prior_median"] == 0.2 and axis["recent_median"] == 0.8


def test_distinct_af2_observation_profiles_do_not_merge_under_one_protocol_hash():
    rows = [measurement(index, TARGET_ALIGNED if index < 3 else BINDER_ALIGNED)
            for index in range(6)]
    assert len({row.method_family for row in rows}) == 1
    assert {row.bins["scoring_protocol_sha256"] for row in rows} == {AF2_PROTOCOL_SHA256}
    summary = progress(rows)
    assert summary["credit"] == 0.0
    assert len(summary["strata"]) == 2
    assert {row["source"][2] for row in summary["strata"]} == {TARGET_ALIGNED, BINDER_ALIGNED}
    assert all(axis["status"] == "insufficient_evidence"
               for row in summary["strata"] for axis in row["axes"])

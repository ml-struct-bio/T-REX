"""Independent-evaluation examples preserve the two existing selections and citations."""
from dataclasses import replace
import json
import pytest
from trex.methods.evidence import evaluation_feedback
from trex.af2_protocol import selected_observation_profile
from trex.campaign_profiles import CANONICAL_OBSERVATION_PROFILES, STRUCTURAL_BINDER_PROFILE
from trex.tests.fixtures.evidence_methods import record


def records():
    identity = {"output_chain_map": json.dumps({
        "binder_chain": "B", "sequence_sha256": {"B": "same-binder"}})}
    canonical = record("canonical", method_family="structure_refilter",
                       metrics={"pLDDT": 92., "iPAE": .1, "binder_scRMSD": 1.},
                       artifacts=identity)
    profile = selected_observation_profile()
    canonical = replace(canonical, bins={**canonical.bins,
        "observation_profile": profile if profile in CANONICAL_OBSERVATION_PROFILES else STRUCTURAL_BINDER_PROFILE,
        "canonical_primary": "true", "evaluation_status": "complete", "canonical_evaluation_class": "strict"})
    native = record("native", method_family="rfd4_proteina",
                    metrics={"rfd4_proteina_iptm": .7}, artifacts=identity)
    return canonical, native, identity


def test_pair_and_selection_share_one_complete_example():
    canonical, _, identity = records()
    row = record("evaluation", method_family="esmfold2_fast",
                 parent_ids=["launch", canonical.result_id],
                 metrics={"esmfold2_fast_iptm": .74}, gpu_h=.2, artifacts=identity)
    row = replace(row, bins={**row.bins, "critic_usage": "outer_loop_selection"})
    summary = evaluation_feedback([canonical, row, row])
    [group] = summary["protocols"]
    assert "paired_examples" not in group and "selection_observations" not in group
    assert group["examples"] == [{
        "evaluation_result_id": "evaluation", "parent_result_id": "canonical",
        "binder_sequence_sha256": "same-binder", "same_binder_sequence": True,
        "canonical_metrics": canonical.metrics, "canonical_strict": True,
        "model_metrics": {"esmfold2_fast_iptm": .74},
    }]
    assert group["completed_evaluations"] == group["paired_evaluation_count"] == 1
    assert group["recorded_gpu_h"] == .2
    assert summary["evidence_refs"] == ["canonical", "evaluation"]


@pytest.mark.parametrize("usage", ["evaluation_only", "outer_loop_selection"])
def test_union_keeps_all_six_distinct_examples_and_their_parents(usage):
    canonical, native, identity = records()
    rows = []
    # Earlier valid pairs survive the later unpaired measurement selection.
    for i in range(3):
        rows.append(record("paired" + str(i), method_family="esmfold2_fast",
                           parent_ids=["launch", canonical.result_id],
                           metrics={"esmfold2_fast_iptm": .6}, artifacts=identity))
    # Independent model values on native parents are selected only by the measurement selection.
    for i in range(3):
        rows.append(record("unpaired" + str(i), method_family="esmfold2_fast",
                           parent_ids=["launch", native.result_id],
                           metrics={"esmfold2_fast_iptm": .5 + i / 10},
                           artifacts=identity))
    rows = [replace(row, bins={**row.bins, "critic_usage": usage}) for row in rows]
    summary = evaluation_feedback([canonical, native, *rows])
    [group] = summary["protocols"]
    examples = {item["evaluation_result_id"]: item for item in group["examples"]}
    assert set(examples) == {row.result_id for row in rows}
    assert len(group["examples"]) == 6
    assert group["paired_evaluation_count"] == 3
    for i in range(3):
        paired = examples["paired" + str(i)]
        assert paired["canonical_metrics"] == canonical.metrics
        assert paired["parent_result_id"] == "canonical" and paired["model_metrics"] == rows[i].metrics
        unpaired = examples["unpaired" + str(i)]
        assert unpaired["parent_result_id"] == "native"
        assert "canonical_metrics" not in unpaired and "canonical_strict" not in unpaired
        assert unpaired["model_metrics"] == rows[3 + i].metrics
    assert set(summary["evidence_refs"]) == {"canonical", "native", *examples}


@pytest.mark.parametrize("defect", ["parent_target", "parent_sequence", "protocol", "identity"])
def test_unpaired_refs_require_verified_measurement_and_matching_parent(defect):
    _, parent, identity = records()
    row = record("evaluation", method_family="esmfold2_fast",
                 parent_ids=["launch", parent.result_id], metrics={"esmfold2_fast_iptm": .74},
                 gpu_h=.2, artifacts=identity)
    row = replace(row, bins={**row.bins, "critic_usage": "evaluation_only"})
    if defect == "parent_target":
        parent = replace(parent, target_id="other-target")
    elif defect == "parent_sequence":
        parent = replace(parent, artifacts={"output_chain_map": json.dumps({
            "binder_chain": "B", "sequence_sha256": {"B": "other-binder"}})})
    else:
        key = "scoring_protocol_status" if defect == "protocol" else "output_chain_identity"
        row = replace(row, bins={**row.bins, key: "unverified"})
    summary = evaluation_feedback([parent, row])
    [group] = summary["protocols"]
    assert group["recorded_gpu_h"] == .2
    if defect in {"protocol", "identity"}:
        assert group["examples"] == [] and summary["evidence_refs"] == []
        assert group["excluded_unverified"] == 1
    else:
        [example] = group["examples"]
        assert example["parent_result_id"] is None
        assert "canonical_metrics" not in example and "canonical_strict" not in example
        assert summary["evidence_refs"] == [row.result_id]


def test_all_protocol_groups_and_source_refs_survive_beyond_six():
    from trex.identity import digest
    _, parent, identity = records()
    protocols = sorted(digest({"fixture_protocol": i}) for i in range(7))
    order = protocols[1:] + protocols[:1]  # Latest record has the smallest hash.
    rows = [record("protocol_result" + str(i), method_family="esmfold2_fast",
                   parent_ids=["launch", parent.result_id],
                   metrics={"esmfold2_fast_iptm": .74}, artifacts=identity,
                   bins={"output_chain_identity": "verified", "scoring_protocol_status": "verified",
                         "scoring_protocol_sha256": protocol, "critic_usage": "evaluation_only"})
            for i, protocol in enumerate(order)]
    summary = evaluation_feedback([parent, *rows])
    assert len(summary["protocols"]) == 7
    assert [group["protocol_sha256"] for group in summary["protocols"]] == protocols
    assert set(summary["evidence_refs"]) == {parent.result_id, *(row.result_id for row in rows)}
    assert sum(group["completed_evaluations"] for group in summary["protocols"]) == 7


def test_sequence_count_names_distinguish_verified_breadth_and_metric_contributors():
    def evaluation(name, sequence, metrics):
        return record(name, method_family="esmfold2_fast", metrics=metrics,
                      artifacts={"output_chain_map": json.dumps({
                          "binder_chain": "B", "sequence_sha256": {"B": sequence}})})

    rows = [evaluation("R1", "A", {"esmfold2_fast_iptm": .8, "esmfold2_fast_plddt": 90.}),
            evaluation("R2", "A", {"esmfold2_fast_iptm": .6}),
            evaluation("R3", "B", {"esmfold2_fast_iptm": .6}),
            evaluation("R4", "C", {})]
    unverified = evaluation("R5", "D", {"esmfold2_fast_iptm": .99})
    rows.append(replace(unverified, bins={**unverified.bins, "output_chain_identity": "unverified"}))
    [group] = evaluation_feedback(rows)["protocols"]
    assert group["completed_evaluations"] == 5 and group["excluded_unverified"] == 1
    assert group["verified_sequence_count"] == 3
    assert group["metrics"]["esmfold2_fast_iptm"] == {
        "median_of_sequence_medians": pytest.approx(.65), "contributing_sequence_count": 2}
    assert group["metrics"]["esmfold2_fast_plddt"] == {
        "median_of_sequence_medians": 90., "contributing_sequence_count": 1}
    assert "unique_sequences" not in group
    assert all("unique_sequences" not in stats for stats in group["metrics"].values())


@pytest.mark.parametrize("defect", ["invalid_metric", "out_of_range", "label_conflict", "nonprimary",
                                    "incomplete", "missing_profile", "unverified_protocol", "missing_protocol", "failed"])
def test_unavailable_canonical_pair_retains_independent_measurement_and_real_parent(defect, monkeypatch):
    from copy import deepcopy
    from trex.schemas import to_jsonable
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", STRUCTURAL_BINDER_PROFILE)
    canonical, _, identity = records()
    if defect == "invalid_metric":
        canonical = replace(canonical, metrics={**canonical.metrics, "pLDDT": None})
    elif defect == "out_of_range":
        canonical = replace(canonical, metrics={**canonical.metrics, "pLDDT": 101.})
    elif defect == "failed":
        canonical = replace(canonical, exit_status="nonzero_exit")
    else:
        updates = {"label_conflict": {"canonical_evaluation_class": "valid_nonstrict"},
                   "nonprimary": {"canonical_primary": "false"},
                   "incomplete": {"evaluation_status": "incomplete"},
                   "missing_profile": {"observation_profile": None},
                   "unverified_protocol": {"scoring_protocol_status": "unverified"},
                   "missing_protocol": {"scoring_protocol_sha256": None}}
        canonical = replace(canonical, bins={**canonical.bins, **updates[defect]})
    row = record("evaluation", method_family="esmfold2_fast", parent_ids=["launch", canonical.result_id],
                 metrics={"esmfold2_fast_iptm": .8}, artifacts=identity, gpu_h=.2)
    raw = deepcopy([to_jsonable(canonical), to_jsonable(row)])
    summary = evaluation_feedback([canonical, row])
    [group] = summary["protocols"]
    assert group["paired_evaluation_count"] == 0 and "paired_canonical_evaluations" not in group
    assert group["completed_evaluations"] == group["verified_sequence_count"] == 1
    assert sum(group["failures"]["by_category"].values()) == group["excluded_unverified"] == 0
    assert group["recorded_gpu_h"] == .2
    assert group["metrics"]["esmfold2_fast_iptm"] == {
        "median_of_sequence_medians": .8, "contributing_sequence_count": 1}
    assert group["examples"] == [{"evaluation_result_id": row.result_id,
        "parent_result_id": canonical.result_id, "binder_sequence_sha256": "same-binder",
        "model_metrics": row.metrics}]
    assert summary["evidence_refs"] == [canonical.result_id, row.result_id]
    assert [to_jsonable(canonical), to_jsonable(row)] == raw


@pytest.mark.parametrize("metrics", [{}, {"esmfold2_fast_iptm": None},
                                     {"esmfold2_fast_iptm": True}, {"esmfold2_fast_iptm": float("nan")}])
def test_missing_usable_model_value_is_not_a_comparison_pair(metrics, monkeypatch):
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", STRUCTURAL_BINDER_PROFILE)
    canonical, _, identity = records()
    row = record("evaluation", method_family="esmfold2_fast", parent_ids=["launch", canonical.result_id],
                 metrics=metrics, artifacts=identity, gpu_h=.2)
    [group] = evaluation_feedback([canonical, row])["protocols"]
    assert group["paired_evaluation_count"] == 0
    assert group["completed_evaluations"] == group["verified_sequence_count"] == 1
    assert group["metrics"] == {} and group["examples"] == []
    assert group["recorded_gpu_h"] == .2


@pytest.mark.parametrize("strict,model_value", [(True, .8), (False, .8), (True, 0.)])
def test_pair_uses_valid_canonical_evidence_without_strict_or_model_quality_gate(strict, model_value, monkeypatch):
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", STRUCTURAL_BINDER_PROFILE)
    canonical, _, identity = records()
    if not strict:
        canonical = replace(canonical, metrics={"pLDDT": 85., "iPAE": .3, "binder_scRMSD": 1.7},
                            bins={**canonical.bins, "canonical_evaluation_class": "valid_nonstrict"})
    row = record("evaluation", method_family="esmfold2_fast", parent_ids=["launch", canonical.result_id],
                 metrics={"esmfold2_fast_iptm": model_value}, artifacts=identity)
    [group] = evaluation_feedback([canonical, row])["protocols"]
    assert group["paired_evaluation_count"] == 1
    assert group["examples"][0]["canonical_strict"] is strict
    assert group["examples"][0]["canonical_metrics"] == canonical.metrics
    assert group["examples"][0]["model_metrics"] == row.metrics


def test_pair_count_is_cumulative_records_not_unique_binders_or_example_length(monkeypatch):
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", STRUCTURAL_BINDER_PROFILE)
    canonical, _, identity = records()
    rows = [record("evaluation" + str(i), method_family="esmfold2_fast",
                   parent_ids=["launch", canonical.result_id], metrics={"esmfold2_fast_iptm": .8},
                   artifacts=identity) for i in range(8)]
    [group] = evaluation_feedback([canonical, *rows, rows[-1]])["protocols"]
    assert group["paired_evaluation_count"] == group["completed_evaluations"] == 8
    assert group["verified_sequence_count"] == 1 and len(group["examples"]) == 3


def test_pair_never_substitutes_a_later_canonical_parent(monkeypatch):
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", STRUCTURAL_BINDER_PROFILE)
    canonical, native, identity = records()
    row = record("evaluation", method_family="esmfold2_fast",
                 parent_ids=["launch", native.result_id, canonical.result_id],
                 metrics={"esmfold2_fast_iptm": .8}, artifacts=identity)
    [group] = evaluation_feedback([canonical, native, row])["protocols"]
    assert group["paired_evaluation_count"] == 0
    assert group["examples"][0]["parent_result_id"] == native.result_id
    assert "canonical_metrics" not in group["examples"][0]


@pytest.mark.parametrize("threshold,strict", [(80., True), (95., False)])
def test_pair_uses_the_parents_recorded_policy_without_new_thresholds(threshold, strict, monkeypatch):
    from trex.evaluation_policy import record_binding, resolve
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", STRUCTURAL_BINDER_PROFILE)
    canonical, _, identity = records()
    policy = resolve(STRUCTURAL_BINDER_PROFILE, {"pLDDT": threshold})
    canonical = replace(canonical, bins={**canonical.bins, **record_binding(policy),
        "canonical_evaluation_class": "strict" if strict else "valid_nonstrict"})
    row = record("evaluation", method_family="esmfold2_fast", parent_ids=["launch", canonical.result_id],
                 metrics={"esmfold2_fast_iptm": .8}, artifacts=identity)
    [group] = evaluation_feedback([canonical, row])["protocols"]
    assert group["paired_evaluation_count"] == 1
    assert group["examples"][0]["canonical_strict"] is strict

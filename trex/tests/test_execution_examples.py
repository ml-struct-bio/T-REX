"""Physical execution examples preserve attribution and exact raw snapshot sources."""
from dataclasses import replace
import json
import pytest
from trex.execution_examples import build
from trex.identity import RecordRef, EvidenceSnapshot, digest
from trex.schemas import ResultRecord, to_jsonable
ORIGIN = "00000000-0000-0000-0000-000000000001"
FAMILY = "complexa_best_of_n"

@pytest.fixture(autouse=True)
def profile(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    monkeypatch.delenv("TREX_CANONICAL_OBSERVATION_PROFILE", raising=False)

def rec(rid, key=None, parent=None, cluster="su-1", config=None, cost=.1, failure=None, **extra):
    bins = {"observation_profile": "canonical_af2_target_aligned", **extra}
    if key:
        bins["worker_launch_key"] = key
    if config is not None:
        bins["effective_launch_config"] = json.dumps({"effective_config": config})
    if parent:
        bins.update(refilter_source=parent, refilter_role="canonical_score_conversion",
                    evaluation_status="complete", canonical_primary="true", canonical_evaluation_class="strict")
        if cluster is not None:
            bins["foldseek_su"] = cluster
    if failure:
        bins.update(failure_category=failure, failure_certainty="observed_signature",
                    failure_phase="backend_execution", failure_excerpt=f"{failure} fixture")
    metrics = {"pLDDT": 92., "iPAE": .15, "binder_scRMSD": 1.} if parent else {}
    return ResultRecord(rid, [], "target", "structure_refilter" if parent else FAMILY,
                         metrics,   cost, "nonzero_exit" if failure else "ok",
                        bins, {} if failure else {"pdb_path": f"/recorded/{rid}.pdb"})

def run(raw, classified=None, **kwargs):
    original = [(RecordRef(ORIGIN, "result", r.result_id, digest(to_jsonable(r))), to_jsonable(r)) for r in raw]
    receipts, families = build(ORIGIN, original, raw if classified is None else classified, {}, **kwargs)
    return EvidenceSnapshot(original + receipts), receipts, families

def rows(families):
    return {r["execution"]["worker_launch_key"]: r for r in families[FAMILY]["examples"]}

def test_native_eval_grouping_cost_config_and_exact_snapshot():
    raw = [rec("R1", "A", config={"samples": 8}, cost=.3),
           rec("R2", "A", config={"samples": 8}, cost=.4),
           rec("E1", "eval", parent="R1", config={"recycles": 3}, cost=.2)]
    snapshot, _, families = run(raw)
    ex = rows(families)["A"]
    assert len(rows(families)) == 1
    assert ex["configuration"] == {"status": "recorded", "value": {"effective_config": {"samples": 8}}}
    assert ex["outcomes"]["output_records"] == 2
    assert ex["outcomes"]["strict_records"] == ex["outcomes"]["owned_su"] == 1
    assert ex["costs"]["recorded_native_gpu_h"] == pytest.approx(.7)
    assert ex["costs"]["recorded_canonical_eval_gpu_h"] == pytest.approx(.2)
    body = snapshot.resolve(RecordRef.from_json(ex["detail_ref"]))
    assert {r["local_id"] for r in body["source_refs"]} == {"R1", "R2", "E1"}
    for ref in body["source_refs"]:
        assert snapshot.resolve(RecordRef.from_json(ref))["result_id"] == ref["local_id"]
    with pytest.raises(ValueError, match="revision"):
        snapshot.resolve(RecordRef.from_json({**ex["detail_ref"], "row_sha256": digest("wrong")}))

def test_same_config_different_workers_and_unknown_workers_do_not_merge():
    raw = [rec("R1", "A", config={"samples": 8}), rec("R2", "B", config={"samples": 8}),
           rec("U1", config={"samples": 8}), rec("U2", config={"samples": 8})]
    _, _, families = run(raw)
    examples = families[FAMILY]["examples"]
    assert len(examples) == 4
    unknown = [r for r in examples if r["execution"]["worker_launch_key"] is None]
    assert len(unknown) == 2
    assert all(r["execution"]["identity_status"] == "unavailable" for r in unknown)

@pytest.mark.parametrize("status", ["ok", "cached_ok"])
def test_global_duplicate_su_owner(status):
    raw = [rec("R1", "A"), rec("R2", "B"),
           rec("E1", "eval1", parent="R1"), rec("E2", "eval2", parent="R2")]
    _, _, families = run(raw, su_status=status)
    ex = rows(families)
    assert ex["A"]["outcomes"]["owned_su"] == 1
    assert ex["B"]["outcomes"]["strict_records"] == 1
    assert ex["B"]["outcomes"]["owned_su"] == 0
    assert "su" not in ex["B"]["selected_for"]

def test_missing_su_key_does_not_become_su():
    _, _, families = run([rec("R", "A"), rec("E", "eval", parent="R", cluster=None)])
    ex = rows(families)["A"]
    assert ex["outcomes"]["strict_records"] == ex["outcomes"]["strict_without_su_key"] == 1
    assert ex["outcomes"]["owned_su"] in (0, None)
    assert "su" not in ex["selected_for"]

def test_hidden_first_owner_does_not_transfer_credit_or_sources():
    hidden = [rec("H", "hidden-worker"), rec("HE", "hidden-eval", parent="H")]
    raw = [rec("R", "A"), rec("E", "eval", parent="R")]
    snapshot, receipts, families = run(raw, hidden + raw)
    ex = rows(families)["A"]
    assert ex["outcomes"]["owned_su"] in (0, None) and "su" not in ex["selected_for"]
    payload = json.dumps([families, receipts], default=lambda x: x.to_dict())
    assert "hidden-worker" not in payload and '"HE"' not in payload
    assert {r["local_id"] for r in snapshot.resolve(RecordRef.from_json(ex["detail_ref"]))["source_refs"]} == {"R", "E"}

@pytest.mark.parametrize("change", [{"metrics": {"pLDDT": 99.}}, {"gpu_h": 12.},
                                    {"artifacts": {"pdb_path": "/different.pdb"}}])
def test_classification_mismatch_preserves_raw_cost_and_withholds_credit(change):
    raw = [rec("R", "A"), rec("E", "eval", parent="R", cost=.2)]
    _, _, families = run(raw, [raw[0], replace(raw[1], **change)])
    ex = rows(families)["A"]
    assert ex["outcomes"]["classification_unavailable_records"] >= 1
    assert ex["outcomes"]["owned_su"] in (0, None) and "su" not in ex["selected_for"]
    assert ex["costs"]["recorded_canonical_eval_gpu_h"] == pytest.approx(.2)

@pytest.mark.parametrize("field,value", [("worker_launch_key", "wrong-worker"),
                                        ("canonical_primary", "false"), ("canonical_evaluation_class", "fail"),
                                        ("evaluation_status", "incomplete")])
def test_classifier_cannot_rewrite_raw_execution_or_eligibility(field, value):
    raw = [rec("R", "A"), rec("E", "eval", parent="R")]
    changed = replace(raw[1], bins={**raw[1].bins, field: value})
    _, _, families = run(raw, [raw[0], changed])
    ex = rows(families)["A"]
    assert ex["outcomes"]["classification_unavailable_records"] >= 1
    assert ex["outcomes"]["owned_su"] in (0, None) and "su" not in ex["selected_for"]

def test_transient_bins_keep_original_hash():
    raw = [rec("R", "A"), rec("E", "eval", parent="R", cluster=None)]
    classified = [raw[0], replace(raw[1], bins={**raw[1].bins, "foldseek_su": "current"})]
    snapshot, _, families = run(raw, classified)
    ex = rows(families)["A"]
    assert ex["outcomes"]["owned_su"] == 1
    refs = snapshot.resolve(RecordRef.from_json(ex["detail_ref"]))["source_refs"]
    ref = next(r for r in refs if r["local_id"] == "E")
    assert ref["row_sha256"] == digest(to_jsonable(raw[1]))
    assert ref["row_sha256"] != digest(to_jsonable(classified[1]))

def test_delayed_af2_recency_and_union():
    _, _, families = run([rec("old", "old-worker"), rec("new", "new-worker"),
                          rec("E", "eval", parent="old")], counts={"recent": 1, "failure": 0, "su": 1})
    ex = rows(families)
    assert ex["new-worker"]["selected_for"] == ["recent"]
    assert ex["old-worker"]["selected_for"] == ["su"]
    _, _, families = run([rec("R", "A"), rec("E", "eval", parent="R"), rec("F", "A", failure="oom")])
    assert len(rows(families)) == 1
    assert set(rows(families)["A"]["selected_for"]) == {"recent", "failure", "su"}

def test_four_failure_executions_not_four_failure_records():
    raw = [rec(f"F{i}", f"W{i}", failure="oom", config={"batch": i + 1}) for i in range(6)]
    raw.append(rec("F5-parser", "W5", failure="parser", config={"batch": 6}))
    _, _, families = run(raw, counts={"recent": 0, "failure": 4, "su": 0})
    ex = rows(families)
    assert set(ex) == {"W2", "W3", "W4", "W5"}
    assert families[FAMILY]["available"]["failure"] == 6
    assert ex["W5"]["failure"]["category"] == "parser"
    for i in range(2, 6):
        assert ex[f"W{i}"]["failure"]["execution"]["configuration"]["effective_config"] == {"batch": i + 1}

@pytest.mark.parametrize("value,status", [(None, "missing"), ("{bad", "invalid"), ('{"n":NaN}', "invalid")])
def test_unknown_config_is_not_borrowed(value, status):
    raw = [rec("R1", "A", config={"batch": 8}), rec("R2", "B")]
    if value is not None:
        raw[1] = replace(raw[1], bins={**raw[1].bins, "effective_launch_config": value})
    _, _, families = run(raw)
    assert rows(families)["B"]["configuration"] == {"status": status, "value": None}

def test_accounting_only_cost_and_operator_interrupt_exclusion():
    raw = [rec("R", "A", cost=.2), rec("account", "A", cost=.4, accounting_only="1"),
           rec("operator", "B", failure="operator_interrupt")]
    _, _, families = run(raw)
    ex = rows(families)
    assert ex["A"]["costs"]["recorded_native_gpu_h"] == pytest.approx(.6)
    assert ex["A"]["outcomes"]["output_records"] == 1
    assert ex["B"]["failure"] is None and "failure" not in ex["B"]["selected_for"]

@pytest.mark.parametrize("status", ["pending", "failed"])
def test_unavailable_su_is_unknown(status):
    _, _, families = run([rec("R", "A"), rec("E", "eval", parent="R")], su_status=status)
    ex = rows(families)["A"]
    assert ex["outcomes"]["strict_records"] == 1
    assert ex["outcomes"]["owned_su"] is None and "su" not in ex["selected_for"]

def test_missing_classified_pool_does_not_certify_su():
    raw = [rec("R", "A"), rec("E", "eval", parent="R")]
    original = [(RecordRef(ORIGIN, "result", r.result_id, digest(to_jsonable(r))), to_jsonable(r)) for r in raw]
    _, families = build(ORIGIN, original, None, {})
    ex = rows(families)["A"]
    assert ex["outcomes"]["owned_su"] is None and "su" not in ex["selected_for"]

def test_clean_launch_with_an_accounting_only_tail_has_no_failure_and_keeps_its_cost():
    # The controller's accounting tail of a clean completion: no artifacts, accounting_only, no failure category.
    tail = replace(rec("T1", "A", cost=5.7e-5, accounting_only="1"), exit_status="no_artifacts", artifacts={})
    raw = [rec("R1", "A", cost=.3), rec("R2", "A", cost=.4), tail]
    _, _, families = run(raw)
    ex = rows(families)["A"]
    assert ex["failure"] is None
    assert ex["outcomes"]["failure_records"] == 0
    assert "failure" not in ex["selected_for"]
    assert ex["outcomes"]["native_exit_status_counts"] == {"ok": 2, "no_artifacts": 1}
    assert ex["costs"]["recorded_native_gpu_h"] == pytest.approx(.3 + .4 + 5.7e-5)
    assert ex["costs"]["missing_cost_records"] == 0

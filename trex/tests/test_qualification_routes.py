"""The same qualification gates apply to every generation/redesign family."""
import hashlib
import json
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from scripts.qualification_routes import canonical_ready, complete_route, restore_native
from trex.af2_protocol import annotate_native_result, refilter_protocol
from trex.archive import Archive
from trex.refilter_roles import CANONICAL_SCORE_CONVERSION
from trex.tests.fixtures.evidence_methods import candidate, record

FAMILIES = ("complexa_beam", "complexa_best_of_n", "complexa_fk_steering", "complexa_mcts",
            "bindcraft2", "boltzgen", "guideflip", "esmfold2_design",
            "proteinmpnn_redesign")


@pytest.mark.parametrize("quota,n,expected", [(8, 24, 8), (16, 24, 16), (8, 3, 3), (None, 24, 16)])
def test_canonical_selection_preserves_order_and_unique_quota(monkeypatch, quota, n, expected):
    from scripts.qualification_routes import canonical_inputs
    from trex.methods import contracts
    native = [replace(record(str(i)), artifacts={"pdb_path": f"/{i // 2}.pdb"}) for i in range(2 * n)]
    monkeypatch.setattr(contracts, "complex_identity", lambda path, target: {"binder_sequence": path.stem})
    config = None if quota is None else {"evaluation_tranche_size": quota}
    selected = canonical_inputs(native, "target", evaluation_config=config)
    assert [row.result_id for row in selected] == [str(2 * i) for i in range(expected)]
    assert len(native) == 2 * n


@pytest.mark.parametrize("quota", [0, -1, True, 1.5, 1025])
def test_bad_quota_rejected_before_coordinate_reads(monkeypatch, quota):
    from scripts.qualification_routes import canonical_inputs
    from trex.methods import contracts
    def unexpected(*args):
        pytest.fail("Invalid quota reached coordinate processing")
    monkeypatch.setattr(contracts, "complex_identity", unexpected)
    with pytest.raises(ValueError):
        canonical_inputs([record("a")], "target", evaluation_config={"evaluation_tranche_size": quota})


def scored(rid="af2", **kwargs):
    row = record(rid, method_family="structure_refilter", parent_ids=["score", "native"],
                 metrics={"pLDDT": 50., "iPAE": .9, "binder_scRMSD": 40.})
    return replace(row, bins={**row.bins, "scoring_protocol_id": "af2_refold"}, **kwargs)


def full(parent="af2", **kwargs):
    row = record("full", method_family="esmfold2_full", parent_ids=["eval", parent],
                 metrics={"esmfold2_full_iptm": .2})
    return replace(row, bins={**row.bins, "evaluation_status": "completed"}, **kwargs)


def score_job(parent="native", **kwargs):
    return candidate("structure_refilter", candidate_id="score", parent_result_id=parent,
                     refilter_role=CANONICAL_SCORE_CONVERSION, **kwargs)


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_runs_required_canonical_then_independent(family):
    native = record("native", method_family=family, metrics={"native_pLDDT": 99.})
    jobs = [score_job()]
    calls = []

    def run(job, round_id):
        calls.append((job.method_family, round_id))
        if job.method_family == "structure_refilter":
            jobs.append(candidate("esmfold2_full", parent_result_id="af2"))
            return [scored()]
        return [full()]

    canonical, independent, route = complete_route([native], lambda: jobs, run, protocol="af2_refold")
    assert calls == [("structure_refilter", 2), ("esmfold2_full", 3)]
    assert route["canonical_route"] == "canonical_followup"
    assert canonical[0].metrics["pLDDT"] == 50.  # software pass does not require SU
    assert independent[0].method_family == "esmfold2_full"


def test_verified_native_avoids_duplicate_af2_without_skipping_full():
    native = scored("native", method_family="complexa_best_of_n")
    jobs = [candidate("esmfold2_full", parent_result_id="native")]
    calls = []

    def run(job, round_id):
        calls.append(job.method_family)
        return [full("native")]

    _, _, route = complete_route([native], lambda: jobs, run, protocol="af2_refold")
    assert calls == ["esmfold2_full"]
    assert route["canonical_route"] == "verified_native"


@pytest.mark.parametrize("key,value", [("pLDDT", float("nan")), ("iPAE", float("inf")),
    ("binder_scRMSD", -1), ("pLDDT", True), ("pLDDT", 101), ("iPAE", 1.1), ("iPAE", None)])
def test_canonical_gate_rejects_invalid_units_or_values(key, value):
    row = scored()
    assert not canonical_ready(replace(row, metrics={**row.metrics, key: value}), "af2_refold")


@pytest.mark.parametrize("changes", [
    {"scoring_protocol_status": "missing_or_mismatched"},
    {"scoring_protocol_id": "af2_legacy_refold"}, {"output_chain_identity": "unresolved"},
    {"needs_canonical_score_conversion": "1"},
])
def test_metric_values_alone_never_establish_verified_canonical(changes):
    row = scored()
    assert not canonical_ready(replace(row, bins={**row.bins, **changes}), "af2_refold")


@pytest.mark.parametrize("wrong_parent,wrong_role", [(True, False), (False, True)])
def test_missing_or_wrong_canonical_candidate_fails(wrong_parent, wrong_role):
    job = score_job()
    if wrong_parent:
        job = replace(job, parent_result_id="other")
    if wrong_role:
        job = replace(job, refilter_role="parent_model_refold")
    with pytest.raises(RuntimeError, match="did not queue"):
        complete_route([record("native")], lambda: [job], lambda *_: [], protocol="af2_refold")


@pytest.mark.parametrize("bad", ["parent", "protocol", "canonical_leak", "incomplete"])
def test_independent_stage_is_not_accepted_just_because_process_exits(bad):
    row = full("native")
    if bad == "parent":
        row = replace(row, parent_ids=["eval", "other"])
    if bad == "protocol":
        row = replace(row, bins={**row.bins, "scoring_protocol_status": "unverified"})
    if bad == "canonical_leak":
        row = replace(row, metrics={"pLDDT": 99.})
    if bad == "incomplete":
        row = replace(row, bins={**row.bins, "evaluation_status": "started"})
    with pytest.raises(RuntimeError, match="Independent evaluation"):
        complete_route([scored("native")],
                       lambda: [candidate("esmfold2_full", parent_result_id="native")],
                       lambda *_: [row], protocol="af2_refold")


def test_lineage_selection_is_not_quality_cherry_picking():
    low = scored("a")
    high = replace(scored("z"), metrics={"pLDDT": 99., "iPAE": .01, "binder_scRMSD": .1})
    _, _, route = complete_route([high, low],
        lambda: [candidate("esmfold2_full", parent_result_id="a")],
        lambda *_: [full("a")], protocol="af2_refold")
    assert route["selected_native_result_id"] == "a"
    assert route["qualified_lineages"] == 1 and not route["all_native_outputs_evaluated"]


def test_temporary_af2_receipt_cannot_certify_final_generator_structure(tmp_path, monkeypatch):
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    final = tmp_path / "final.pdb"
    final.write_text("final structure")
    temporary = tmp_path / "temp_sample.pdb"
    temporary.write_text("temporary reward structure")
    directory = tmp_path / "af2_protocol_receipts"
    directory.mkdir()
    (directory / (hashlib.sha256(str(temporary).encode()).hexdigest() + ".json")).write_text(json.dumps({
        "candidate_id": "candidate1", "launch_protocol_id": "p", "timestamp": time.time(),
        "actual": refilter_protocol("af2_refold", model_names=["model_1_multimer_v3"],
                                    num_recycles=3, use_initial_guess=True),
        "pdb_sha256": hashlib.sha256(temporary.read_bytes()).hexdigest(),
        "backprop": False, "use_initial_atom_pos": False,
    }))
    slot = SimpleNamespace(cand=candidate("complexa_best_of_n"), launched_at=time.time()-1,
        proc=SimpleNamespace(_trex_progress_path=tmp_path / "trex_progress.jsonl", _trex_progress_protocol_id="p"))
    result = annotate_native_result(slot, replace(scored(), artifacts={"pdb_path": str(final)}))
    assert result.bins["needs_canonical_score_conversion"] == "1"
    assert "pLDDT" not in result.metrics and "unverified_pLDDT" in result.metrics


@pytest.mark.parametrize("bad", [None, "native_passed", "running", "timeout", "target", "missing_result"])
def test_native_resume_preserves_source_and_rejects_incomplete_evidence(tmp_path, bad):
    source = tmp_path / "source"
    archive = Archive(source / "archive")
    pdb = tmp_path / "native.pdb"
    pdb.write_text("fixture")
    archive.append(candidate("complexa_best_of_n", candidate_id="native_launch"))
    archive.append(record("native", method_family="complexa_best_of_n", parent_ids=["native_launch"],
                          artifacts={"pdb_path": str(pdb)}))
    expected = {"family": "complexa_best_of_n", "target_id": "toy", "target_sha256": "hash",
                "hotspots_author": [], "config_delta": {}}
    prior = {**expected, "status": "failed", "stages": [{"family": "complexa_best_of_n",
        "candidate": "native_launch", "returncode": 0, "timeout": False,
        "restart_replay_idempotent": True, "worker_gpu_h": .1, "archived_gpu_h": .1,
        "result_ids": ["native"]}]}
    if bad == "native_passed": prior["status"] = "native_passed"
    if bad == "running": prior["status"] = "started"
    if bad == "timeout": prior["stages"][0]["timeout"] = True
    if bad == "target": prior["target_sha256"] = "wrong"
    if bad == "missing_result": prior["stages"][0]["result_ids"] = ["absent"]
    (source / "report.json").write_text(json.dumps(prior))
    before = (source / "archive/result_records.jsonl").read_bytes()
    destination = Archive(tmp_path / "destination")
    if bad and bad != "native_passed":
        with pytest.raises(ValueError):
            restore_native(source, destination, expected)
        assert list(destination.iter_records(type(record("test")))) == []
    else:
        native, stage, audit = restore_native(source, destination, expected)
        assert [r.result_id for r in native] == ["native"]
        assert stage["cost_scope"] == "historical_native_cost_not_new_compute"
        assert not audit["native_worker_reexecuted"]
    assert (source / "archive/result_records.jsonl").read_bytes() == before

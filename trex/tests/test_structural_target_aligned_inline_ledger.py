"""Ledger admission of Complexa finals judged by Complexa's own AF2 check.

An inline-evaluated launch reserves no canonical L, each of its finals gets a complete
obligation whose receipt is the final row itself, and tail/backfill extensions refuse it.
"""
import pytest

from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
from trex.identity import RecordRef, digest
from trex.schemas import to_jsonable
from trex.tests.fixtures.structural_target_aligned import complexa_record, controller


def _append(built, candidate, rid, pdb, **kw):
    row = built.annotate_result(complexa_record(candidate, rid, pdb, **kw), candidate, None)
    built.archive.append(row)
    return row


@pytest.fixture
def inline(tmp_path, monkeypatch):
    return controller(tmp_path, monkeypatch, family="complexa_beam", candidate_id="cx")


def test_inline_launch_reserves_no_canonical_L(inline):
    built, candidate, pdb, _ = inline
    state = built.ledger.read()
    batch = state["batches"]["cx"]
    assert batch["evaluation_source"] == "complexa_inline"
    (round_,) = [state["rounds"][rid] for rid in batch["round_ids"]]
    assert round_["attempt_reserve_gpu_h"] == 0.
    # Only the native lease is committed: no L reservation for its finals.
    from trex.execution.tranches import _reserved
    assert _reserved(state) == pytest.approx(0.1)


def test_finals_get_complete_obligations_without_L(inline, tmp_path):
    from trex.tests.fixtures.tranche_controller import write_pdb
    built, candidate, pdb, _ = inline
    first = _append(built, candidate, "r1", pdb)
    same = tmp_path / "same_sequence.pdb"
    write_pdb(same, shift=1)  # same binder sequence, another pose
    second = _append(built, candidate, "r2", same, bins={"final_emission_ordinal": "1"})
    built.observe_generation(candidate, cumulative_gpu_h=0.01, final=True)
    state = built.ledger.read()
    batch = state["batches"]["cx"]
    obligations = [state["obligations"][oid] for oid in batch["observation_ids"]]
    assert len(obligations) == 2
    refs = {r.result_id: RecordRef(built.origin, "result", r.result_id, digest(to_jsonable(r))).to_dict()
            for r in (first, second)}
    for obligation in obligations:
        assert obligation["status"] == "complete" and obligation["attempts"] == []
        assert obligation["reserved_gpu_h"] == 0. and obligation["evaluation_source"] == "complexa_inline"
        assert obligation["receipt_ref"] == obligation["source_ref"]
        assert obligation["inline_evaluation_status"] == "complete"
    by_source = {o["source_ref"]["local_id"]: o for o in obligations}
    assert by_source["r1"]["receipt_ref"] == refs["r1"]
    # The molecule is claimed once; the repeated sequence is not the canonical primary.
    assert by_source["r1"]["canonical_primary"] and not by_source["r2"]["canonical_primary"]
    assert state["claims"][first.bins["molecule_key"]] == by_source["r1"]["obligation_id"]
    assert {r["selection"] for r in batch["final_rows"]} == {"inline_evaluated"}
    assert built.evaluation_candidates() == []
    summary = built.ledger._batch_summary(state, "cx")
    assert summary["evaluation_source"] == "complexa_inline" and summary["inline_evaluated"] == 2
    assert summary["evidence_ready"] and summary["valid_canonical_evaluation_complete"] == 2
    from trex.execution.tranches import _reserved
    assert _reserved(state) == pytest.approx(0.)
    assert built.ledger._barrier(state)["blocks_planning"] is False


def test_inline_launch_has_no_tail_backfill_or_full_launch_deferral(inline):
    from trex.execution.tranches import TrancheLedger
    built, candidate, pdb, _ = inline
    _append(built, candidate, "r1", pdb)
    built.observe_generation(candidate, cumulative_gpu_h=0.01, final=True)
    with pytest.raises(ValueError, match="Complexa's own AF2 check"):
        built.ledger.evaluate_more("cx", request_id="more", additional_unique=1)
    state = built.ledger.read()
    assert TrancheLedger._backfill_choice(state, set()) is None
    assert not state["batches"]["cx"].get("deferred_tail_requests")


def test_a_failed_inline_check_still_launches_no_L(inline):
    built, candidate, pdb, _ = inline
    _append(built, candidate, "r1", pdb, metrics={"pLDDT": 93., "iPAE": .1})
    built.observe_generation(candidate, cumulative_gpu_h=0.01, final=True)
    state = built.ledger.read()
    (obligation,) = state["obligations"].values()
    assert obligation["status"] == "complete" and obligation["inline_evaluation_status"] == "failed"
    assert built.evaluation_candidates() == []


def test_model_pool_launch_and_other_profiles_keep_canonical_L(tmp_path, monkeypatch):
    (tmp_path / "pool").mkdir()
    (tmp_path / "binder").mkdir()
    built, candidate, pdb, _ = controller(tmp_path / "pool", monkeypatch, family="complexa_beam", candidate_id="cp",
                                          config_delta={"reward_af2_model_nums": "0,1,2,3,4"})
    assert "evaluation_source" not in built.ledger.read()["batches"]["cp"]
    binder, bcandidate, _, _ = controller(tmp_path / "binder", monkeypatch, STRUCTURAL_BINDER_PROFILE,
                                         family="complexa_beam", candidate_id="cb")
    assert "evaluation_source" not in binder.ledger.read()["batches"]["cb"]


def test_ledger_refuses_an_unknown_launch_evaluation_source(inline):
    import time
    built, _, _, _ = inline
    with pytest.raises(ValueError, match="evaluation source"):
        built.ledger.reserve_wave(request_id="bad", launches=[{
            "candidate_id": "x", "native_cap_gpu_h": .1, "lease_expires_at": time.time() + 600,
            "evaluation_source": "unknown"}])

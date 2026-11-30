"""Campaign tranche failure boundaries; no model or GPU needed."""
from trex.decision_rule_profiles import a5x_decision_rules
import concurrent.futures
import json
import shutil
import time
from pathlib import Path

import pytest

from trex.execution.tranches import TrancheLedger
from trex.identity import EvidenceSnapshot, RecordRef, archive_uuid, digest, evaluation_key, molecule_key


from trex.tests.fixtures.sequence_tranches import make_ledger, reserve, row, complete, drain  # noqa: F401


@pytest.mark.parametrize("count", [0, 1, 8, 16, 17, 51])
def test_admission_and_truthful_pool_denominators(tmp_path, count):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    rows = [row(ledger, n) for n in range(count)]
    ledger.offer("g", rows=rows)
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    assert len(ledger.read()["obligations"]) == min(count, 16)
    drain(ledger)
    summary = ledger.summary()
    batch = summary["batches"]["g"]
    assert batch["final_rows"] == batch["unique_sequences"] == count
    assert batch["tranche_evaluation_complete"]
    assert batch["pool_evaluation_complete"] == (count <= 16)
    assert batch["unselected_tail"] == max(0, count - 16)
    assert not summary["barrier"]["blocks_planning"]
    assert summary["spent_gpu_h"] == pytest.approx(.05 + min(count, 16) * .005)
    assert summary["reserved_gpu_h"] == 0


def test_additive_idempotent_extension_16_32_48_51(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    ledger.offer("g", rows=[row(ledger, n) for n in range(51)])
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    drain(ledger)
    for index, expected in enumerate([32, 48, 51]):
        rid = ledger.evaluate_more("g", request_id=f"more{index}")
        assert ledger.evaluate_more("g", request_id=f"more{index}") == rid
        assert len(ledger.read()["obligations"]) == expected
        with pytest.raises(ValueError, match="reused"):
            ledger.evaluate_more("g", request_id=f"more{index}", additional_unique=8)
        drain(ledger)
    assert ledger.summary()["batches"]["g"]["pool_evaluation_complete"]


def test_collecting_round_quota_seal_and_late_final_tail(tmp_path):
    """An open round / active L is outstanding work and per-launch evidence
    readiness, never a campaign-wide planning stop. The launch's round seals through
    the automatic quota path while the launch keeps streaming: the default tranche size (16)
    with a launch whose native output bound is 1, so the initial quota is 1 and the required
    count min(16, distinct finals) stays below the tranche size."""
    ledger = make_ledger(tmp_path)
    reserve(ledger, native_max_outputs=1)
    barrier = ledger.barrier()
    assert barrier["outstanding_L"] and not barrier["blocks_planning"]
    assert barrier["launches_awaiting_evidence"] == ["g"]
    ledger.offer("g", rows=[row(ledger, 0)])
    # The first final fills the quota-1 round (sealed: quota_reached); its admitted L is still
    # queued, so this launch's row is not established evidence yet, but planning is free to run.
    rid = ledger.read()["batches"]["g"]["round_ids"][0]
    assert ledger.read()["rounds"][rid]["seal_reason"] == "quota_reached"
    barrier = ledger.barrier()
    assert barrier["outstanding_L"] and not barrier["blocks_planning"]
    assert not ledger._launch_evidence(ledger.read(), "g")["evidence_ready"]
    drain(ledger)
    assert not ledger.barrier()["outstanding_L"]
    evidence = ledger._launch_evidence(ledger.read(), "g")
    assert evidence["evidence_ready"] and evidence["required_canonical_evaluations"] == 1
    assert evidence["complete_canonical_L"] == 1 and ledger.barrier()["launches_awaiting_evidence"] == []
    ledger.offer("g", rows=[row(ledger, 1)])
    assert ledger.summary()["batches"]["g"]["unselected_tail"] == 1
    assert len(ledger.read()["obligations"]) == 1
    ledger.evaluate_more("g", request_id="tail")
    drain(ledger)
    # The extension's round collects until seal/end: outstanding again, still not a block.
    barrier = ledger.barrier()
    assert barrier["outstanding_L"] and not barrier["blocks_planning"]
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    assert not ledger.barrier()["outstanding_L"]
    assert ledger.summary()["batches"]["g"]["evidence_ready"]


def test_tail_admission_waits_for_this_batch_only(tmp_path):
    """Tail admission of a batch needs *that batch's* committed L drained;
    another launch's running L is irrelevant."""
    ledger = make_ledger(tmp_path, total=40.)
    reserve(ledger, "g")
    reserve(ledger, "h")
    ledger.offer("g", rows=[row(ledger, n) for n in range(20)])
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    ledger.offer("h", rows=[row(ledger, n) for n in range(100, 104)])
    # h's L is queued and its round open; g's is fully drained.
    drain(ledger, batch="g")
    assert ledger.barrier()["outstanding_L"] and not ledger.barrier()["blocks_planning"]
    assert ledger._launch_evidence(ledger.read(), "g")["evidence_ready"]
    assert not ledger._launch_evidence(ledger.read(), "h")["evidence_ready"]
    rid = ledger.evaluate_more("g", request_id="tail_g")
    assert ledger.read()["rounds"][rid]["admitted"]
    # h still owes its own L, so h's tail is refused with a typed per-batch reason.
    with pytest.raises(ValueError, match="this batch's committed L"):
        ledger.evaluate_more("h", request_id="tail_h")


def test_shared_primary_alternate_pose_and_replayed_rows(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    original = row(ledger, 0)
    ledger.offer("g", rows=[original])
    ledger.offer("g", rows=[original])
    ledger.offer("g", rows=[row(ledger, 0, ordinal=1, local_id="same_sequence"),
                            row(ledger, 0, ordinal=2, local_id="other_pose", pose="alternate")])
    state = ledger.read()
    assert len(state["claims"]) == len(state["obligations"]) == 1
    assert [x["selection"] for x in state["batches"]["g"]["final_rows"]] == [
        "primary_selected", "shared_primary", "alternate_pose"]
    changed = {**original, "request_key": digest("changed")}
    with pytest.raises(ValueError, match="changed identity"):
        ledger.offer("g", rows=[changed])
    assert len(ledger.read()["batches"]["g"]["final_rows"]) == 3


def test_failed_attempt_retry_no_quota_replacement_and_quarantine(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    ledger.offer("g", rows=[row(ledger, n) for n in range(17)])
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    oid = next(iter(ledger.read()["obligations"]))
    for i in range(2):
        token = f"failed{i}"
        ledger.claim_evaluation(oid, token=token)
        ledger.finish_evaluation(oid, token=token, cumulative_gpu_h=.004, failure_reason="worker exited", failure_class="process_exit")
        ledger.finish_evaluation(oid, token=token, cumulative_gpu_h=.004, failure_reason="worker exited", failure_class="process_exit")
    drain(ledger)
    batch = ledger.summary()["batches"]["g"]
    assert batch["primary_selected"] == 16 and batch["unselected_tail"] == 1
    assert batch["obligation_closed"] and not batch["tranche_evaluation_complete"]
    assert ledger.barrier()["blocks_planning"]
    ledger.qualify_evaluator(receipt_sha256=digest("outage"), healthy=False)
    with pytest.raises(ValueError, match="health"):
        ledger.quarantine_and_continue(request_id="q", obligation_ids=[oid], evidence_sha256=digest("fixed"))
    ledger.qualify_evaluator(receipt_sha256=digest("fixed"), healthy=True)
    ledger.quarantine_and_continue(request_id="q", obligation_ids=[oid], evidence_sha256=digest("fixed"))
    assert not ledger.barrier()["blocks_planning"]
    assert ledger.summary()["spent_gpu_h"] == pytest.approx(.05 + .008 + 15 * .005)


def test_atomic_wave_budget_and_frozen_resume_config(tmp_path):
    ledger = make_ledger(tmp_path, total=.4)
    before = ledger.read()
    with pytest.raises(ValueError, match="ceiling"):
        reserve(ledger)  # .1 native + .32 for mandatory L including retry
    assert ledger.read() == before
    reserve(ledger, native_max_outputs=8)
    assert ledger.summary()["reserved_gpu_h"] == pytest.approx(.26)
    with pytest.raises(ValueError, match="frozen"):
        ledger.initialize(total_gpu_h=10., L_cap_gpu_h=.01, target_profile_sha256=digest("target"),
                          evaluator_profile_sha256=digest("L"))


def test_explicit_legacy_overrun_policy_blocks_new_work(tmp_path):
    ledger = make_ledger(tmp_path, lease_overrun_policy="operator_acknowledgement")
    reserve(ledger)
    ledger.charge_generation("g", cumulative_gpu_h=.15, final=True, full_launch_evaluation=a5x_decision_rules())
    assert ledger.summary()["spent_gpu_h"] == .15
    assert "overrun" in ledger.barrier()["resource_violation"]
    assert ledger.barrier()["blocks_planning"]
    with pytest.raises(ValueError):
        reserve(ledger, "g2")


def _claim_from_process(args):
    root, oid, token = args
    try:
        TrancheLedger(Path(root)).claim_evaluation(oid, token=token)
        return "claimed"
    except ValueError:
        return "rejected"


def test_atomic_claim_across_processes_and_restart_hold(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    ledger.offer("g", rows=[row(ledger, 0)])
    oid = next(iter(ledger.read()["obligations"]))
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_claim_from_process, [(str(tmp_path), oid, f"t{i}") for i in range(8)]))
    assert results.count("claimed") == 1
    resumed = TrancheLedger(tmp_path)
    resumed.hold_uncertain_attempt(oid, reason="controller died before Popen acknowledgement")
    # A held attempt is unresolved committed L (outstanding, and its launch is
    # not evidence yet); it is not one of the safety terms that stop new generation.
    barrier = resumed.barrier()
    assert barrier["outstanding_L"] and barrier["active_obligation_ids"] == [oid]
    assert not barrier["blocks_planning"] and not resumed._launch_evidence(resumed.read(), "g")["evidence_ready"]
    with pytest.raises(ValueError, match="not claimable"):
        resumed.claim_evaluation(oid, token="restart")


def test_no_implicit_namespace_creation_and_clone_origin(tmp_path):
    with pytest.raises(ValueError):
        archive_uuid(tmp_path)
    assert not (tmp_path / "archive_identity.json").exists()
    origin = archive_uuid(tmp_path, create=True)
    clone = tmp_path / "clone"
    clone.mkdir()
    shutil.copy(tmp_path / "archive_identity.json", clone)
    assert archive_uuid(clone, create=True) == origin
    assert archive_uuid(tmp_path / "new", create=True) != origin


def test_same_local_id_cross_archive_exact_revision_and_kind(tmp_path):
    one = archive_uuid(tmp_path / "a", create=True)
    two = archive_uuid(tmp_path / "b", create=True)
    a, b = {"result_id": "r1", "metric": 90}, {"result_id": "r1", "metric": 10}
    ra, rb = RecordRef(one, "result", "r1", digest(a)), RecordRef(two, "result", "r1", digest(b))
    snapshot = EvidenceSnapshot([(ra, a), (rb, b)])
    a["metric"] = 0
    assert snapshot.resolve(ra)["metric"] == 90
    assert snapshot.resolve(rb)["metric"] == 10
    with pytest.raises(ValueError, match="revision"):
        snapshot.resolve(RecordRef(one, "result", "r1", digest(b)))
    with pytest.raises(ValueError, match="absent"):
        snapshot.resolve(RecordRef(one, "candidate", "r1", ra.row_sha256))


def test_evaluation_key_requires_actual_features_and_separates_reference_seed():
    kwargs = dict(molecule=molecule_key("HDE"),
                  target={"sequence_sha256": digest("seq"), "structure_sha256": digest("pdb"),
                          "mapping_sha256": digest("map"), "scope": "crop"},
                  prepared_input={f"{k}_sha256": digest(k) for k in ["pose", "features", "msa", "template"]},
                  metric_reference={f"{k}_sha256": digest(k) for k in ["pose", "atom_map"]},
                  evaluator={f"{k}_sha256": digest(k) for k in ["revision", "weights", "settings"]}, seed=0)
    key = evaluation_key(**kwargs)
    assert evaluation_key(**{**kwargs, "seed": 1}) != key
    assert evaluation_key(**{**kwargs, "metric_reference": {**kwargs["metric_reference"], "pose_sha256": digest("pinned")}}) != key
    kwargs["prepared_input"].pop("features_sha256")
    with pytest.raises(ValueError, match="Incomplete"):
        evaluation_key(**kwargs)

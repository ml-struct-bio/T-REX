"""Fixtures and helpers that ``test_sequence_tranches.py`` shares with other test modules."""

import time
from trex.execution.tranches import TrancheLedger
from trex.identity import RecordRef, archive_uuid, digest, molecule_key


def make_ledger(tmp_path, total=10., *, lease_overrun_policy=None):
    ledger = TrancheLedger(tmp_path)
    ledger.initialize(total_gpu_h=total, L_cap_gpu_h=.01, lease_overrun_policy=lease_overrun_policy,
                      target_profile_sha256=digest("target"), evaluator_profile_sha256=digest("L"))
    ledger.qualify_evaluator(receipt_sha256=digest("qualification"), healthy=True)
    return ledger


def reserve(ledger, bid="g", **kwargs):
    return ledger.reserve_wave(request_id=f"wave:{bid}", launches=[{
        "candidate_id": bid, "native_cap_gpu_h": .1, "lease_expires_at": time.time() + 600, **kwargs}])


def row(ledger, n, *, ordinal=None, local_id=None, pose=None):
    aa = "ACDEFGHIKLMNPQRSTVWY"
    seq = "AAA" + aa[n // 20] + aa[n % 20]
    body = {"sequence": seq, "n": n, "pose": pose}
    origin = archive_uuid(ledger.root)
    return {"source_ref": RecordRef(origin, "result", local_id or f"r{n}", digest(body)).to_dict(),
            "molecule_key": molecule_key(seq), "request_key": digest([seq, pose]),
            "ordinal": n if ordinal is None else ordinal,
            "frozen_input": {"pose_sha256": digest(["pose", n, pose]), "reference_sha256": digest(["ref", n, pose])}}


def complete(ledger, oid):
    token = f"token:{oid}"
    ledger.claim_evaluation(oid, token=token)
    ledger.finish_evaluation(oid, token=token, cumulative_gpu_h=.005,
                            receipt_ref=RecordRef(archive_uuid(ledger.root), "receipt", oid, digest(oid)).to_dict(),
                            evaluation_key=digest(["actual_features", oid]))


def drain(ledger, batch=None):
    for oid, obs in ledger.read()["obligations"].items():
        if obs["status"] == "queued" and (batch is None or obs["batch_id"] == batch):
            complete(ledger, oid)

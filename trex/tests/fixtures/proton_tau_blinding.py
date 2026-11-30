"""Fixtures and helpers that ``test_proton_tau_blinding.py`` shares with other test modules."""

import copy
from trex.identity import digest
from trex.proton import blinding
from trex.proton.contracts import arm_key, paired_arms
from trex.tests.fixtures.ledger_shim import DictLedger


GROUP = digest("group")


ORIGIN = "00000000-0000-4000-8000-0000000000f3"


def ref(local):
    return {"archive_id": ORIGIN, "kind": "result", "local_id": local, "row_sha256": digest(local)}


def block_state(*, shared_lambda_positive=False):
    """One paired block; every arm has its own obligation unless (0.3, 0) shares the lambda0 seed-0 one."""
    rows, obligations = [], {}
    for i, arm in enumerate(paired_arms()):
        oid = "o0" if shared_lambda_positive and (arm["lambda"], arm["solver_seed"]) == (0.3, 0) else f"o{i}"
        rows.append({"design_key": arm_key(GROUP, arm), "obligation_id": oid, "source_ref": ref(f"native{i}")})
        obligations[oid] = {"status": "queued", "receipt_ref": None}
    return {"revision": 0, "archive_id": ORIGIN, "events": [], "obligations": obligations,
            "batches": {"pb": {"admission_mode": "paired_block", "paired_group_id": GROUP, "final_rows": rows,
                               "observation_ids": sorted(obligations)},
                        "core": {"final_rows": [{"obligation_id": "c1", "source_ref": ref("core")}],
                                 "observation_ids": ["c1"]}}}


def complete_all(state):
    for oid in state["obligations"]:
        state["obligations"][oid] = {"status": "complete", "receipt_ref": ref(f"L_{oid}")}


# Blinding and the calibration panel are off unless the campaign enables them. These tests
# exercise the enabled policy, so they enable it explicitly; a disabled campaign passes
# ``proton={}``.
ENABLED = {"prospective_tau_blinding": True, "tau_calibration": {"enabled": True}}


def configured(profile="canonical_af2_binder_aligned", proton=None, *, state=None):
    ledger = DictLedger(copy.deepcopy(state or block_state()))
    blinding.configure(ledger, {"proton": ENABLED if proton is None else proton}, profile)
    return ledger

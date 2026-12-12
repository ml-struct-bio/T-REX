"""A lease fast path cannot grant authority from another archive; untrusted refs fail as ValueError."""
import uuid

import pytest

from trex.identity import RecordRef, atomic_json
from trex.execution.ledger_store import JOURNAL_FILE, Store
from trex.execution.tranches import TrancheLedger
from trex.tests.fixtures.tranche_controller import bridge

ARCHIVE = str(uuid.uuid4())
VALID = {"archive_id": ARCHIVE, "kind": "result", "local_id": "r1", "row_sha256": "a" * 64}


def test_exact_json_ref_round_trips():
    assert RecordRef.from_json(VALID).to_dict() == VALID


@pytest.mark.parametrize("value", [
    None, "r1", [VALID],
    {k: v for k, v in VALID.items() if k != "row_sha256"},
    {**VALID, "note": "extra"},
    {**VALID, "archive_id": ARCHIVE.upper()},
    {**VALID, "kind": []},
    {**VALID, "row_sha256": "short"},
], ids=["none", "string", "list", "missing_hash", "extra_key", "noncanonical_uuid", "list_kind", "bad_hash"])
def test_untrusted_json_ref_fails_only_as_value_error(value):
    with pytest.raises(ValueError):
        RecordRef.from_json(value)


@pytest.mark.parametrize("value, message", [
    ([VALID], "comparison_refs[0] must be a typed ref object with archive_id, kind, local_id, row_sha256 "
              "copied exactly from task_context, not a list"),
    ({k: v for k, v in VALID.items() if k != "row_sha256"}, "; missing ['row_sha256']"),
    ({**VALID, "note": "extra"}, "; unexpected ['note']"),
    ({**VALID, "row_sha256": "short"}, "comparison_refs[0]: "),
])
def test_the_one_typed_ref_rule_names_the_field_and_the_defect(value, message):
    """Model refs and lookup requests share one rule and one correctable message."""
    with pytest.raises(ValueError) as caught:
        RecordRef.from_json(value, "comparison_refs[0]")
    assert message in str(caught.value) and "__init__" not in str(caught.value)


def test_foreign_ledger_never_replaces_a_verified_lease(bridge):
    adapter, candidate, _ = bridge
    before = adapter.ledger.lease("g")
    wrong = adapter.ledger.read()
    wrong["archive_id"] = str(uuid.uuid4())
    wrong["revision"] += 1
    wrong["batches"]["g"]["lease_expires_at"] += 10000
    atomic_json(adapter.ledger.path, wrong)
    (adapter.ledger.root / JOURNAL_FILE).unlink()  # the whole committed ledger is foreign
    with pytest.raises(ValueError, match="origin mismatch"):
        adapter.ledger.read()
    # An unreadable state keeps only the previous verified cap/expiry.
    assert adapter.ledger.lease("g") == before
    # A reader without a verified view (another process) cannot grant any lease.
    fresh = TrancheLedger(adapter.ledger.root)
    fresh.store = Store(fresh.path)
    with pytest.raises(ValueError, match="origin mismatch"):
        fresh.lease("g")

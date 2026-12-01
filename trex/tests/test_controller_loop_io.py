"""Main-loop I/O that grows with the run: per-iteration record copies and ledger encodes."""
import json

import pytest

from trex.execution import tranches
from trex.llm.context_health import ContextHealthGuard


@pytest.mark.parametrize("state", [
    {},
    {"revision": 7},
    {"revision": 3, "batches": {"b": {"x": [1, 2.5, None, True]}}, "obligations": {}, "é": "☃",
     "allocation_closed_at": None, "spent_gpu_h": 0.1 + 0.2, "zeta": {"b": 1, "a": {"d": [], "c": {}}}},
])
def test_member_encoding_gives_the_bytes_of_the_full_encoding(state):
    members = tranches._encode_members(state)
    assert tranches._join_members(members) == tranches._encode(state)
    if "revision" in state:
        changed = dict(state, revision=state["revision"] + 1)
        members["revision"] = tranches._encode("revision") + ":" + tranches._encode(changed["revision"])
        assert tranches._join_members(members) == tranches._encode(changed)


def test_member_encoding_refuses_non_string_keys():
    with pytest.raises(TypeError):
        tranches._encode_members({1: "a"})


def test_a_mutation_commits_the_full_encoding_and_a_no_op_commits_nothing(tmp_path, monkeypatch):
    ledger = tranches.TrancheLedger.__new__(tranches.TrancheLedger)
    path = tmp_path / "ledger.json"
    state = {"revision": 4, "batches": {"a": {"n": 1}}, "obligations": {}}
    path.write_text(tranches._encode(state))
    ledger.path, ledger.lock = path, tmp_path / "ledger.lock"
    ledger.events_path = tmp_path / "events.jsonl"
    ledger._load = lambda: (path.read_text(), json.loads(path.read_text()))
    ledger._keep_lease_views = lambda *args: None
    monkeypatch.setattr(tranches, "_budget_view", lambda state: {})
    monkeypatch.setattr(tranches, "_check_budget", lambda state, before=None: None)
    monkeypatch.setattr(tranches, "_lease_views", lambda state: {})

    def bump(current):
        current["batches"]["a"]["n"] += 1
        return "done"
    assert ledger._mutate("bench", {}, bump) == "done"
    after = {"revision": 5, "batches": {"a": {"n": 2}}, "obligations": {}}
    assert path.read_text() == tranches._encode(after)
    assert [json.loads(line)["revision"] for line in ledger.events_path.read_text().splitlines()] == [5]
    assert ledger._mutate("bench", {}, lambda current: None) is None
    assert path.read_text() == tranches._encode(after)  # unchanged state: no new revision
    assert len(ledger.events_path.read_text().splitlines()) == 1


def test_the_context_guard_reads_call_records_without_copying_them():
    guard = ContextHealthGuard.__new__(ContextHealthGuard)
    guard.enabled, guard.threshold, guard.seen, guard.failures = True, 3, set(), {}
    calls = []

    class Archive:
        def iter_records(self, cls, *, copy_records=True):
            calls.append(copy_records)
            return iter(())
    guard.check(Archive())
    guard.check(Archive())
    assert calls == [False, False]

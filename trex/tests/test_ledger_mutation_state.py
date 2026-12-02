"""The next ledger mutation reuses this process's last committed state when the file is still that commit
(TrancheLedger._take_mutation_state); another writer's commit or a failed mutation forces a full load."""

import pytest

from trex.execution import tranches as T
from trex.execution.tranches import TrancheLedger
from trex.tests.fixtures.sequence_tranches import make_ledger, reserve, row


# --- D2': the next mutation reuses this process's last committed state --------------------------------

def _counting_loads(monkeypatch):
    calls = []
    original = TrancheLedger._load

    def load(self, *args, **kwargs):
        if not args and not kwargs:  # a load from the file
            calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(TrancheLedger, "_load", load)
    return calls


def _touch(key):
    def apply(state):
        state.setdefault("bench", {})[key] = state.get("bench", {}).get(key, 0) + 1
        return state["bench"]
    return apply


def test_consecutive_own_mutations_do_not_reload_the_file_and_commit_the_same_bytes(tmp_path, monkeypatch):
    ledger = make_ledger(tmp_path)
    ledger._mutate("bench", {}, _touch("a"))
    loads = _counting_loads(monkeypatch)
    returned = ledger._mutate("bench", {}, _touch("a"))
    ledger._mutate("bench", {}, _touch("b"))
    assert loads == []
    on_disk = TrancheLedger(ledger.root).read()
    assert on_disk["bench"] == {"a": 2, "b": 1} and on_disk == ledger.read()
    returned["a"] = 99  # a caller changing what it got back cannot reach the kept state
    ledger._mutate("bench", {}, _touch("a"))
    assert TrancheLedger(ledger.root).read()["bench"]["a"] == 3


def test_another_writers_commit_is_never_overwritten(tmp_path, monkeypatch):
    ledger = make_ledger(tmp_path)
    ledger._mutate("bench", {}, _touch("a"))
    TrancheLedger(ledger.root)._mutate("bench", {}, _touch("operator"))  # e.g. an operator command
    loads = _counting_loads(monkeypatch)
    ledger._mutate("bench", {}, _touch("a"))
    assert loads == [1]
    assert TrancheLedger(ledger.root).read()["bench"] == {"a": 2, "operator": 1}


def test_a_failed_mutation_leaves_nothing_behind(tmp_path, monkeypatch):
    ledger = make_ledger(tmp_path)
    ledger._mutate("bench", {}, _touch("a"))

    def half_then_fail(state):
        state["bench"]["a"] = 1000
        raise ValueError("refused after a partial change")

    with pytest.raises(ValueError):
        ledger._mutate("bench", {}, half_then_fail)
    loads = _counting_loads(monkeypatch)
    ledger._mutate("bench", {}, _touch("a"))
    assert loads == [1] and TrancheLedger(ledger.root).read()["bench"]["a"] == 2


def test_a_budget_refusal_leaves_nothing_behind(tmp_path):
    ledger = make_ledger(tmp_path)
    ledger._mutate("bench", {}, _touch("a"))

    def overspend(state):
        state["bench"]["a"] = 1000
        state["spent_gpu_h"] = state["total_gpu_h"] + 5

    with pytest.raises(T.ReservationRejected):
        ledger._mutate("bench", {}, overspend)
    ledger._mutate("bench", {}, _touch("a"))
    state = TrancheLedger(ledger.root).read()
    assert state["bench"]["a"] == 2 and state["spent_gpu_h"] <= state["total_gpu_h"]


def test_a_result_that_cannot_be_copied_drops_the_kept_state_not_the_commit(tmp_path, monkeypatch):
    import threading
    ledger = make_ledger(tmp_path)

    def with_lock(state):
        state["bench"] = {"a": 1}
        return threading.Lock()  # cannot be deep-copied

    assert ledger._mutate("bench", {}, with_lock) is not None
    assert ledger._mutation_state is None
    assert TrancheLedger(ledger.root).read()["bench"] == {"a": 1}


def test_the_test_suite_catches_a_kept_state_changed_through_a_shared_reference(tmp_path):
    ledger = make_ledger(tmp_path)
    ledger._mutate("bench", {}, _touch("a"))
    ledger._mutation_state[2]["bench"]["a"] = 1000  # what an aliased caller object would do
    with pytest.raises(AssertionError, match="shared reference"):
        ledger._mutate("bench", {}, _touch("a"))
    assert TrancheLedger(ledger.root).read()["bench"]["a"] == 1  # nothing was committed

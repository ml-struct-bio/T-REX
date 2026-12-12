"""The sequence-tranche ledger as snapshot + journal (trex.execution.ledger_store): crash windows,
other-process commits, the storage-version upgrade, rollback, the shared views, the kept per-item
derived values and the trial savepoint."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import trex
from trex.execution.ledger_store import JOURNAL_FILE, REUSE_CHECK_ENV, Store, read_only
from trex.execution.tranches import (TrancheLedger, _budget_view, _encode, _measured_attempt_costs,
                                     _readmit_administrative_retry, _token_used, load_state)
from trex.tests.fixtures.sequence_tranches import complete, make_ledger, reserve, row


def _process(ledger):
    """``ledger`` as another process holds it: its own committed state and views."""
    ledger.store = Store(ledger.path)
    return ledger


def _bench(state):
    state["bench"] = state.get("bench", 0) + 1


def test_a_partial_journal_tail_is_ignored_then_cut_by_the_next_writer(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    journal = tmp_path / JOURNAL_FILE
    committed, good = load_state(tmp_path), journal.read_bytes()
    with journal.open("ab") as handle:  # a writer that crashed in the middle of its line
        handle.write(b'{"delete":[],"event":"bench","revision":')
    assert load_state(tmp_path) == committed
    assert _process(TrancheLedger(tmp_path)).read()["revision"] == committed["revision"]
    ledger._mutate("bench", {}, _bench)
    data = journal.read_bytes()
    assert data.startswith(good) and data.count(b"\n") == good.count(b"\n") + 1 and data.endswith(b"\n")
    assert load_state(tmp_path) == {**committed, "bench": 1, "revision": committed["revision"] + 1}


def test_a_crash_between_the_compaction_replaces_keeps_the_committed_state(tmp_path, monkeypatch):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    committed = load_state(tmp_path)

    def crash(base):
        raise OSError(5, "crashed before the journal replace")
    monkeypatch.setattr(ledger.store, "_new_journal", crash)
    with ledger.store.lock, pytest.raises(OSError):
        ledger.store._compact(committed["revision"])
    monkeypatch.undo()
    assert json.loads(ledger.path.read_text()) == committed  # the new snapshot; the journal still ends at it
    assert load_state(tmp_path) == committed
    _process(TrancheLedger(tmp_path))._mutate("bench", {}, _bench)  # restarts the journal, then appends
    assert json.loads((tmp_path / JOURNAL_FILE).read_text().splitlines()[0]) == {"base_revision": committed["revision"]}
    assert load_state(tmp_path) == {**committed, "bench": 1, "revision": committed["revision"] + 1}
    assert ledger.read()["bench"] == 1


def test_another_process_commit_is_folded_in(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    before = ledger._read_view()
    code = ("import sys; from trex.execution.tranches import TrancheLedger; TrancheLedger(sys.argv[1])._mutate("
            "'operator', {}, lambda s: s['batches']['g'].update(stop_requested=True))")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(trex.__file__).parents[1]),
                                                        os.environ.get("PYTHONPATH", "")])}
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, env=env, timeout=120)
    assert ledger._read_view()["batches"]["g"]["stop_requested"] and not before["batches"]["g"].get("stop_requested")
    ledger._mutate("bench", {}, _bench)  # on top of the other process's commit
    state = load_state(tmp_path)
    assert state["batches"]["g"]["stop_requested"] and state["bench"] == 1 and state == ledger.read()


def test_a_storage_version_2_ledger_resumes_and_its_first_commit_upgrades_it(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    v2 = {**load_state(tmp_path), "storage": TrancheLedger._storage_descriptor(2)}
    (tmp_path / JOURNAL_FILE).unlink()
    ledger.path.write_text(_encode(v2))  # a run written by the previous storage version
    resumed = _process(TrancheLedger(tmp_path))
    assert resumed.read()["batches"] == v2["batches"]
    resumed._mutate("bench", {}, _bench)
    upgraded = json.loads(ledger.path.read_text())  # rewritten as a version-3 snapshot, not journaled
    assert upgraded == {**v2, "bench": 1, "revision": v2["revision"] + 1, "storage": TrancheLedger._storage_descriptor()}
    assert load_state(tmp_path) == upgraded
    # The previous code accepted exactly its own descriptor, so it refuses the upgraded ledger.
    assert upgraded["storage"] != TrancheLedger._storage_descriptor(2)


def test_a_failed_mutation_leaves_no_trace_and_keeps_the_key_order(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    reserve(ledger, "h")
    store = ledger.store
    text, order, root_order = store.committed_text(), list(store.state["batches"]), list(store.state)

    def partial_then_refused(state):
        del state["batches"]["g"]
        state["batches"]["new"] = {}
        state["batches"]["h"]["stop_requested"] = True
        state["spent_gpu_h"] = 99.
        state["extra"] = 1
        raise ValueError("refused after partial changes")
    with pytest.raises(ValueError, match="refused"):
        ledger._mutate("bench", {}, partial_then_refused)
    assert list(store.state["batches"]) == order and list(store.state) == root_order

    def added_then_deleted_then_refused(state):  # the saved order holds a key the undo removes
        state["batches"]["new"] = {}
        del state["batches"]["g"]
        raise ValueError("refused after an add and a delete")
    with pytest.raises(ValueError, match="an add and a delete"):
        ledger._mutate("bench", {}, added_then_deleted_then_refused)
    assert list(store.state["batches"]) == order and list(store.state) == root_order
    with read_only(store.state):
        assert _encode(store.state) == text == store.committed_text()
    assert json.loads((tmp_path / "sequence_tranches.events.jsonl").read_text().splitlines()[-1])["event"] != "bench"


def test_a_landed_commit_stands_when_its_file_identity_cannot_be_read(tmp_path, monkeypatch):
    from trex.execution import ledger_store
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    store, append = ledger.store, ledger_store._append_journal

    def landed_then_failed(*args, **kwargs):
        append(*args, **kwargs)
        raise OSError("the append landed, then a later step failed")

    class Unreadable(type(store.journal)):
        def stat(self, *args, **kwargs):
            raise OSError("stat failed")
    monkeypatch.setattr(ledger_store, "_append_journal", landed_then_failed)
    monkeypatch.setattr(store, "journal", Unreadable(store.journal))
    reserve(ledger, "h")  # no rollback, no error: the commit stands without its identity
    monkeypatch.undo()
    assert store.state is None  # dropped; the next access loads the files
    assert sorted(ledger.read()["batches"]) == sorted(load_state(tmp_path)["batches"]) == ["g", "h"]


def test_a_handed_out_view_never_changes_and_unchanged_members_are_shared(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    view = ledger._read_view()
    text = _encode(view)
    ledger._mutate("extend", {}, lambda s: s["batches"]["g"].update(cap_gpu_h=.2))
    newer = ledger._read_view()
    assert _encode(view) == text and view["batches"]["g"]["cap_gpu_h"] == .1
    assert newer["batches"]["g"]["cap_gpu_h"] == .2 and newer["claims"] is view["claims"]
    assert newer == ledger.read()


def _derived_results(state):
    """What the kept per-item values feed (aggregates, indexes, barrier), as text."""
    oid = sorted(state["obligations"])[0]
    return repr([_budget_view(state), _measured_attempt_costs(state), TrancheLedger._barrier(state),
                 TrancheLedger._queue_state(state), _token_used(state, f"token:{oid}"), _token_used(state, "none"),
                 [TrancheLedger._launch_evidence(state, bid) for bid in state["batches"]]])


def test_kept_terms_and_indexes_equal_the_full_scans(tmp_path, monkeypatch):
    monkeypatch.delenv(REUSE_CHECK_ENV, raising=False)  # compared here against plain copies (full scans)
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    reserve(ledger, "h")
    ledger.offer("g", rows=[row(ledger, n) for n in range(4)])
    complete(ledger, sorted(ledger.read()["obligations"])[1])
    seen = []

    def inflight(state):
        seen.append(_derived_results(state) == _derived_results(copy.deepcopy(state)))
        oid = sorted(state["obligations"])[0]
        state["obligations"][oid]["attempts"].append({"token": "new", "status": "claimed", "charged_gpu_h": 0.,
                                                      "process": None})
        state["obligations"]["0" * 64] = {**state["obligations"][oid], "obligation_id": "0" * 64,
                                         "request_key": "1" * 64, "reserved_gpu_h": .5, "attempts": []}
        seen.append(_derived_results(state) == _derived_results(copy.deepcopy(state)))
        raise ValueError("rolled back")
    with pytest.raises(ValueError, match="rolled back"):
        ledger._mutate("bench", {}, inflight)
    ledger.offer("h", rows=[row(ledger, n, local_id=f"h{n}") for n in range(10, 13)])
    view = ledger._read_view()
    assert ledger.store.entries and seen == [True, True]
    assert _derived_results(view) == _derived_results(copy.deepcopy(view)) == _derived_results(ledger.read())


def test_a_savepoint_trial_equals_the_deep_copy_trial(tmp_path):
    ledger = make_ledger(tmp_path)
    reserve(ledger)
    ledger.offer("g", rows=[row(ledger, n) for n in range(2)])
    oid = sorted(ledger.read()["obligations"])[0]
    outcomes = []
    for retry in (.01, 1e6):  # fits; refused by the ceiling
        def trial(state, retry=retry):
            plain, held = copy.deepcopy(state), state["obligations"][oid]
            locate = lambda s: s["obligations"][oid]  # noqa: E731
            fits = _readmit_administrative_retry(state, locate, retry_gpu_h=retry, transaction="t")
            assert fits == _readmit_administrative_retry(plain, locate, retry_gpu_h=retry, transaction="t")
            with read_only(state):
                assert _encode(state) == _encode(plain) and state["obligations"][oid] is held
            outcomes.append(fits)
            raise ValueError("rolled back")
        with pytest.raises(ValueError, match="rolled back"):
            ledger._mutate("bench", {}, trial)
    assert outcomes == [True, False]

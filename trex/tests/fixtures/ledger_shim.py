"""Minimal ledger surface (``read``/``_mutate``) over a JSON dict for tau-freeze fixtures.

The tau freeze binds its manifest through ``ledger._mutate``. Test
archives that build ``sequence_tranches.json`` by hand use this shim; the
real ``TrancheLedger`` keeps its own budget checks. ``path`` (optional) is
rewritten after every mutation so ``tau_status`` can read the ledger file.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from trex.identity import digest
from trex.execution.tranches import (TrancheLedger, TRANCHE_SIZE, EVENTS_FILE,
    committed_events, _durable_write, _encode)


class DictLedger:
    def __init__(self, state: dict, path: Path | None = None):
        self.state = state
        self.state.setdefault("revision", 0)
        self._events = copy.deepcopy(self.state.pop("events", []))
        self.state.setdefault("storage", TrancheLedger._storage_descriptor())
        self.state.setdefault("evaluation_tranche_size", TRANCHE_SIZE)
        self.state.setdefault("lease_overrun_policy", "budget_only")
        self.path = Path(path) if path is not None else None
        self.events_path = self.path.parent / EVENTS_FILE if self.path is not None else None
        if self.events_path is not None and self._events:
            # Preserve exact authored fixture rows; reopened current fixtures
            # read the committed append-only log below.
            TrancheLedger._append_events(self, self._events)
        self._write()

    def _write(self):
        if self.path is not None:
            _durable_write(self.path, _encode(self.state))

    def events(self):
        if self.path is not None:
            return committed_events(self.path.parent, self.state)
        return copy.deepcopy(self._events)

    def read(self):
        return copy.deepcopy(self.state)

    def _mutate(self, event, payload, fn):
        working = copy.deepcopy(self.state)
        before = digest(working)
        result = fn(working)
        if digest(working) == before:
            return result
        working["revision"] += 1
        row = {"revision": working["revision"], "event": event, "time": time.time(),
               "payload": payload}
        self._events.append(copy.deepcopy(row))
        if self.path is not None:
            TrancheLedger._append_events(self, [row])
        self.state.clear()
        self.state.update(working)
        self._write()
        return result


class WithExtraBatches:
    """A real ledger whose reads also show fixture batches (never persisted)."""

    def __init__(self, ledger, batches: dict):
        self.ledger, self.batches = ledger, batches

    def read(self):
        state = self.ledger.read()
        state["batches"] = {**state["batches"], **self.batches}
        return state

    def _mutate(self, *args, **kwargs):
        return self.ledger._mutate(*args, **kwargs)

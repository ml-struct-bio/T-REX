"""Durable funded offers. Admission and the approved-launch outbox belong to the tranche ledger."""
from __future__ import annotations

import json
import sqlite3
import time
import zlib
from contextlib import closing
from pathlib import Path

from ..identity import digest
from ..record_reconstruction import _reconstruct
from ..schemas import ActionCandidate, CandidateDecision, HypothesisCard, to_jsonable
from .allocation_accounting import context_authorized
from .control_actions import StandbyLaunch, standby_commit_id, terminal_standby_refusal


class ReadyPool:
    """Queue original grants across planning ticks; reads on an idle controller do no writes.

    A planning decision stages its complete offer set before committing its digest
    to the ledger. Only that commit publishes the offers. Its immutable ID survives
    retirement so replaying the result cannot put spent offers back on the queue. The original context and source cards share one compressed row
    per decision; the row releases that payload when the last offer leaves.
    """

    def __init__(self, archive_root):
        self.path = Path(archive_root) / "ready_pool.sqlite3"
        self._pending = []
        self._shared = None
        self._receipt_version = None
        self._refused = set()
        self.refresh()

    def __len__(self):
        return len(self._pending)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def _read_index(self, db):
        self._pending = list(db.execute("""
            SELECT offers.candidate_id, origins.decision_id, origins.revision
            FROM offers JOIN origins ON offers.origin = origins.id
            ORDER BY offers.priority, offers.origin DESC, offers.rank, offers.candidate_id
        """))
        if not self._pending:
            self._shared = None

    def refresh(self):
        """Notice a publication made by a planning worker or another controller instance."""
        if self.path.exists():
            with closing(self._connect()) as db:
                # On first publication another connection may have just created the DB file.
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='offers'").fetchone():
                    self._read_index(db)

    def subjects(self):
        return tuple((row["decision_id"], row["candidate_id"]) for row in self._pending)

    def stage(self, items):
        """Return the digest to commit on the source ledger decision before these offers may run."""
        items = tuple(items)
        if not items:
            return None
        head = items[0]
        offers = []
        for item in items:
            if item.decision_id != head.decision_id or item.context["context_sha256"] != head.context["context_sha256"]:
                raise ValueError("Ready pool publication must share one planning decision and context")
            cid = item.candidate.candidate_id
            rank = item.decision.global_rank
            if cid != item.decision.candidate_id:
                raise ValueError("Ready offer candidate and decision do not match")
            if type(rank) is not int or rank <= 0:
                continue
            if item.tier not in ("continued", "ranked"):
                raise ValueError("Unknown ready offer tier")
            grant = (item.action or {}).get("resource_increment") if item.tier == "continued" else item.decision.startup_grant
            if not grant or grant["lease_expires_at"] <= item.context["current_time_unix"]:
                continue  # A grant must buy positive time at the originating snapshot.
            data = {"candidate": to_jsonable(item.candidate), "decision": to_jsonable(item.decision),
                    "action": item.action}
            offers.append((cid, int(item.tier == "ranked"), rank, json.dumps(data, sort_keys=True, allow_nan=False)))
        if not offers:
            return None
        cards = to_jsonable(head.source_hypotheses)
        signature = digest([head.tick_id, head.context["context_sha256"], cards, head.reference_origin, sorted(offers)])
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS origins (
                id INTEGER PRIMARY KEY, decision_id TEXT UNIQUE NOT NULL, signature TEXT NOT NULL,
                revision INTEGER, shared BLOB, staged TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS offers (
                candidate_id TEXT PRIMARY KEY, origin INTEGER NOT NULL, priority INTEGER NOT NULL,
                rank INTEGER NOT NULL, data TEXT NOT NULL)""")
            db.execute("""CREATE INDEX IF NOT EXISTS offers_in_order
                          ON offers(priority, origin DESC, rank, candidate_id)""")
            db.execute("CREATE INDEX IF NOT EXISTS live_origins ON origins(id) WHERE shared IS NOT NULL")
            db.execute("CREATE INDEX IF NOT EXISTS staged_origins ON origins(id) WHERE staged IS NOT NULL")
            previous = db.execute("SELECT signature FROM origins WHERE decision_id = ?", (head.decision_id,)).fetchone()
            if previous and previous["signature"] != signature:
                raise ValueError("Planning decision ID reused with different ready offers")
            if previous is None:
                shared = {"tick_id": head.tick_id, "context": head.context,
                          "source_hypotheses": cards, "reference_origin": head.reference_origin}
                blob = zlib.compress(json.dumps(shared, allow_nan=False).encode(), level=1)
                revision = (head.context.get("subject_watermark") or {}).get("ledger_revision")
                db.execute("INSERT INTO origins(decision_id, signature, revision, shared, staged) VALUES(?,?,?,?,?)",
                           (head.decision_id, signature, revision, blob, json.dumps(offers)))
        return signature

    def recover(self, state):
        """Publish committed stages and drop interrupted stages after the decision thread exited."""
        if not self.path.exists():
            return
        decisions = state.get("scientific_decisions", {})
        with closing(self._connect()) as db, db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='origins'").fetchone() is None:
                return
            if db.execute("SELECT 1 FROM origins WHERE staged IS NOT NULL LIMIT 1").fetchone():
                db.execute("BEGIN IMMEDIATE")
                for row in db.execute("SELECT id, decision_id, signature, staged FROM origins WHERE staged IS NOT NULL ORDER BY id").fetchall():
                    origin = row["id"]
                    decision = decisions.get(row["decision_id"], {})
                    if decision.get("ready_pool_sha256") != row["signature"]:
                        db.execute("DELETE FROM origins WHERE id=?", (origin,))
                        continue
                    offers = json.loads(row["staged"])
                    db.executemany("""
                        INSERT INTO offers(candidate_id, priority, rank, data, origin) VALUES(?,?,?,?,?)
                        ON CONFLICT(candidate_id) DO UPDATE SET priority=excluded.priority, rank=excluded.rank,
                            data=excluded.data, origin=excluded.origin
                        WHERE excluded.priority < offers.priority
                           OR (excluded.priority = offers.priority AND excluded.origin > offers.origin)
                    """, [(*offer, origin) for offer in offers])
                    db.execute("UPDATE origins SET staged=NULL WHERE id=?", (origin,))
                self._release_contexts(db)
                db.commit()
            self._read_index(db)

    @staticmethod
    def _release_contexts(db):
        db.execute("""UPDATE origins SET shared=NULL
                      WHERE shared IS NOT NULL AND staged IS NULL AND id NOT IN (SELECT origin FROM offers)""")

    def first(self):
        """Hydrate the head from its original context; leave it queued until admission finishes."""
        if not self._pending:
            return None
        with closing(self._connect()) as db, db:
            db.execute("BEGIN")
            # Only the controller's last refresh can publish a new wave to this
            # consumer. Its immediate launches must be collected before its extras.
            while self._pending:
                row = self._pending[0]
                offer = db.execute("""
                    SELECT origins.id, origins.decision_id, offers.priority, offers.data
                    FROM offers JOIN origins ON offers.origin = origins.id
                    WHERE offers.candidate_id = ? AND origins.decision_id = ?
                """, (row["candidate_id"], row["decision_id"])).fetchone()
                if offer is not None:
                    break
                self._pending.pop(0)
            else:
                self._shared = None
                return None
            if self._shared is None or self._shared[0] != offer["id"]:
                blob, = db.execute("SELECT shared FROM origins WHERE id = ?", (offer["id"],)).fetchone()
                group = json.loads(zlib.decompress(blob))
                group["source_hypotheses"] = tuple(_reconstruct(HypothesisCard, card)
                                                   for card in group["source_hypotheses"])
                self._shared = (offer["id"], group)
            data = json.loads(offer["data"])
            return StandbyLaunch(**self._shared[1], decision_id=offer["decision_id"],
                                 candidate=_reconstruct(ActionCandidate, data["candidate"]),
                                 decision=_reconstruct(CandidateDecision, data["decision"]),
                                 action=data["action"], tier="ranked" if offer["priority"] else "continued")

    def _remove(self, subjects):
        if subjects:
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                db.executemany("""DELETE FROM offers WHERE origin=(SELECT id FROM origins WHERE decision_id=?)
                                  AND candidate_id=?""", subjects)
                self._release_contexts(db)
                db.commit()
            acknowledged = set(subjects)
            self._pending = [row for row in self._pending
                             if (row["decision_id"], row["candidate_id"]) not in acknowledged]
            if not self._pending:
                self._shared = None

    def discard(self, item):
        """Acknowledge this exact offer after the ledger or a terminal refusal is durable."""
        self._remove([(item.decision_id, item.candidate.candidate_id)])

    def _refused_decisions(self):
        # A crash after a refusal receipt and before discard must still honor that refusal.
        path = self.path.parent / "decision_rejections.json"
        try:
            stamp = path.stat()
        except FileNotFoundError:
            return set()
        version = (stamp.st_ino, stamp.st_size, stamp.st_mtime_ns)
        if self._receipt_version != version:
            self._refused = {r["decision_id"] for r in json.loads(path.read_text())["rows"]
                             if terminal_standby_refusal(r)}
            self._receipt_version = version
        return self._refused

    def prune(self, state, *, now=None):
        """Remove terminal offers. Queuing time does not consume the original native lease."""
        if not self._pending:
            return 0
        now = time.time() if now is None else now
        deadline = state.get("allocation_deadline_epoch")
        closed = (state.get("scientific_stop_requested") or state.get("allocation_closed_at") is not None
                  or deadline is not None and now >= deadline)
        stopped = {s["candidate_id"] for s in state.get("standby_stops", {}).values()}
        refused = self._refused_decisions()
        remove = []
        for row in self._pending:
            did, cid = row["decision_id"], row["candidate_id"]
            if (closed or cid in state.get("batches", {}) or cid in stopped
                    or standby_commit_id(did, cid) in refused or not context_authorized(state, row["revision"])):
                remove.append((did, cid))
        self._remove(remove)
        return len(remove)

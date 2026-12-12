"""T-REX archive: append-only JSONL, one file per record type.

Layout (under archive root):
  task_events.jsonl
  result_records.jsonl
  evidence_summaries.jsonl
  metric_calibrations.jsonl
  runtime_buckets.jsonl
  target_constraints.jsonl
  hypothesis_cards.jsonl
  action_candidates.jsonl
  supervisor_decisions.jsonl
  llm_call_records.jsonl
  launch_decisions.jsonl
  dispatch_records.jsonl
  route_records.jsonl
  panel_selections.jsonl

The writer is process-safe via O_APPEND + line-flush. Multiple workers
can append concurrently; readers should tolerate partial writes (skip
lines that fail JSON parse).
"""

from __future__ import annotations
from .schemas import HYPOTHESIS_RECORD_TYPES, hypothesis_matches_target

import copy
import fcntl
import hashlib
import itertools
import json
import os
import threading
import time
from bisect import bisect_left
from dataclasses import is_dataclass, replace
from pathlib import Path
from typing import Any, Iterator, get_args, get_type_hints

from .schemas import (
    ActionCandidate,
    EvidenceSummary,
    HypothesisCard,
    LLMCallRecord,
    LaunchDecision,
    DispatchRecord,
    MetricCalibration,
    PanelSelection,
    ResultRecord,
    RouteRecord,
    RuntimeBucket,
    SupervisorDecision,
    TargetConstraint,
    to_jsonable,
)
from .tasks.contracts import TaskEvent
from .identity import storage_write
# Row reconstruction lives in the low-level trex.record_reconstruction; re-exported here.
from .record_reconstruction import _inner_dataclass, _reconstruct, _reconstruction_plan, _wrapper_kind  # noqa: F401


def _lines(data: bytes, start: int):
    """Lines of ``data`` from ``start`` exactly as binary file iteration yields them (split after b"\\n")."""
    size = len(data)
    while start < size:
        end = data.find(b"\n", start)
        if end < 0:
            yield data[start:]
            return
        yield data[start:end + 1]
        start = end + 1


# Record type to archive filename.
RECORD_FILES: dict[type, str] = {
    TaskEvent: "task_events.jsonl",
    ResultRecord: "result_records.jsonl",
    EvidenceSummary: "evidence_summaries.jsonl",
    MetricCalibration: "metric_calibrations.jsonl",
    RuntimeBucket: "runtime_buckets.jsonl",
    TargetConstraint: "target_constraints.jsonl",
    HypothesisCard: "hypothesis_cards.jsonl",
    ActionCandidate: "action_candidates.jsonl",
    SupervisorDecision: "supervisor_decisions.jsonl",
    LLMCallRecord: "llm_call_records.jsonl",
    LaunchDecision: "launch_decisions.jsonl",
    DispatchRecord: "dispatch_records.jsonl",
    RouteRecord: "route_records.jsonl",
    PanelSelection: "panel_selections.jsonl",
}

#: Kept while parsing: field -> the values a row holds there (``records_with``/``count_with``/``latest_by``).
#: A row matches ``value`` when ``value in values(row)``, the test its callers' scans made.
_INDEXES: dict[type, dict[str, Any]] = {
    ResultRecord: {"result_id": lambda r: (r.result_id,), "parent_ids": lambda r: r.parent_ids,
                   "target_id": lambda r: (r.target_id,),
                   "molecule_key": lambda r: ((r.bins or {}).get("molecule_key"),),
                   "canonical_evaluation_class": lambda r: ((r.bins or {}).get("canonical_evaluation_class"),)},
    ActionCandidate: {"candidate_id": lambda r: (r.candidate_id,)},
    LaunchDecision: {"candidate_id": lambda r: (r.candidate_id,), "tick_id": lambda r: (r.tick_id,)},
    DispatchRecord: {"dispatch_id": lambda r: (r.dispatch_id,)},
}
#: Bytes before the parsed offset that must be unchanged for an incremental read.
_GUARD_BYTES = 1 << 16
_CHECK_ENV = "TREX_CHECK_LEDGER_REUSE"  # test runs: every incremental read and lookup equals a full one


class _Parsed:
    """The parsed rows of one record file, grown in place, with their field indexes.

    Rows are only appended, so a reader that took ``n`` rows keeps seeing the same ``n``.
    A field whose values are not a list/tuple of hashables in some row is not indexed
    (``exact`` False); its lookups scan."""

    def __init__(self, cls: type) -> None:
        self.records: list = []
        self.fields = _INDEXES.get(cls, {})
        self.positions = {f: {} for f in self.fields}  # value -> ascending row positions
        self.latest = {f: {} for f in self.fields}  # value -> last row (a dict comprehension's result)
        self.exact = dict.fromkeys(self.fields, True)

    def extend(self, rows: list) -> None:
        start = len(self.records)
        for field, values in self.fields.items():
            if not self.exact[field]:
                continue
            positions, latest = self.positions[field], self.latest[field]
            try:
                for i, row in enumerate(rows, start):
                    keys = values(row)
                    if type(keys) not in (list, tuple):
                        raise TypeError(field)
                    for key in dict.fromkeys(keys):
                        positions.setdefault(key, []).append(i)
                        latest[key] = row
            except Exception:  # noqa: BLE001 - not indexed; lookups scan and raise as the scan did
                self.exact[field] = False
                self.positions[field], self.latest[field] = {}, {}
        self.records.extend(rows)


class Archive:
    """Append-only T-REX archive.

    Single-process writer is the common case. Multi-process appends are
    safe per POSIX O_APPEND for line-sized writes (< 4 KB typically),
    but readers must defensively skip malformed lines.
    """

    def __init__(self, root: Path | str, *, target_id: str | None = None) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._bound_target_id: str | None = None
        if target_id is not None:
            self.bind_target(target_id)
        self._seen_result_ids: set[str] | None = None
        self._seen_result_offset = 0
        self._seen_result_file_id: tuple[int, int] | None = None
        self._read_skip_counts: dict[str, int] = {}
        # stat key -> (parsed rows, their count, rows of an unterminated last line) of the last read.
        self._read_cache: dict[type, tuple] = {}
        # The parsed newline-terminated prefix of each record file, kept across appends (which
        # drop ``_read_cache``) so a grown file parses only its new lines (``iter_records``).
        self._read_prefix: dict[type, dict[str, Any]] = {}
        # Parsed rows grow in place; the decision thread reads the same archive as the loop.
        self._read_locks = {cls: threading.RLock() for cls in RECORD_FILES}

    @property
    def hypothesis_target_id(self) -> str | None:
        """Use the existing frozen campaign target, or the caller's explicit binding."""
        source = self.root.parent / "target_constraint.json"
        if source.is_file():
            target = json.loads(source.read_text()).get("target_id")
            if not isinstance(target, str) or not target:
                raise ValueError("Invalid campaign target binding")
            if self._bound_target_id is not None and target != self._bound_target_id:
                raise ValueError("Archive target differs from the frozen campaign target")
            return target
        return self._bound_target_id

    def bind_target(self, target_id: str) -> None:
        if not isinstance(target_id, str) or not target_id:
            raise ValueError("Archive target must be explicit")
        current = self.hypothesis_target_id
        if current is not None and current != target_id:
            raise ValueError("Archive target binding cannot be changed")
        self._bound_target_id = target_id

    def hypothesis_matches_target(self, card: HypothesisCard, target_id: str) -> bool:
        return hypothesis_matches_target(card, target_id, archive_target_id=self.hypothesis_target_id)

    def _operator_interruption_overrides(self) -> tuple[dict[str, dict[str, Any]], tuple[int, int]]:
        """Read an exact-ID correction without rewriting the archived cost rows."""
        path = self.root / "operator_interruptions.json"
        try:
            stat = path.stat()
        except FileNotFoundError:
            return {}, (0, 0)
        data = json.loads(path.read_text())
        if data.get("schema") != "trex.operator-interruptions.v1":
            raise ValueError(f"Unknown operator interruption overlay: {path}")
        entries = data.get("entries")
        if not isinstance(entries, list):
            raise ValueError(f"Invalid operator interruption entries: {path}")
        by_id: dict[str, dict[str, Any]] = {}
        for entry in entries:
            if not isinstance(entry, dict) or not entry.get("result_id") or entry["result_id"] in by_id:
                raise ValueError(f"Invalid or duplicate operator interruption ID: {path}")
            by_id[entry["result_id"]] = entry
        return by_id, (int(stat.st_size), int(stat.st_mtime_ns))

    # ---- write -----------------------------------------------------------

    def record_controller_error(self, *, tick_id: str, phase: str, error: BaseException) -> None:
        """Preserve a controller fault through the existing locked JSONL writer.

        Operational evidence only; it supplies no scientific credit or retry policy.
        """
        import traceback
        from .llm.auth import redact_credentials
        row = {"schema": "trex.controller-error.v1", "recorded_at": time.time(),
               "tick_id": tick_id, "phase": phase, "error_type": type(error).__name__,
               "traceback": redact_credentials("".join(traceback.format_exception(error)), dict(os.environ))}
        self._append_line(self.root / "controller_errors.jsonl", json.dumps(row) + "\n")

    def append(self, record: Any) -> None:
        if not is_dataclass(record):
            raise TypeError(f"archive.append expects a frozen dataclass, got {type(record)}")
        cls = HypothesisCard if type(record) in HYPOTHESIS_RECORD_TYPES else type(record)
        if cls is HypothesisCard and not self.hypothesis_target_id:
            raise ValueError("Hypothesis requires an archive target binding")
        fname = RECORD_FILES.get(cls)
        if fname is None:
            raise ValueError(
                f"no archive file mapping for {cls.__name__}. "
                "Add to RECORD_FILES if intentional."
            )
        path = self.root / fname
        if cls is ResultRecord and any(k in (record.metrics or {}) for k in ('pLDDT', 'iPAE', 'binder_scRMSD')):
            from .evaluation_policy import archive_policy, record_policy, record_definition
            selected = archive_policy(self)
            recorded = record_definition(record)
            if selected is not None and (record_policy(record) != selected.values
                                         or recorded is not None and recorded != selected):
                raise ValueError('Result strict policy differs from this frozen archive; no implicit rescoring')
        line = json.dumps(to_jsonable(record), sort_keys=True) + "\n"
        with storage_write(f"archive append {fname}"):
            if cls is ResultRecord:
                lock_path = self.root / f"{fname}.lock"
                lock_fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT, 0o644)
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX)
                    # Refresh only bytes appended since this Archive instance last
                    # held the lock. This preserves process-safe duplicate checks
                    # without an O(N^2) full JSONL rescan over a long campaign.
                    self._refresh_seen_result_ids(path)
                    self._assert_new_result_id(record)
                    self._append_line(path, line)
                    assert self._seen_result_ids is not None
                    self._seen_result_ids.add(record.result_id)
                    st = path.stat()
                    self._seen_result_file_id = (st.st_dev, st.st_ino)
                    self._seen_result_offset = st.st_size
                    self._read_cache.pop(cls, None)
                finally:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    os.close(lock_fd)
                return
            self._append_line(path, line)
        self._read_cache.pop(cls, None)

    def _append_line(self, path: Path, line: str) -> None:
        # O_APPEND ensures atomic line-sized writes across processes.
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            data = line.encode("utf-8")
            original_size = os.fstat(fd).st_size
            # A SIGKILL/power loss can bypass rollback. Preserve that tail but
            # separate the next record, under the same inter-process lock.
            if original_size and os.pread(fd, 1, original_size - 1) != b"\n":
                data = b"\n" + data
            offset = 0
            try:
                while offset < len(data):
                    written = os.write(fd, data[offset:])
                    if written <= 0:
                        raise OSError("Archive append made no progress")
                    offset += written
            except OSError:
                # All writers hold this file lock. Remove only our incomplete
                # tail so a retry cannot concatenate two malformed JSON lines.
                os.ftruncate(fd, original_size)
                raise
            os.fsync(fd)
        finally:
            os.close(fd)

    def _refresh_seen_result_ids(self, path: Path) -> None:
        """Load new ResultRecord IDs since the previous lock-protected scan."""
        try:
            st = path.stat()
        except FileNotFoundError:
            self._seen_result_ids = set()
            self._seen_result_offset = 0
            self._seen_result_file_id = None
            return

        file_id = (st.st_dev, st.st_ino)
        reset = (
            self._seen_result_ids is None
            or self._seen_result_file_id != file_id
            or st.st_size < self._seen_result_offset
        )
        if reset:
            self._seen_result_ids = set()
            self._seen_result_offset = 0
        assert self._seen_result_ids is not None
        if st.st_size == self._seen_result_offset:
            self._seen_result_file_id = file_id
            return

        with path.open("rb") as f:
            f.seek(self._seen_result_offset)
            for line in f:
                try:
                    rid = json.loads(line).get("result_id")
                except (json.JSONDecodeError, UnicodeDecodeError, AttributeError):
                    continue
                if isinstance(rid, str):
                    self._seen_result_ids.add(rid)
            self._seen_result_offset = f.tell()
        self._seen_result_file_id = file_id

    def _assert_new_result_id(self, record: ResultRecord) -> None:
        assert self._seen_result_ids is not None
        if record.result_id in self._seen_result_ids:
            raise ValueError(
                f"duplicate ResultRecord.result_id {record.result_id!r}; "
                "result IDs must be globally unique within an archive"
            )

    # ---- read ------------------------------------------------------------

    def _record_read_skip(self, cls: type, reason: str) -> None:
        fname = RECORD_FILES.get(cls, cls.__name__)
        key = f"{fname}:{reason}"
        self._read_skip_counts[key] = self._read_skip_counts.get(key, 0) + 1

    def read_skip_counts(self) -> dict[str, int]:
        """Return counts of JSON/schema lines skipped while reading archives."""
        return dict(self._read_skip_counts)

    def iter_records(self, cls: type, *, copy_records: bool = True) -> Iterator[Any]:
        """Read archive rows, privately owned unless explicitly borrowed.

        ``copy_records=False`` is for read-only consumers. Construct a separate
        view when decorating facts; mutating consumers retain the default.
        """
        snapshot = self._snapshot(cls)
        if snapshot is None:
            return
        parsed, n, tail = snapshot
        # The cache owns parsed rows. Default readers get private mutable rows (live
        # clustering/parser code adds transient bins); audited read-only consumers borrow.
        for rec in itertools.chain(itertools.islice(parsed.records, n), tail):
            yield copy.deepcopy(rec) if copy_records else rec

    def _snapshot(self, cls: type):
        """The rows of ``cls`` as a full parse at this call gives them: (parsed rows, their count, rows
        of an unterminated last line), or None for a missing file.

        Incremental read: when the same file (inode) has grown and the 64 KB before the previously parsed
        newline-terminated prefix are unchanged, the kept rows stay and only the bytes after it are read
        and parsed. Rows, their order, the errors and the skip counters are those of a full parse; a
        partial last line is read again next time. A file with an operator-interruption overlay is
        always parsed in full."""
        if cls in HYPOTHESIS_RECORD_TYPES:
            cls = HypothesisCard
        fname = RECORD_FILES.get(cls)
        if fname is None:
            raise ValueError(f"no archive file mapping for {cls.__name__}")
        path = self.root / fname
        try:
            st = path.stat()
        except FileNotFoundError:
            return None
        interruptions, overlay_key = (
            self._operator_interruption_overrides() if cls is ResultRecord else ({}, (0, 0))
        )
        cache_key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, *overlay_key)
        with self._read_locks[cls]:
            cached = self._read_cache.get(cls)
            if cached is not None and cached[0] == cache_key:
                return cached[1:]
            with path.open("rb") as f:
                file_stat = os.fstat(f.fileno())
                file_id = (file_stat.st_dev, file_stat.st_ino)
                prefix = self._read_prefix.get(cls)
                guard = None
                if (prefix is not None and overlay_key == (0, 0) and not interruptions
                        and prefix["file_id"] == file_id and file_stat.st_size >= prefix["offset"]):
                    f.seek(max(0, prefix["offset"] - _GUARD_BYTES))
                    guard = f.read(prefix["offset"] - f.tell())
                    if hashlib.blake2b(guard).digest() != prefix["guard"]:
                        guard = None
                if guard is None:
                    f.seek(0)
                    base, parsed, skips, line_number, guard = 0, _Parsed(cls), 0, 0, b""
                else:
                    base, parsed, skips, line_number = (prefix["offset"], prefix["parsed"],
                                                        prefix["skips"], prefix["lines"])
                    for _ in range(skips):
                        self._record_read_skip(cls, "json_decode")
                data = f.read()
                rows, (consumed, count, new_skips, line_number) = self._parse_lines(
                    cls, data, path, line_number, interruptions)
                if interruptions:
                    raise ValueError(f"Operator interruption IDs missing from archive: {sorted(interruptions)}")
                parsed.extend(rows[:count])
                n, tail = len(parsed.records), tuple(rows[count:])
                if overlay_key == (0, 0):
                    window = data[max(0, consumed - _GUARD_BYTES):consumed]
                    if len(window) < _GUARD_BYTES:
                        window = (guard + window)[-_GUARD_BYTES:]
                    self._read_prefix[cls] = {
                        "file_id": file_id, "offset": base + consumed, "guard": hashlib.blake2b(window).digest(),
                        "parsed": parsed, "skips": skips + new_skips, "lines": line_number}
                else:
                    self._read_prefix.pop(cls, None)
                if base and os.environ.get(_CHECK_ENV):
                    f.seek(0)
                    full, _ = self._parse_lines(cls, f.read(base + len(data)), path, 0, {}, count_skips=False)
                    if repr(full) != repr([*itertools.islice(parsed.records, n), *tail]):
                        raise AssertionError(f"incremental read of {fname} differs from a full parse")
            self._read_cache[cls] = (cache_key, parsed, n, tail)
            return parsed, n, tail

    def _parse_lines(self, cls: type, data: bytes, path: Path, line_number: int, interruptions: dict,
                     *, count_skips: bool = True):
        """Rows of the lines of ``data`` and (bytes, rows, skipped lines, line number) up to its last newline."""
        rows, skips, consumed = [], 0, 0
        terminated = (0, 0, 0, line_number)
        for raw in _lines(data, 0):
            line_number += 1
            consumed += len(raw)
            line = raw.strip()
            if line:
                try:
                    d = json.loads(line)
                    decoded = True
                except (json.JSONDecodeError, UnicodeDecodeError):
                    # partial / corrupt line — skip rather than crash
                    if count_skips:
                        self._record_read_skip(cls, "json_decode")
                    skips += 1
                    decoded = False
                if decoded:
                    rows.append(self._parsed_record(cls, d, path, line_number, interruptions))
            if raw.endswith(b"\n"):
                # Only complete lines join the reusable prefix; a partial last line is read again.
                terminated = (consumed, len(rows), skips, line_number)
        return rows, terminated

    def _lookup(self, cls: type, field: str):
        """(parsed, n, tail, index positions or None when the field must be scanned) at this call."""
        with self._read_locks[cls]:  # ``extend`` may switch a field to scans
            snapshot = self._snapshot(cls)
            if snapshot is None:
                return None
            parsed, n, tail = snapshot
            return parsed, n, tail, (parsed.positions[field] if parsed.exact[field] else None)

    def records_with(self, cls: type, field: str, value: Any) -> list:
        """Borrowed rows of ``cls`` that hold ``value`` in the indexed ``field``, in archive order:
        ``[r for r in iter_records(cls, copy_records=False) if value in values(r)]`` at this call."""
        values = _INDEXES[cls][field]
        found = self._lookup(cls, field)
        if found is None:
            return []
        parsed, n, tail, index = found
        if index is None:
            rows = [r for r in itertools.islice(parsed.records, n) if value in values(r)]
        else:
            positions = index.get(value, ())
            rows = [parsed.records[i] for i in positions[:bisect_left(positions, n)]]
        rows += [r for r in tail if value in values(r)]
        if os.environ.get(_CHECK_ENV):
            scan = [r for r in self.iter_records(cls, copy_records=False) if value in values(r)]
            if [id(r) for r in scan] != [id(r) for r in rows]:
                raise AssertionError(f"{cls.__name__}.{field} index differs from a scan")
        return rows

    def count_with(self, cls: type, field: str, value: Any) -> int:
        """``len(records_with(cls, field, value))``."""
        found = self._lookup(cls, field)
        if found is None or found[3] is None:
            return len(self.records_with(cls, field, value))
        parsed, n, tail, index = found
        values = _INDEXES[cls][field]
        count = bisect_left(index.get(value, ()), n) + sum(1 for r in tail if value in values(r))
        if os.environ.get(_CHECK_ENV) and count != len(self.records_with(cls, field, value)):
            raise AssertionError(f"{cls.__name__}.{field} count differs from a scan")
        return count

    def latest_by(self, cls: type, field: str) -> dict:
        """A new dict of the last borrowed row per value of the single-valued ``field``:
        ``{r.<field>: r for r in iter_records(cls, copy_records=False)}`` at this call."""
        with self._read_locks[cls]:
            found = self._lookup(cls, field)
            if found is None:
                return {}
            parsed, n, tail, index = found
            if index is None:
                rows = {getattr(r, field): r for r in itertools.islice(parsed.records, n)}
            else:
                rows = dict(parsed.latest[field])
        for r in tail:
            rows[getattr(r, field)] = r
        if os.environ.get(_CHECK_ENV):
            scan = {getattr(r, field): r for r in self.iter_records(cls, copy_records=False)}
            if [(k, id(r)) for k, r in scan.items()] != [(k, id(r)) for k, r in rows.items()]:
                raise AssertionError(f"{cls.__name__}.{field} latest rows differ from a scan")
        return rows

    def _parsed_record(self, cls: type, d: Any, path: Path, line_number: int, interruptions: dict) -> Any:
        """One decoded line as a record (the reconstruction and overlay rules of ``iter_records``)."""
        if not isinstance(d, dict):
            raise ValueError(f"Invalid {cls.__name__} record at {path}:{line_number}: expected an object")
        try:
            record = _reconstruct(cls, d)
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError(f"Invalid {cls.__name__} record at {path}:{line_number}: {exc}") from exc
        if cls is ResultRecord and record.result_id in interruptions:
            entry = interruptions.pop(record.result_id)
            bins = record.bins or {}
            if (record.exit_status != "timeout" or bins.get("failure_category") != "timeout"
                    or bins.get("worker_launch_key") != entry.get("worker_launch_key")
                    or abs(float(record.gpu_h) - float(entry.get("gpu_h", -1))) > 1e-8):
                raise ValueError(f"Operator interruption overlay does not match {record.result_id}")
            record = replace(record, exit_status="interrupted", bins={
                **bins, "archived_exit_status": record.exit_status,
                "archived_failure_category": bins["failure_category"],
                "failure_category": "operator_interrupt",
                "failure_certainty": "audited_controller_signal",
                "failure_phase": "campaign_shutdown",
                "failure_excerpt": "Operator-requested campaign rollover; backend runtime ceiling was not reached",
                "operator_stop_source_job_id": str(entry.get("source_job_id", "")),
            })
        return record

    def count(self, cls: type) -> int:
        return sum(1 for _ in self.iter_records(cls, copy_records=False))

    # ---- convenience -----------------------------------------------------

    def latest_evidence(self, target_id: str | None = None) -> EvidenceSummary | None:
        latest = None
        for e in self.iter_records(EvidenceSummary, copy_records=False):
            if target_id and e.target_id != target_id:
                continue
            latest = e
        return copy.deepcopy(latest)

    # ---- introspection ---------------------------------------------------

    def summary(self) -> dict[str, int]:
        return {RECORD_FILES[cls]: self.count(cls) for cls in RECORD_FILES}

    def __repr__(self) -> str:
        return f"Archive(root={self.root!r})"

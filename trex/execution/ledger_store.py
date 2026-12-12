"""The committed sequence-tranche ledger of this process: one snapshot plus an append-only journal.

``sequence_tranches.json`` is a snapshot in canonical compact JSON (the encoding ``identity.digest``
hashes). Every later commit appends one line to ``sequence_tranches.journal.jsonl``: the members and
items it set or deleted. Folding the journal onto the snapshot gives the committed state, whose
canonical encoding equals the bytes one rewritten file would hold. When the journal outgrows the
snapshot, the snapshot is rewritten and the journal restarts (compaction).

A process keeps one ``Store`` per ledger file. Its state is the authoritative copy that mutations change
in place; reads, including the private ``read()`` copies, use the per-item encodings or the shared
views, so in-process reads parse only what changed. Changes are found by marking what a mutation
touches (``_Root``/``_Member``); a commit encodes only those items.
Lock order: the ledger flock first, then ``Store.lock``.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
import threading
import traceback
import weakref
from contextlib import contextmanager
from pathlib import Path

JOURNAL_FILE = "sequence_tranches.journal.jsonl"
COMPACT_MIN_BYTES = 1 << 20
#: Set (by the test suite) to check every commit against a full encoding (see ``Store.begin``).
REUSE_CHECK_ENV = "TREX_CHECK_LEDGER_REUSE"
#: A path: each commit appends what it touched and which whole members it marked (scan sites).
TRACE_ENV = "TREX_LEDGER_TRACE"
ALL = type("All", (), {"__repr__": lambda self: "ALL"})()  # every key of a member
_MISSING = object()


def _encode(value) -> str:
    """Canonical compact JSON; sha256 of these bytes equals identity.digest(value)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _file_identity(st) -> tuple:
    """The identity of one written ledger file: an atomic replace gives every commit a new one."""
    return st.st_ino, st.st_mtime_ns, st.st_size


def _durable_write(path: Path, text: str) -> tuple:
    """Write ``text`` to a temporary file, fsync it and replace ``path`` atomically.

    Returns the written file's identity (os.replace keeps it)."""
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
            identity = _file_identity(os.fstat(handle.fileno()))
        os.replace(name, path)
        _fsync_dir(path.parent)
    except BaseException:
        try:
            os.unlink(name)
        except OSError:
            pass
        raise
    return identity


def _fsync_dir(directory) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _itemwise(value) -> bool:
    """A member kept per item: a JSON object with string keys."""
    return isinstance(value, dict) and all(isinstance(key, str) for key in dict.keys(value))


def _join(items: dict) -> str:
    return "{" + ",".join(_encode(key) + ":" + items[key] for key in sorted(items)) + "}"


def _header(base: int) -> str:
    return _encode({"base_revision": base}) + "\n"


# ---------------------------------------------------------------------------
# Change tracking (the authoritative state only; views and copies are plain dicts)
# ---------------------------------------------------------------------------

class _Tracker:
    __slots__ = ("ro", "touched", "replaced", "saved", "order", "orders", "marks")

    def __init__(self):
        self.ro = 0
        self.reset()

    def reset(self):
        self.touched, self.replaced, self.saved, self.order, self.orders, self.marks = {}, set(), {}, None, {}, []

    def mark(self, name, key):
        keys = self.touched.get(name)
        if keys is ALL:
            return
        if key is ALL:
            self.touched[name] = ALL
        elif keys is None:
            self.touched[name] = {key}
        else:
            keys.add(key)

    def mark_all(self, name):
        """A whole member (a scan); recorded with its call site when tracing."""
        if self.touched.get(name) is not ALL and os.environ.get(TRACE_ENV):
            frames = traceback.extract_stack(limit=9)[:-3]
            self.marks.append([name, " < ".join(f"{Path(f.filename).name}:{f.lineno}:{f.name}"
                                                for f in reversed(frames))])
        self.mark(name, ALL)


class _Member(dict):
    """A top-level object of the state: marks each key whose value it hands out or changes."""
    __slots__ = ("_t", "_n")

    def _read(self, key):
        if not self._t.ro:
            self._t.mark(self._n, key)

    def _read_all(self):
        if not self._t.ro:
            self._t.mark_all(self._n)

    def _save_order(self):
        if self._n not in self._t.orders:
            self._t.orders[self._n] = list(dict.keys(self))

    def __getitem__(self, key):
        self._read(key)
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        self._read(key)
        return dict.get(self, key, default)

    def setdefault(self, key, default=None):
        self._t.mark(self._n, key)
        return dict.setdefault(self, key, default)

    def __setitem__(self, key, value):
        self._t.mark(self._n, key)
        dict.__setitem__(self, key, value)

    def __delitem__(self, key):
        self._t.mark(self._n, key)
        self._save_order()
        dict.__delitem__(self, key)

    def pop(self, key, *default):
        self._t.mark(self._n, key)
        if dict.__contains__(self, key):
            self._save_order()
        return dict.pop(self, key, *default)

    def popitem(self):
        self._save_order()
        key, value = dict.popitem(self)
        self._t.mark(self._n, key)
        return key, value

    def update(self, *args, **kwargs):
        other = dict(*args, **kwargs)
        for key in other:
            self._t.mark(self._n, key)
        dict.update(self, other)

    def __ior__(self, other):
        self.update(other)
        return self

    def clear(self):
        self._save_order()
        self._t.mark(self._n, ALL)
        dict.clear(self)

    def values(self):
        self._read_all()
        return dict.values(self)

    def items(self):
        self._read_all()
        return dict.items(self)

    def copy(self):
        self._read_all()
        return dict.copy(self)

    __copy__ = copy

    def __or__(self, other):
        self._read_all()
        return dict.__or__(self, other)

    def __ror__(self, other):
        self._read_all()
        return dict.__ror__(self, other)

    def __iter__(self):  # a Python-level __iter__ turns off dict()/{**m}'s C fast path (no marks)
        return dict.__iter__(self)

    def __deepcopy__(self, memo):
        out = memo[id(self)] = {}
        for key, value in dict.items(self):
            out[key] = copy.deepcopy(value, memo)
        return out


class _Root(dict):
    """The top level: hands out members unmarked; any other value, or any replacement, is marked."""
    __slots__ = ("_t",)

    def _read(self, name, value):
        if type(value) is not _Member and not self._t.ro:
            self._t.mark(name, ALL)
        return value

    def _replace(self, name):
        t = self._t
        if name not in t.saved:
            if t.order is None:
                t.order = list(dict.keys(self))
            t.saved[name] = dict.get(self, name, _MISSING)
        t.replaced.add(name)

    def __getitem__(self, name):
        return self._read(name, dict.__getitem__(self, name))

    def get(self, name, default=None):
        return self._read(name, dict.__getitem__(self, name)) if dict.__contains__(self, name) else default

    def __setitem__(self, name, value):
        self._replace(name)
        dict.__setitem__(self, name, value)

    def setdefault(self, name, default=None):
        if dict.__contains__(self, name):
            return self[name]
        self[name] = default
        return default

    def update(self, *args, **kwargs):
        other = dict(*args, **kwargs)
        for name in other:
            self._replace(name)
        dict.update(self, other)

    def __delitem__(self, name):
        self._replace(name)
        dict.__delitem__(self, name)

    def pop(self, name, *default):
        if dict.__contains__(self, name):
            self._replace(name)
        return dict.pop(self, name, *default)

    def clear(self):
        for name in list(dict.keys(self)):
            self._replace(name)
        dict.clear(self)

    def values(self):
        return [self._read(name, value) for name, value in dict.items(self)]

    def items(self):
        return [(name, self._read(name, value)) for name, value in dict.items(self)]

    def __copy__(self):
        return dict(self.items())

    def __deepcopy__(self, memo):
        out = memo[id(self)] = {}
        for name, value in dict.items(self):
            out[name] = copy.deepcopy(value, memo)
        return out


@contextmanager
def read_only(state):
    """Reads of a tracked state inside this block mark nothing (writes still do)."""
    t = getattr(state, "_t", None)
    if t is None:
        yield
        return
    t.ro += 1
    try:
        yield
    finally:
        t.ro -= 1


# ---------------------------------------------------------------------------
# Journal folding (shared by the store, lease reads and load_state)
# ---------------------------------------------------------------------------

def _split_journal(data: bytes):
    """(header base or None, complete lines, byte length of the complete part)."""
    end = data.rfind(b"\n") + 1
    lines = data[:end].split(b"\n")[:-1]
    if not lines:
        return None, [], 0
    return json.loads(lines[0])["base_revision"], [json.loads(line) for line in lines[1:]], end


def _entries_after(base, entries, revision):
    """The journal lines after snapshot ``revision``. A header base other than the snapshot's is
    legal only between a compaction's two replaces, when the journal ends at the snapshot."""
    last = entries[-1]["revision"] if entries else base
    if base is not None and base != revision and last != revision:
        raise ValueError("ledger journal does not belong to its snapshot")
    return _contiguous([entry for entry in entries if entry["revision"] > revision], revision)


def _contiguous(entries, revision):
    for expected, entry in enumerate(entries, revision + 1):
        if entry["revision"] != expected:
            raise ValueError("ledger journal revisions are not contiguous")
    return entries


def _fold(state, entry, changed, added) -> None:
    """Apply one journal line: member deletes, member sets, item deletes, item sets (raw dict calls,
    so a tracked state records nothing). ``changed``/``added`` collect what changed and which members
    (None: the top level) gained keys."""
    for name, key in entry["delete"]:
        if key is None:
            dict.pop(state, name, None)
            changed[name] = ALL
    for name, key, value in entry["set"]:
        if key is None:
            if not dict.__contains__(state, name):
                added.add(None)
            dict.__setitem__(state, name, value)
            changed[name] = ALL
    for name, key in entry["delete"]:
        if key is not None:
            dict.pop(dict.__getitem__(state, name), key, None)
            _note(changed, name, key)
    for name, key, value in entry["set"]:
        if key is not None:
            member = dict.__getitem__(state, name)
            if not dict.__contains__(member, key):
                added.add(name)
            dict.__setitem__(member, key, value)
            _note(changed, name, key)
    dict.__setitem__(state, "revision", entry["revision"])
    changed["revision"] = ALL


def _note(changed, name, key):
    keys = changed.setdefault(name, set())
    if keys is not ALL:
        keys.add(key)


def _sorted(state: dict, added) -> dict:
    """Members (and the top level) that gained keys in their sorted order, as a parsed file has them."""
    for name in added - {None}:
        value = dict.get(state, name)
        if isinstance(value, dict):
            dict.__setitem__(state, name, type(value)(sorted(dict.items(value))) if type(value) is dict
                             else _rebuilt(value, sorted(dict.items(value))))
    if None in added:
        ordered = sorted(dict.items(state))
        dict.clear(state)
        dict.update(state, ordered)
    return state


def _rebuilt(member, items):
    out = _Member(items)
    out._t, out._n = member._t, member._n
    return out


def _stat(path):
    try:
        return Path(path).stat()
    except FileNotFoundError:
        return None


def read_folded(path: Path):
    """Lock-free consistent read of snapshot + journal: (plain state, info).

    Writers replace the snapshot and the journal atomically and only append otherwise, so a read
    retries only when a compaction replaced the snapshot while it was being read."""
    path, journal = Path(path), Path(path).with_name(JOURNAL_FILE)
    for attempt in range(8):
        sid = _file_identity(path.stat())
        text = path.read_text()
        state = json.loads(text)
        version = (state.get("storage") or {}).get("version") if isinstance(state, dict) else None
        jst, data = None, b""
        if version == 3:
            try:
                with journal.open("rb") as handle:
                    jst = os.fstat(handle.fileno())
                    data = handle.read()
            except FileNotFoundError:
                pass
        try:
            base, entries, end = _split_journal(data)
            entries = _entries_after(base, entries, state["revision"])
        except ValueError:
            now = _stat(path)
            if attempt < 7 and (now is None or _file_identity(now) != sid):
                continue
            raise
        now = _stat(path)
        if attempt < 7 and (now is None or _file_identity(now) != sid):
            continue
        added = set()
        snapshot_revision = state["revision"]
        for entry in entries:
            _fold(state, entry, {}, added)
        info = {"sid": sid, "format": version, "snapshot_bytes": len(text), "snapshot_revision": snapshot_revision,
                "j_ino": jst.st_ino if jst else None, "j_off": end, "j_base": base,
                "key": (sid, jst.st_ino if jst else None, jst.st_size if jst else 0)}
        return _sorted(state, added), info
    raise ValueError("ledger snapshot kept changing during a read")


# ---------------------------------------------------------------------------
# The process-wide store
# ---------------------------------------------------------------------------

_STORES: "weakref.WeakValueDictionary[str, Store]" = weakref.WeakValueDictionary()
_STORES_LOCK = threading.Lock()


def store_for(path: Path) -> "Store":
    key = os.path.realpath(path)
    with _STORES_LOCK:
        store = _STORES.get(key)
        if store is None:
            store = _STORES[key] = Store(Path(path))
        return store


class Store:
    def __init__(self, path: Path):
        self.path, self.journal = path, path.with_name(JOURNAL_FILE)
        self.lock = threading.RLock()
        self.tracker = _Tracker()
        self.lease_cache = None  # (files key, revision, {batch_id: lease view}), newest revision seen
        self.lease_lock = threading.Lock()
        self.invalidate()

    def invalidate(self):
        """Forget the in-memory state; the next access loads the files."""
        self.state = self.enc = self.info = None
        self.base = self.view = self.view_text = None
        self.dirty = ALL

    # -- files ---------------------------------------------------------------

    def files_key(self):
        """(snapshot identity, journal inode, journal size) by stat; what lease views are cached under."""
        jst = _stat(self.journal)
        return _file_identity(self.path.stat()), jst.st_ino if jst else None, jst.st_size if jst else 0

    def stale(self) -> bool:
        if self.state is None:
            return True
        key = self.files_key()
        info = self.info
        return key[0] != info["sid"] or (info["format"] == 3 and key[1:] != (info["j_ino"], info["j_off"]))

    def sync(self, validate, *, writer=False):
        """Bring the state up to the committed files. Caller holds ``lock`` (and, to write, the
        exclusive flock: then a partial journal tail is cut and a stale journal header rewritten)."""
        info = self.info
        if self.state is None or _file_identity(self.path.stat()) != info["sid"]:
            self._load(validate)
        elif info["format"] == 3:
            try:
                handle = self.journal.open("rb")
            except FileNotFoundError:
                handle = None
            if handle is None:
                if info["j_ino"] is not None:
                    self._load(validate)
            else:
                with handle:
                    jst = os.fstat(handle.fileno())
                    if jst.st_ino != info["j_ino"] or jst.st_size < info["j_off"]:
                        handle.close()
                        self._load(validate)
                    elif jst.st_size > info["j_off"]:
                        handle.seek(info["j_off"])
                        self._fold_tail(handle.read(), validate)
        if writer and self.info["format"] == 3 and self.info["j_ino"] is not None:
            info = self.info
            jst = _stat(self.journal)
            if info["j_base"] != info["snapshot_revision"]:
                self._new_journal(dict.__getitem__(self.state, "revision"))
            elif jst is not None and jst.st_size > info["j_off"]:
                os.truncate(self.journal, info["j_off"])  # an uncommitted partial line of a crashed writer

    def _load(self, validate):
        self.invalidate()
        state, info = read_folded(self.path)
        validate(state, None)
        enc, root = {}, _Root()
        root._t = self.tracker
        for name, value in state.items():
            if _itemwise(value):
                enc[name] = {key: _encode(item) for key, item in value.items()}
                value = _rebuilt(_Owner(self.tracker, name), value.items())
            else:
                enc[name] = _encode(value)
            dict.__setitem__(root, name, value)
        self.state, self.enc, self.info = root, enc, info

    def _fold_tail(self, data: bytes, validate):
        end = data.rfind(b"\n") + 1
        if not end:
            return
        state, changed, added = self.state, {}, set()
        try:
            entries = _contiguous([json.loads(line) for line in data[:end].split(b"\n")[:-1]],
                                  dict.__getitem__(state, "revision"))
            for entry in entries:
                _fold(state, entry, changed, added)
            with read_only(state):
                validate(state, changed)
            for name, keys in changed.items():
                self._reindex(name, keys)
            _sorted(state, added)
        except BaseException:
            self.invalidate()
            raise
        self.info["j_off"] += end
        self._dirty(changed)

    def _reindex(self, name, keys):
        """Encodings (and member wrapping) of what a fold changed."""
        state, enc = self.state, self.enc
        if not dict.__contains__(state, name):
            enc.pop(name, None)
            return
        value = dict.__getitem__(state, name)
        if keys is ALL or not isinstance(enc.get(name), dict):
            self._install(name, value)
            return
        for key in keys:
            if dict.__contains__(value, key):
                enc[name][key] = _encode(dict.__getitem__(value, key))
            else:
                enc[name].pop(key, None)

    def _install(self, name, value, items=None):
        """Put a whole member value (fresh, unshared) into the state and its encodings."""
        if _itemwise(value):
            self.enc[name] = items if items is not None else {k: _encode(v) for k, v in dict.items(value)}
            value = _rebuilt(_Owner(self.tracker, name), dict.items(value))
        else:
            self.enc[name] = _encode(value)
        dict.__setitem__(self.state, name, value)

    def _dirty(self, changed):
        if self.dirty is ALL:
            return
        for name, keys in changed.items():
            if keys is ALL or self.dirty.get(name) is ALL:
                self.dirty[name] = ALL
            else:
                self.dirty.setdefault(name, set()).update(keys)

    def committed_text(self) -> str:
        """The canonical encoding of the committed state (the bytes of one rewritten file)."""
        return "{" + ",".join(_encode(name) + ":" + (value if isinstance(value, str) else _join(value))
                              for name, value in sorted(self.enc.items())) + "}"

    def _new_journal(self, base: int):
        """A fresh journal holding only its header (written atomically)."""
        identity = _durable_write(self.journal, _header(base))
        self.info.update(j_ino=identity[0], j_off=identity[2], j_base=base, snapshot_revision=base)

    # -- mutation ------------------------------------------------------------

    def begin(self):
        """The state for one mutation (caller holds the flock and ``lock`` and has synced)."""
        self.tracker.reset()
        if os.environ.get(REUSE_CHECK_ENV):
            with read_only(self.state):
                if _encode(self.state) != self.committed_text():
                    # Test runs only: the kept state was changed through a shared reference after
                    # its commit, which this mutation would otherwise commit silently.
                    raise AssertionError("kept ledger state changed after its commit (shared reference)")
            self._check_view()
        return self.state

    def collect(self) -> list:
        """The changes of the running mutation in fold order: (name, key, text, items), key None for a
        whole member, text None for a delete, items the per-item texts of a whole object member."""
        t, state, enc = self.tracker, self.state, self.enc
        if not all(isinstance(name, str) for name in dict.keys(state)):
            raise TypeError("ledger state keys must be strings")
        deletes, sets, item_deletes, item_sets = [], [], [], []
        with read_only(state):
            for name in sorted((set(t.touched) | t.replaced) - {"revision"}):
                old = enc.get(name)
                if not dict.__contains__(state, name):
                    if old is not None:
                        deletes.append((name, None, None, None))
                    continue
                value = dict.__getitem__(state, name)
                if isinstance(old, dict) and _itemwise(value):
                    keys = t.touched.get(name, ())
                    if keys is ALL or name in t.replaced:
                        keys = set(dict.keys(value)) | set(old)
                    for key in sorted(keys):
                        if dict.__contains__(value, key):
                            text = _encode(dict.__getitem__(value, key))
                            if old.get(key) != text:
                                item_sets.append((name, key, text, None))
                        elif key in old:
                            item_deletes.append((name, key, None, None))
                elif _itemwise(value):
                    items = {key: _encode(item) for key, item in dict.items(value)}
                    sets.append((name, None, _join(items), items))
                else:
                    text = _encode(value)
                    if text != old:
                        sets.append((name, None, text, None))
        return deletes + sets + item_deletes + item_sets

    def rollback(self):
        """Undo the running mutation in memory: restore what it touched from the committed encodings."""
        t, state, enc = self.tracker, self.state, self.enc
        try:
            for name, value in t.saved.items():
                if value is _MISSING:
                    dict.pop(state, name, None)
                else:
                    dict.__setitem__(state, name, value)
            if t.order is not None:
                ordered = [(name, dict.__getitem__(state, name)) for name in t.order if dict.__contains__(state, name)]
                dict.clear(state)
                dict.update(state, ordered)
            for name in set(t.touched) | t.replaced:
                old = enc.get(name)
                if old is None:
                    dict.pop(state, name, None)
                elif isinstance(old, str):
                    dict.__setitem__(state, name, json.loads(old))
                else:
                    member = dict.__getitem__(state, name)
                    keys = t.touched.get(name, ())
                    for key in (set(dict.keys(member)) | set(old) if keys is ALL else keys):
                        if key in old:
                            dict.__setitem__(member, key, json.loads(old[key]))
                        else:
                            dict.pop(member, key, None)
                    if name in t.orders:
                        ordered = [(key, dict.__getitem__(member, key)) for key in t.orders[name]]
                        dict.clear(member)
                        dict.update(member, ordered)
        except BaseException:
            self.invalidate()
            raise
        finally:
            t.reset()

    def finish(self):
        """After a mutation that commits nothing: keep replaced object members tracked."""
        t = self.tracker
        for name in t.replaced:
            value = dict.get(self.state, name)
            if _itemwise(value) and type(value) is not _Member:
                dict.__setitem__(self.state, name, _rebuilt(_Owner(t, name), dict.items(value)))
        t.reset()

    def commit(self, ops, *, event: str, append_events, descriptor, trace=None) -> tuple:
        """Commit ``ops`` as the next revision; returns the files key of the commit.

        Order: the events log line (fsync), then the journal line (fsync). The commit stands once its
        journal line has landed; before that, any failure undoes the mutation in memory and raises.
        A ledger loaded from storage version 2 is upgraded by its first commit: the commit writes a
        version-3 snapshot instead of a journal line."""
        state, info = self.state, self.info
        revision = dict.__getitem__(state, "revision") + 1
        upgrade = info["format"] != 3
        line = None
        try:
            if upgrade:
                state["storage"] = descriptor
                ops = self.collect()
            else:
                line = _line(ops, event, revision)
            dict.__setitem__(state, "revision", revision)
            append_events(revision)
            if upgrade:
                with read_only(state):
                    text = _encode(state)
                self._write_snapshot(text, revision)
            else:
                self._append(line, revision - 1)
        except BaseException:
            dict.__setitem__(state, "revision", revision - 1)
            self.rollback()
            raise
        try:
            if trace:
                self._trace(trace, event, ops, line)
            self._publish(ops, revision)
            if upgrade:
                info["format"] = 3
                self._new_journal(revision)
            elif info["j_off"] > max(info["snapshot_bytes"], COMPACT_MIN_BYTES):
                self._compact(revision)
            if os.environ.get(REUSE_CHECK_ENV):
                with read_only(state):
                    if self.committed_text() != _encode(state):
                        raise AssertionError("ledger encodings differ from the committed state")
        except OSError:
            logging.getLogger(__name__).exception("ledger housekeeping after commit %s failed", revision)
            self.invalidate()  # the commit stands; the next access loads the files
            return None
        except BaseException:
            self.invalidate()
            raise
        return self.files_key()

    def _write_snapshot(self, text: str, revision: int):
        try:
            sid = _durable_write(self.path, text)
        except OSError:
            # The replace can land before a later step (the directory fsync) fails. Under the
            # exclusive lock the file holding these bytes is this commit, so it stands.
            try:
                landed = self.path.read_bytes() == text.encode()
            except OSError:
                landed = False
            if not landed:
                raise
            sid = _file_identity(self.path.stat())
        self.info.update(sid=sid, snapshot_bytes=len(text), snapshot_revision=revision)

    def _append(self, line: bytes, base: int):
        """Append one journal line (fsync); the first line creates the journal with its header."""
        info = self.info
        created = info["j_ino"] is None
        offset = 0 if created else info["j_off"]
        data = _header(base).encode() + line if created else line
        try:
            ino = _append_journal(self.journal, data, offset, created)
        except OSError:
            # Like a replace, an append can land before a later step fails; then it is this commit.
            if not self._landed(offset, data):
                if not created:  # a partial new journal is ignored and rewritten by the next writer
                    try:
                        os.truncate(self.journal, offset)
                    except OSError:
                        pass
                raise
            ino = self.journal.stat().st_ino
        if created:
            info.update(j_ino=ino, j_base=base, snapshot_revision=base)
        info["j_off"] = offset + len(data)

    def _landed(self, offset, data) -> bool:
        try:
            with self.journal.open("rb") as handle:
                handle.seek(offset)
                return handle.read() == data
        except OSError:
            return False

    def _publish(self, ops, revision):
        """Committed: update the encodings and put fresh decodes of the changed items into the state."""
        state, changed = self.state, {"revision": ALL}
        self.enc["revision"] = _encode(revision)
        for name, key, text, items in ops:
            if key is None:
                if text is None:
                    dict.pop(state, name, None)
                    self.enc.pop(name, None)
                else:
                    current = dict.get(state, name)
                    if items is not None and isinstance(current, dict):  # the writer's key order
                        value = {k: json.loads(items[k]) for k in dict.keys(current)}
                    else:
                        value = json.loads(text)
                    self._install(name, value, items)
                changed[name] = ALL
            else:
                member = dict.__getitem__(state, name)
                if type(member) is not _Member:  # a replaced object member, diffed per item
                    member = _rebuilt(_Owner(self.tracker, name), dict.items(member))
                    dict.__setitem__(state, name, member)
                if text is None:
                    self.enc[name].pop(key, None)
                else:
                    dict.__setitem__(member, key, json.loads(text))
                    self.enc[name][key] = text
                _note(changed, name, key)
        self.finish()
        self._dirty(changed)

    def _compact(self, revision):
        text = self.committed_text()
        with read_only(self.state):
            full = _encode(self.state)
        if text != full:
            if os.environ.get(REUSE_CHECK_ENV):
                raise AssertionError("ledger encodings differ from the committed state at compaction")
            logging.getLogger(__name__).error("ledger encodings differ from the state at revision %s; "
                                              "the snapshot is written from the state", revision)
            text = full
        self._write_snapshot(text, revision)
        self._new_journal(revision)

    def _trace(self, path, event, ops, line):
        t = self.tracker
        touched = sum((len(v) if isinstance(v := dict.get(self.state, n), dict) else 1) if k is ALL else len(k)
                      for n, k in t.touched.items())
        with open(path, "a") as handle:
            handle.write(json.dumps({"event": event, "touched_items": touched,
                                     "encoded_bytes": len(line) if line else None, "ops": len(ops),
                                     "whole_member_marks": t.marks}) + "\n")

    # -- views ---------------------------------------------------------------

    def read_view(self, prepare):
        """The shared read-only view of the committed state: plain dicts in sorted key order, rebuilt
        from the encodings of what changed since the last view (unchanged members and items are shared)."""
        if self.view is not None and not self.dirty:
            return self.view
        self._check_view()
        old, enc = self.base, self.enc
        if old is None or self.dirty is ALL:
            base, changed = json.loads(self.committed_text()), None
        else:
            base, changed = {}, self.dirty
            for name in sorted(enc):
                value, keys = enc[name], changed.get(name)
                previous = old.get(name, _MISSING)
                if keys is None and previous is not _MISSING:
                    base[name] = previous
                elif isinstance(value, str):
                    base[name] = json.loads(value)
                elif (keys is not ALL and isinstance(previous, dict)
                      and all((key in previous) == (key in value) for key in keys)):
                    member = base[name] = dict(previous)
                    for key in keys:
                        if key in value:
                            member[key] = json.loads(value[key])
                else:
                    reuse = previous if keys is not ALL and isinstance(previous, dict) else {}
                    base[name] = {key: reuse[key] if key in reuse and key not in keys else json.loads(value[key])
                                  for key in sorted(value)}
        view = prepare(base, changed)
        self.base, self.view, self.dirty = base, view, {}
        if os.environ.get(REUSE_CHECK_ENV):
            self.view_text = _encode(view)
        return view

    def _check_view(self):
        if self.view_text is not None and _encode(self.view) != self.view_text:
            raise AssertionError("a ledger view was changed after it was handed out")

    def keep_lease_views(self, key, revision: int, views: dict) -> tuple:
        """Store committed lease views unless a newer revision is already stored; return the newest."""
        with self.lease_lock:
            cached = self.lease_cache
            if cached is None or revision >= cached[1]:
                self.lease_cache = cached = (key, revision, views)
            return cached


def _append_journal(path: Path, data: bytes, offset: int, create: bool) -> int:
    """Append ``data`` at ``offset`` (the journal's committed end), fsync it; returns the inode."""
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | (os.O_CREAT | os.O_EXCL if create else 0), 0o644)
    try:
        if os.fstat(fd).st_size != offset:
            raise ValueError("ledger journal changed under the exclusive lock")
        rest = memoryview(data)
        while rest:
            rest = rest[os.write(fd, rest):]
        os.fsync(fd)
        ino = os.fstat(fd).st_ino
    finally:
        os.close(fd)
    if create:
        _fsync_dir(path.parent)
    return ino


class _Owner:
    """What ``_rebuilt`` needs to make a member: the tracker and the member name."""
    __slots__ = ("_t", "_n")

    def __init__(self, tracker, name):
        self._t, self._n = tracker, name


def _line(ops, event: str, revision: int) -> bytes:
    """One journal line, assembled from the per-item texts (no re-encode)."""
    def key(value):
        return "null" if value is None else _encode(value)
    deletes = ",".join(f"[{_encode(name)},{key(k)}]" for name, k, text, _ in ops if text is None)
    sets = ",".join(f"[{_encode(name)},{key(k)},{text}]" for name, k, text, _ in ops if text is not None)
    return (f'{{"delete":[{deletes}],"event":{_encode(event)},"revision":{revision},"set":[{sets}]}}\n').encode()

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

import bisect
import copy
import itertools
import json
import logging
import math
import os
import tempfile
import threading
import weakref
from contextlib import contextmanager
from pathlib import Path

JOURNAL_FILE = "sequence_tranches.journal.jsonl"
COMPACT_MIN_BYTES = 1 << 20
#: Set (by the test suite) to check every commit against a full encoding (see ``Store.begin``).
REUSE_CHECK_ENV = "TREX_CHECK_LEDGER_REUSE"
ALL = type("All", (), {"__repr__": lambda self: "ALL"})()  # every key of a member
_MISSING = object()


#: Canonical compact JSON; sha256 of these bytes equals identity.digest(value). (``json.dumps`` with these
#: arguments builds this encoder on every call.)
_encode = json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode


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

class _Unconfirmed(OSError):
    """A commit's bytes landed but their file identity could not be read: the commit stands."""


class _Tracker:
    __slots__ = ("ro", "touched", "replaced", "saved", "order", "orders", "store", "sp")

    def __init__(self):
        self.ro, self.store, self.sp = 0, None, None
        self.reset()

    def reset(self):
        self.touched, self.replaced, self.saved, self.order, self.orders = {}, set(), {}, None, {}

    def mark(self, name, key):
        if self.sp is not None:
            self.sp.save(name, key)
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
        """A whole member (a scan)."""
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
        if dict.__len__(self):
            self._t.mark(self._n, next(dict.__reversed__(self)))
        self._save_order()
        return dict.popitem(self)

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
        if t.sp is not None:
            t.sp.save_root(name)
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


class _Savepoint:
    """What a trial change of the tracked state touches, copied when first touched (``savepoint``)."""

    def __init__(self, state):
        self.state, self.items, self.roots, self.orders, self.whole = state, {}, {}, {}, set()
        self.root_order, self.active = list(dict.keys(state)), True

    def save(self, name, key):
        value = dict.get(self.state, name, _MISSING)
        if type(value) is not _Member:
            if name not in self.roots:
                self.roots[name] = value if value is _MISSING else copy.deepcopy(value)
            return
        if name in self.whole:
            return
        if name not in self.orders:
            self.orders[name] = list(dict.keys(value))
        for k in (dict.keys(value) if key is ALL else (key,)):
            if (name, k) not in self.items:
                item = dict.get(value, k, _MISSING)
                self.items[name, k] = item if item is _MISSING else copy.deepcopy(item)

    def save_root(self, name):
        """Before ``name`` is replaced: a member is put back as the object it is (its touched items are
        saved separately); any other value as a copy."""
        if name not in self.roots:
            value = dict.get(self.state, name, _MISSING)
            self.roots[name] = value if value is _MISSING or type(value) is _Member else copy.deepcopy(value)
            if type(value) is _Member:
                self.whole.add(name)

    def undo(self):
        """Put back what the trial changed, in place: a dict or list item keeps its identity."""
        if not self.active:
            return
        self.active = False
        state = self.state
        state._t.sp = None
        for name, value in self.roots.items():
            if value is _MISSING:
                dict.pop(state, name, None)
            else:
                dict.__setitem__(state, name, value)
        _reorder(state, self.root_order)
        for (name, key), saved in self.items.items():
            member = dict.get(state, name)
            if member is None:
                continue
            current = dict.get(member, key, _MISSING)
            if saved is _MISSING:
                dict.pop(member, key, None)
            elif type(current) is dict and type(saved) is dict:
                current.clear()
                current.update(saved)
            elif type(current) is list and type(saved) is list:
                current[:] = saved
            else:
                dict.__setitem__(member, key, saved)
        for name, order in self.orders.items():
            _reorder(dict.__getitem__(state, name), order)


def _reorder(mapping, order):
    if list(dict.keys(mapping)) != order:
        items = [(key, dict.__getitem__(mapping, key)) for key in order]
        dict.clear(mapping)
        dict.update(mapping, items)


@contextmanager
def savepoint(state):
    """A trial change of ``state``: yields ``(trial, undo)``.

    For a store's tracked state, ``trial`` is ``state`` itself: what the trial touches is copied when first
    touched, and ``undo()`` (also run when the block raises) puts it back in place, so an item object a
    caller holds stays the state's item. For any other dict, ``trial`` is a deep copy that replaces the
    contents of ``state`` when the block ends without ``undo()``."""
    t = getattr(state, "_t", None)
    if t is None:
        trial, undone = copy.deepcopy(state), []
        yield trial, lambda: undone.append(True)
        if not undone:
            state.clear()
            state.update(trial)
        return
    if t.sp is not None:
        raise RuntimeError("nested ledger savepoint")
    sp = t.sp = _Savepoint(state)
    try:
        yield state, sp.undo
    except BaseException:
        sp.undo()
        raise
    finally:
        t.sp = None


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
# Per-item derived values: aggregate terms and indexes (results equal the full scans)
# ---------------------------------------------------------------------------

def _plain(value) -> bool:
    """A float whose position among equal values cannot change a sort result (not -0.0)."""
    return type(value) is float and (value != 0. or math.copysign(1., value) > 0)


class _Derived:
    """``fn(item, *params)`` of every item of one member of the committed state, in member order (the
    sorted key order every committed member has, as in a parsed snapshot). ``kind`` "index" also
    keeps value -> keys of the items whose value tuple holds it; "sorted" the sorted values of all tuples."""
    __slots__ = ("kind", "keys", "vals", "index", "values", "special")

    def __init__(self, kind, member, fn, params):
        self.kind, self.keys = kind, list(dict.keys(member))
        if self.keys != sorted(self.keys):
            raise ValueError("member not in sorted key order")
        self.vals = [fn(item, *params) for item in dict.values(member)]
        self.index, self.values, self.special = {}, [], 0
        for key, val in zip(self.keys, self.vals):
            self._add(key, val, build=True)
        if kind == "sorted":
            self.values.sort()

    def _add(self, key, val, build=False):
        if self.kind == "index":
            for v in set(val):
                keys = self.index.setdefault(v, [])
                keys.append(key) if build else bisect.insort(keys, key)
        elif self.kind == "sorted":
            for v in val:
                if not _plain(v):
                    self.special += 1
                elif build:
                    self.values.append(v)
                else:
                    bisect.insort(self.values, v)

    def _remove(self, key, val):
        if self.kind == "index":
            for v in set(val):
                keys = self.index[v]
                del keys[bisect.bisect_left(keys, key)]
                if not keys:
                    del self.index[v]
        elif self.kind == "sorted":
            for v in val:
                if _plain(v):
                    del self.values[bisect.bisect_left(self.values, v)]
                else:
                    self.special -= 1

    def _find(self, key):
        i = bisect.bisect_left(self.keys, key)
        return i, i < len(self.keys) and self.keys[i] == key

    def update(self, member, key, fn, params):
        """Follow one committed change of ``key``."""
        i, present = self._find(key)
        if present:
            self._remove(key, self.vals[i])
        if dict.__contains__(member, key):
            val = fn(dict.__getitem__(member, key), *params)
            if present:
                self.vals[i] = val
            else:
                self.keys.insert(i, key)
                self.vals.insert(i, val)
            self._add(key, val)
        elif present:
            del self.keys[i], self.vals[i]

    def overlay(self, member, touched, fn, params):
        """The running mutation's changes: ([(position, key, value)] of touched committed items,
        [(key, value)] of the items it added, in member order); None unless the member is the committed
        keys plus a tail of added keys (no delete)."""
        existing, added = [], 0
        for key in touched:
            i, present = self._find(key)
            if not dict.__contains__(member, key):
                if present:
                    return None
            elif present:
                existing.append((i, key, fn(dict.__getitem__(member, key), *params)))
            else:
                added += 1
        if len(member) - len(self.keys) != added:
            return None
        tail = list(itertools.islice(reversed(member), added))[::-1]
        return existing, [(key, fn(dict.__getitem__(member, key), *params)) for key in tail]

    def result(self, value, existing=(), new=()):
        if self.kind == "terms":
            vals = list(self.vals)
            for i, _, val in existing:
                vals[i] = val
            vals.extend(val for _, val in new)
            return vals
        if self.kind == "index":
            changed = {key for _, key, _ in existing}
            keys = [key for key in self.index.get(value, ()) if key not in changed]
            keys += [key for _, key, val in existing if value in val]
            return sorted(keys) + [key for key, val in new if value in val]
        values, special = list(self.values), self.special
        for i, _, val in existing:
            for v in self.vals[i]:
                if _plain(v):
                    del values[bisect.bisect_left(values, v)]
                else:
                    special -= 1
        for val in [val for _, _, val in existing] + [val for _, val in new]:
            for v in val:
                if _plain(v):
                    bisect.insort(values, v)
                else:
                    special += 1
        return None if special else values


def _derived(kind, state, name, fn, params, value, optional):
    """The kept result for ``state`` (this process's ledger state or a member of its current view)
    checked against the full scan in test runs, or the full scan."""
    if optional and not dict.__contains__(state, name):
        return None
    member = dict.__getitem__(state, name)
    store, got = _store_of(state, name, member), None
    if store is not None:
        got = store.derived(kind, state, name, member, fn, params, value)
    if got is None or os.environ.get(REUSE_CHECK_ENV):
        vals = [fn(item, *params) for item in dict.values(member)] if isinstance(member, dict) else None
        if vals is None:
            raise TypeError(f"ledger member {name} is not an object")
        full = (vals if kind == "terms" else
                [key for key, val in zip(dict.keys(member), vals) if value in val] if kind == "index" else
                sorted(itertools.chain.from_iterable(vals)))
        if got is not None and repr(got) != repr(full):
            raise AssertionError(f"kept ledger {kind} of {name} differ from the full scan")
        got = full
    return got


def item_terms(state, name, fn, *params, optional=False) -> list:
    """``[fn(item, *params) for item in state[name].values()]``, kept per item for the ledger state.
    ``fn`` must be a pure function of the item and ``params``. ``optional``: [] when ``name`` is absent."""
    got = _derived("terms", state, name, fn, params, None, optional)
    return [] if got is None else got


def keys_with(state, name, fn, value, *params, optional=False) -> list:
    """Keys of ``state[name]``, in member order, whose ``fn(item, *params)`` (a tuple) holds ``value``."""
    got = _derived("index", state, name, fn, params, value, optional)
    return [] if got is None else got


def sorted_values(state, name, fn, *params) -> list:
    """``sorted(v for item in state[name].values() for v in fn(item, *params))``."""
    return _derived("sorted", state, name, fn, params, None, False)


def shared_members(state, names):
    """The store whose own state ``state`` is, or whose current view holds ``state``'s ``names`` members; else None."""
    if getattr(state, "_t", None) is not None:
        return _store_of(state, None, None)
    members = [dict.get(state, name) for name in names]
    with _STORES_LOCK:
        stores = list(_STORES.values())
    for store in stores:
        with store.dlock:
            view = store.vmembers
            if view is not None and all(member is not None and view.get(name) is member
                                        for name, member in zip(names, members)):
                return store
    return None


def _store_of(state, name, member):
    t = getattr(state, "_t", None)
    if t is not None:
        store = t.store() if t.store is not None else None
        return store if store is not None and store.state is state else None
    with _STORES_LOCK:
        stores = list(_STORES.values())
    for store in stores:
        view = store.vmembers
        if view is not None and view.get(name) is member:
            return store
    return None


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


def _journal_base(handle):
    """The base revision of the journal header (None without a complete header line); seeks."""
    handle.seek(0)
    head = handle.readline()
    try:
        return json.loads(head)["base_revision"] if head.endswith(b"\n") else None
    except (ValueError, KeyError, TypeError):
        return None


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
                "key": (sid, jst.st_ino if jst else None, jst.st_size if jst else 0, base)}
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
        self.tracker.store = weakref.ref(self)
        self.lease_cache = None  # (files key, revision, {batch_id: lease view}), newest revision seen
        self.lease_lock = threading.Lock()
        # Derived values (``item_terms``/``keys_with``/``sorted_values``) of the committed state, at
        # revision ``drev``; ``dlock`` guards them and the view members against view readers.
        self.dlock = threading.Lock()
        self.entries, self.wanted, self.busy = {}, set(), False
        self.evidence = {}  # tranches._evidence: kept launch evidence of this store's state and views
        self.invalidate()

    def invalidate(self):
        """Forget the in-memory state; the next access loads the files."""
        self.state = self.enc = self.info = None
        self.base = self.view = self.view_text = None
        self.dirty = ALL
        self.evidence = {}
        with self.dlock:
            self.entries, self.vmembers, self.vrev, self.drev = {}, None, None, None

    # -- files ---------------------------------------------------------------

    def files_key(self):
        """(snapshot identity, journal inode, size, header base); what lease views are cached under. The
        base tells apart a recovered journal that reuses the inode and reaches the same size."""
        try:
            handle = self.journal.open("rb")
        except FileNotFoundError:
            return _file_identity(self.path.stat()), None, 0, None
        with handle:
            jst = os.fstat(handle.fileno())
            return _file_identity(self.path.stat()), jst.st_ino, jst.st_size, _journal_base(handle)

    def stale(self) -> bool:
        state, info = self.state, self.info  # another thread may invalidate() meanwhile
        if state is None or info is None:
            return True
        key = self.files_key()
        return key[0] != info["sid"] or (info["format"] == 3
                                         and key[1:] != (info["j_ino"], info["j_off"], info["j_base"]))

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
                    if (jst.st_ino != info["j_ino"] or jst.st_size < info["j_off"]
                            or _journal_base(handle) != info["j_base"]):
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
        self.dirty = {}  # validated whole; a view validates only what changes after this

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
        self._refresh(changed)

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
        self._build()
        self.busy = True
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
                        ordered = [(key, dict.__getitem__(member, key)) for key in t.orders[name]
                                   if dict.__contains__(member, key)]  # not a key this mutation added
                        dict.clear(member)
                        dict.update(member, ordered)
        except BaseException:
            self.invalidate()
            raise
        finally:
            t.reset()
            self.busy = False

    def finish(self, added=()):
        """After a mutation: keep replaced object members tracked, and every member (and the top level)
        whose keys it added or deleted in sorted key order, as a parsed snapshot has them."""
        t = self.tracker
        for name in t.replaced:
            value = dict.get(self.state, name)
            if _itemwise(value) and type(value) is not _Member:
                dict.__setitem__(self.state, name, _rebuilt(_Owner(t, name), dict.items(value)))
        _sorted(self.state, set(added) | set(t.orders) | ({None} if t.order is not None else set()))
        t.reset()
        self.busy = False

    def commit(self, ops, *, event: str, append_events, descriptor) -> tuple:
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
        except _Unconfirmed:
            logging.getLogger(__name__).exception("ledger commit %s landed without its file identity", revision)
            self.tracker.reset()
            self.busy = False
            self.invalidate()  # the commit stands; the next access loads the files
            return None
        except BaseException:
            dict.__setitem__(state, "revision", revision - 1)
            self.rollback()
            raise
        try:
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
        try:
            return self.files_key()
        except OSError:
            logging.getLogger(__name__).exception("ledger files of commit %s could not be read", revision)
            self.invalidate()  # the commit stands; the next access loads the files
            return None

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
            try:
                sid = _file_identity(self.path.stat())
            except OSError as exc:
                raise _Unconfirmed("ledger snapshot landed; its identity is unknown") from exc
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
            logging.getLogger(__name__).exception(
                "ledger journal line of commit %s landed but its write or fsync failed; the commit stands", base + 1)
            try:
                ino = self.journal.stat().st_ino
            except OSError as exc:
                raise _Unconfirmed("ledger journal line landed; its identity is unknown") from exc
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
        state, changed, added = self.state, {"revision": ALL}, set()
        self.enc["revision"] = _encode(revision)
        for name, key, text, items in ops:
            if key is None:
                if text is None:
                    dict.pop(state, name, None)
                    self.enc.pop(name, None)
                else:
                    if name not in self.enc:
                        added.add(None)
                    self._install(name, json.loads(text), items)
                changed[name] = ALL
            else:
                member = dict.__getitem__(state, name)
                if type(member) is not _Member:  # a replaced object member, diffed per item
                    member = _rebuilt(_Owner(self.tracker, name), dict.items(member))
                    dict.__setitem__(state, name, member)
                if text is None:
                    self.enc[name].pop(key, None)
                else:
                    if key not in self.enc[name]:
                        added.add(name)
                    dict.__setitem__(member, key, json.loads(text))
                    self.enc[name][key] = text
                _note(changed, name, key)
        self.finish(added)
        self._dirty(changed)
        self._refresh(changed)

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

    # -- views ---------------------------------------------------------------

    def read_view(self, prepare):
        """The shared read-only view of the committed state: plain dicts in sorted key order, rebuilt
        from the encodings of what changed since the last view (unchanged members and items are shared)."""
        if self.view is not None and not self.dirty:
            return self.view
        self._check_view()
        old, enc = self.base, self.enc
        if old is None or self.dirty is ALL:
            base, changed = json.loads(self.committed_text()), (None if self.dirty is ALL else self.dirty)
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
        if not self.busy:
            self._build()
        with self.dlock:
            self.vmembers = {name: value for name, value in base.items() if isinstance(value, dict)}
            self.vrev = base.get("revision")
        view = prepare(base, changed)
        self.base, self.view, self.dirty = base, view, {}
        if os.environ.get(REUSE_CHECK_ENV):
            self.view_text = _encode(view)
        return view

    def _check_view(self):
        if self.view_text is not None and _encode(self.view) != self.view_text:
            raise AssertionError("a ledger view was changed after it was handed out")

    # -- derived values --------------------------------------------------------

    def derived(self, kind, state, name, member, fn, params, value):
        """The kept result of ``fn`` over ``member`` of ``state`` (this store's state, or a member of
        its current view), or None: compute it in full (a missing entry is built at the next
        ``begin``/``read_view``, when the state is the committed one)."""
        spec = (kind, name, fn, params)
        overlay = state is self.state and self.busy
        if overlay:
            t = self.tracker
            touched = t.touched.get(name, ())
            if touched is ALL or name in t.replaced or name in t.orders:
                return None
        with self.dlock:
            # A view member is used only while it is still this store's current view, at the entries' revision.
            if state is not self.state and (self.vrev is None or self.vrev != self.drev or self.vmembers is None
                                            or self.vmembers.get(name) is not member):
                return None
            entry = self.entries.get(spec)
            if entry is None:
                self.wanted.add(spec)
                return None
            if not overlay:
                return entry.result(value)
            changes = entry.overlay(member, touched, fn, params)
            return None if changes is None else entry.result(value, *changes)

    def _build(self):
        """Build the wanted entries from the committed state (caller holds ``lock``, no mutation runs)."""
        if not self.wanted or self.state is None:
            return
        with self.dlock:
            for spec in list(self.wanted):
                self.wanted.discard(spec)
                kind, name, fn, params = spec
                member = dict.get(self.state, name)
                if _itemwise(member):
                    try:
                        self.entries[spec] = _Derived(kind, member, fn, params)
                    except Exception:  # noqa: BLE001 - not kept; the full scan raises it to its caller
                        pass
            self.drev = dict.__getitem__(self.state, "revision")

    def _refresh(self, changed):
        """Follow committed changes (own commits and folds) in the entries."""
        with self.dlock:
            for spec, entry in list(self.entries.items()):
                kind, name, fn, params = spec
                keys = changed.get(name)
                if keys is None:
                    continue
                member = dict.get(self.state, name)
                try:
                    # The entry was built from an itemwise member; only changed keys can break that.
                    if keys is ALL or not isinstance(member, dict) or not all(isinstance(k, str) for k in keys):
                        del self.entries[spec]
                        self.entries[spec] = _Derived(kind, member, fn, params)
                    else:
                        for key in keys:
                            entry.update(member, key, fn, params)
                except Exception:  # noqa: BLE001 - not kept; the full scan raises it to its caller
                    self.entries.pop(spec, None)
            self.drev = dict.__getitem__(self.state, "revision")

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

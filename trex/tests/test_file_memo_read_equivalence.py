"""Memoized file and record reads give identical outcomes with less repeated work.

- trex.file_memo: file digests and verification outcomes memoized by exact file identity;
- campaign_runtime.parent_geometry: per-row AF2-report verification and frozen copies memoized;
- clustering_cache / structural_roots: root-pool file hashes memoized;
- Archive.iter_records: a grown JSONL file parses only its new lines;
- structural-root pool Foldseek threads (default 8, capped by the available CPUs);
- evidence_view and queue_approved_generation skip copies of private or compared-only rows.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex import archive as archive_module
from trex import clustering_cache as cache
from trex import file_memo, structural_roots
from trex.af2_observation import file_sha256
from trex.archive import Archive
from trex.execution import campaign_runtime as runtime
from trex.execution.tranche_controller import TrancheController
from trex.foldseek_clusterer import easy_cluster_options
from trex.schemas import ResultRecord, to_jsonable
from trex.structural_roots import POOL_SCOPE, root_clusters
from trex.tests.fixtures.archive import _result
from trex.tests.fixtures.tranche_controller import write_pdb
from trex.tests.fixtures.structural_roots_supply_and_pools import GENERATORS, _stub_clusters, lineage  # noqa: F401
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign  # noqa: F401


@pytest.fixture
def no_margin(monkeypatch):
    """Files written by a test are read back at once; with the racy-timestamp margin they would never be
    stored, so equivalence tests treat every observed identity as settled. This does not depend on the
    wall clock vs filesystem clock ordering (the margin has its own tests)."""
    monkeypatch.setattr(file_memo, "settled", lambda sig, now_ns: sig is not None)
    file_memo.clear()
    yield
    file_memo.clear()


def _rewrite(path: Path, text: str) -> None:
    """Change content in place (same inode); the identity changes through size/mtime/ctime."""
    before = os.stat(path)
    path.write_text(text)
    after = os.stat(path)
    if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) == (before.st_size, before.st_mtime_ns,
                                                                  before.st_ctime_ns):
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1))


# --------------------------------------------------------------------------------------- file_memo
def test_sha256_matches_a_fresh_hash_across_rewrites_and_replacement(tmp_path, no_margin):
    path = tmp_path / "a.pdb"
    path.write_text("ATOM 1\n")
    assert file_memo.sha256(path) == file_sha256(path) == file_memo.sha256(path)
    _rewrite(path, "ATOM 2\n")
    assert file_memo.sha256(path) == file_sha256(path)
    replacement = tmp_path / "b.pdb"
    replacement.write_text("ATOM 3 replaced\n")
    os.replace(replacement, path)
    assert file_memo.sha256(path) == file_sha256(path)


def test_a_hit_does_not_call_the_hash_function_again(tmp_path, no_margin):
    path = tmp_path / "a.pdb"
    path.write_text("x")
    calls = []

    def compute(p):
        calls.append(p)
        return file_sha256(p)
    assert file_memo.sha256(path, compute) == file_memo.sha256(path, compute) == file_sha256(path)
    assert len(calls) == 1
    _rewrite(path, "y")
    assert file_memo.sha256(path, compute) == file_sha256(path) and len(calls) == 2


def test_missing_file_raises_the_original_error_and_is_never_memoized(tmp_path, no_margin):
    path = tmp_path / "missing.pdb"
    with pytest.raises(FileNotFoundError) as fresh:
        file_sha256(path)
    with pytest.raises(FileNotFoundError) as memo:
        file_memo.sha256(path)
    assert str(memo.value) == str(fresh.value)
    path.write_text("now present\n")
    assert file_memo.sha256(path) == file_sha256(path)


def test_remember_reuses_only_while_every_file_keeps_its_identity(tmp_path, no_margin):
    source, extra = tmp_path / "source", tmp_path / "extra"
    source.write_text("s")
    extra.write_text("e")
    calls = []

    def compute():
        calls.append(1)
        return (source.read_text() + extra.read_text()), [extra]
    assert file_memo.remember("t", "k", [source], compute) == "se"
    assert file_memo.remember("t", "k", [source], compute) == "se"
    assert len(calls) == 1
    _rewrite(extra, "E")
    assert file_memo.remember("t", "k", [source], compute) == "sE"
    _rewrite(source, "S")
    assert file_memo.remember("t", "k", [source], compute) == "SE"
    extra.unlink()
    with pytest.raises(FileNotFoundError):
        file_memo.remember("t", "k", [source], compute)
    assert len(calls) == 4


def test_a_value_computed_while_its_file_changed_is_not_stored(tmp_path, no_margin):
    path = tmp_path / "moving"
    path.write_text("v1")
    calls = []

    def compute():
        calls.append(1)
        value = path.read_text()
        _rewrite(path, "v2" if value == "v1" else value)
        return value, []
    file_memo.remember("t", "k", [path], compute)
    file_memo.remember("t", "k", [path], compute)
    assert len(calls) == 2


def _same_identity_rewrite(path: Path, text: str) -> None:
    stat = path.stat()
    assert len(text.encode()) == stat.st_size
    path.write_text(text)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def test_a_fresh_file_is_not_stored_so_a_same_tick_rewrite_is_seen(tmp_path, monkeypatch):
    monkeypatch.setattr(file_memo, "RACY_MARGIN_S", 5.0)
    file_memo.clear()
    path = tmp_path / "a.txt"
    path.write_text("aaaa")
    assert file_memo.sha256(path) == file_sha256(path)
    _same_identity_rewrite(path, "bbbb")
    assert file_memo.sha256(path) == file_sha256(path)


def test_a_settled_file_is_stored_and_a_later_change_is_seen(tmp_path, monkeypatch):
    monkeypatch.setattr(file_memo, "RACY_MARGIN_S", 0.5)
    file_memo.clear()
    path = tmp_path / "a.txt"
    path.write_text("aaaa")
    time.sleep(1.0)
    first = file_memo.sha256(path)
    _same_identity_rewrite(path, "bbbb")
    assert file_memo.sha256(path) == file_sha256(path) != first


# --------------------------------------------------------------------------- parent_geometry
def _original_parent_geometry(adapter, row):
    """Reference copy of ``campaign_runtime.parent_geometry`` without memoization, verbatim
    apart from the name and check calls."""
    import hashlib
    expected = {}
    artifacts = row.get("artifacts", {})
    source = artifacts.get("pdb_path") or artifacts.get("cif_path")
    reference = artifacts.get("metric_reference_pdb") or source
    basis = "native_design_input"
    if row.get("method_family") == "structure_refilter":
        path = artifacts.get("af2_report_path")
        unavailable = {"frozen_parent": None, "frozen_metric_reference": None,
                       "frozen_parent_basis": "unavailable_L_design_input"}
        if not path:
            return unavailable
        report_bytes = Path(path).read_bytes()
        if hashlib.sha256(report_bytes).hexdigest() != artifacts.get("af2_report_sha256"):
            raise ValueError("Redesign parent needs its exact AF2 report")
        report = json.loads(report_bytes.decode("utf-8"))
        if report.get("metric_audit", {}).get("status") != "passed":
            return unavailable
        source = report["input_pdb"]
        reference = report["metric_audit"]["metric_reference_pdb"]
        if (file_sha256(Path(source)) != report["execution_input"]["input_sha256"]
                or file_sha256(Path(reference)) != report["metric_audit"]["metric_reference_sha256"]):
            raise ValueError("Measured design input/reference changed")
        expected = {"frozen_parent": report["execution_input"]["input_sha256"],
                    "frozen_metric_reference": report["metric_audit"]["metric_reference_sha256"]}
        basis = "measured_design_input_not_prediction"
    frozen = {"frozen_parent": None, "frozen_metric_reference": None, "frozen_parent_basis": basis}
    if source and Path(source).is_file():
        saved_paths = {}
        for key, path in (("frozen_parent", source), ("frozen_metric_reference", reference)):
            path = Path(path)
            if path not in saved_paths:
                saved = adapter._freeze(path)
                saved_paths[path] = (str(saved), file_sha256(saved))
            saved_path, saved_sha = saved_paths[path]
            if key in expected and saved_sha != expected[key]:
                raise ValueError("Measured design input/reference changed during freeze")
            frozen[key] = {"path": saved_path, "sha256": saved_sha}
    return frozen


class _Controller:
    """The controller's own freeze (``TrancheController._freeze``) on a temporary archive root."""
    _freeze = TrancheController._freeze

    def __init__(self, root: Path):
        self.archive = SimpleNamespace(root=root)


def _outcome(function, adapter, row):
    try:
        return "ok", function(adapter, row)
    except Exception as exc:  # noqa: BLE001 - errors are compared like values
        return type(exc).__name__, str(exc)


def test_parent_geometry_equals_the_original_through_file_changes(tmp_path, no_margin):
    archive = tmp_path / "archive"
    archive.mkdir()
    adapter = _Controller(archive)
    design, reference = tmp_path / "design.pdb", tmp_path / "reference.pdb"
    design.write_text("ATOM design v1\n")
    reference.write_text("ATOM reference v1\n")
    native = {"method_family": "rfd4_proteina",
              "artifacts": {"pdb_path": str(design), "metric_reference_pdb": str(reference)}}
    report = tmp_path / "af2_report.json"

    def write_report(status="passed"):
        report.write_text(json.dumps({"execution_input": {"input_sha256": file_sha256(design)},
                                      "input_pdb": str(design),
                                      "metric_audit": {"status": status, "metric_reference_pdb": str(reference),
                                                       "metric_reference_sha256": file_sha256(reference)}}))
    write_report()

    def refilter():
        return {"method_family": "structure_refilter",
                "artifacts": {"af2_report_path": str(report), "af2_report_sha256": file_sha256(report)}}

    def check(row):
        new = _outcome(runtime.parent_geometry, adapter, row)
        assert new == _outcome(_original_parent_geometry, adapter, row)
        assert new == _outcome(runtime.parent_geometry, adapter, row)  # memoized call
        return new

    assert check(native)[0] == "ok" and check(refilter())[0] == "ok"
    _rewrite(design, "ATOM design v2 changed\n")
    assert check(native)[1]["frozen_parent"]["sha256"] == file_sha256(design)
    assert check(refilter()) == ("ValueError", "Measured design input/reference changed")
    write_report()
    assert check(refilter())[0] == "ok"
    frozen = Path(check(native)[1]["frozen_parent"]["path"])
    frozen.unlink()  # a removed frozen copy is recreated, as by the reference
    assert check(native)[0] == "ok" and frozen.is_file()
    _rewrite(frozen, "corrupted copy\n")  # a changed frozen copy fails the original integrity check
    assert check(native) == ("ValueError", "Frozen input corrupted")
    frozen.unlink()
    write_report(status="failed")
    assert check(refilter())[1]["frozen_parent"] is None
    stale = refilter()
    _rewrite(report, report.read_text() + " ")
    assert check(stale) == ("ValueError", "Redesign parent needs its exact AF2 report")
    design.unlink()
    assert check(native)[1]["frozen_parent"] is None


def test_parent_geometry_keeps_a_test_double_freeze(tmp_path, no_margin):
    design = tmp_path / "design.pdb"
    design.write_text("ATOM\n")
    calls = []

    class Double:
        archive = SimpleNamespace(root=tmp_path)

        def _freeze(self, path):
            calls.append(path)
            return path
    row = {"method_family": "rfd4_proteina", "artifacts": {"pdb_path": str(design)}}
    for _ in range(2):
        assert runtime.parent_geometry(Double(), row) == _original_parent_geometry(Double(), row)
    assert len(calls) == 4  # every call reaches the double's own freeze (source == reference: once each)


def test_root_pool_hashes_equal_a_fresh_read(tmp_path, no_margin):
    path = tmp_path / "root.pdb"
    path.write_text("ATOM root v1\n")
    import hashlib
    assert cache._content_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    entry = {"file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "binder_chain": "B"}
    assert structural_roots._verified_chain(entry, path, ("A",)) == "B"
    _rewrite(path, "ATOM root v2 changed\n")
    assert cache._content_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    assert structural_roots._verified_chain(entry, path, ("A",)) == ""


# --------------------------------------------------------------------------- archive reads
def _rows(arc):
    return [json.dumps(to_jsonable(r), sort_keys=True) for r in arc.iter_records(ResultRecord)]


def _line(rid):
    return (json.dumps(to_jsonable(_result(rid))) + "\n").encode()


def test_growth_parses_only_new_lines_and_matches_a_full_parse(tmp_path, monkeypatch):
    monkeypatch.delenv("TREX_CHECK_LEDGER_REUSE", raising=False)  # its full-parse check also calls json.loads
    root = tmp_path / "a"
    arc, full = Archive(root), Archive(root)
    path = root / "result_records.jsonl"
    path.write_bytes(_line("r1") + b"not json\n" + _line("r2"))
    real = archive_module.json.loads
    calls = []
    half = _line("r4")
    for step, extra in enumerate([_line("r3"), half[:20], half[20:] + _line("r5"), b"\n\n" + _line("r6"), b""]):
        with path.open("ab") as handle:
            handle.write(extra)
        arc._read_cache.pop(ResultRecord, None)
        monkeypatch.setattr(archive_module.json, "loads", lambda raw, *a, **k: calls.append(raw) or real(raw, *a, **k))
        before = len(calls)
        rows = _rows(arc)
        parsed = len(calls) - before
        monkeypatch.setattr(archive_module.json, "loads", real)
        full._read_cache.clear()
        full._read_prefix.clear()
        assert rows == _rows(full)
        assert arc.read_skip_counts() == full.read_skip_counts()  # skips counted as by full parses
        assert parsed <= (4 if step == 0 else 2)  # after the first read only the new tail is parsed


def test_errors_keep_their_line_numbers_after_growth(tmp_path):
    root = tmp_path / "e"
    arc = Archive(root)
    path = root / "result_records.jsonl"
    path.write_bytes(_line("r1") + b"\n" + _line("r2"))
    assert len(_rows(arc)) == 2
    with path.open("ab") as handle:
        handle.write(b"[1]\n")
    arc._read_cache.clear()
    with pytest.raises(ValueError, match=r"result_records.jsonl:4: expected an object"):
        _rows(arc)
    with pytest.raises(ValueError, match=r"result_records.jsonl:4: expected an object"):
        _rows(Archive(root))


def test_a_replaced_truncated_or_rewritten_file_is_parsed_whole(tmp_path):
    root = tmp_path / "b"
    arc = Archive(root)
    path = root / "result_records.jsonl"
    path.write_bytes(_line("r1") + _line("r2"))
    assert len(_rows(arc)) == 2
    tmp = root / "x"
    tmp.write_bytes(_line("r9") + _line("r2") + _line("r3"))
    os.replace(tmp, path)
    arc._read_cache.clear()
    assert _rows(arc) == _rows(Archive(root)) and len(_rows(arc)) == 3
    path.write_bytes(_line("r1"))
    arc._read_cache.clear()
    assert _rows(arc) == _rows(Archive(root))
    data = path.read_bytes().replace(b'"r1"', b'"q1"')
    with path.open("r+b") as handle:
        handle.write(data)
    with path.open("ab") as handle:
        handle.write(_line("r2"))
    arc._read_cache.clear()
    assert _rows(arc) == _rows(Archive(root)) and "q1" in "".join(_rows(arc))


def test_tail_read_replacement_and_first_last_index_lookups(tmp_path, monkeypatch):
    """A grown file is read from its kept offset (only a 64 KB window before it is hashed); a replaced file
    (new inode, same last bytes) is parsed whole; the id lookups give the first/last/all rows of a scan."""
    monkeypatch.delenv("TREX_CHECK_LEDGER_REUSE", raising=False)
    root = tmp_path / "t"
    arc = Archive(root)
    path = root / "result_records.jsonl"
    row = lambda rid, parent, gpu: (json.dumps(to_jsonable(replace(_result(rid), parent_ids=[parent], gpu_h=gpu))) + "\n").encode()
    path.write_bytes(b"".join(row(f"r{i}", "c0", 1.) for i in range(1200)) + row("d", "c1", 1.))
    assert path.stat().st_size > 2 * archive_module._GUARD_BYTES and len(_rows(arc)) == 1201
    hashed, real = [], archive_module.hashlib.blake2b
    monkeypatch.setattr(archive_module.hashlib, "blake2b", lambda data=b"", **k: hashed.append(len(data)) or real(data, **k))
    taken = arc.records_with(ResultRecord, "result_id", "d")
    with path.open("ab") as handle:
        handle.write(row("d", "c1", 2.) + row("e", "c1", 1.))
    assert _rows(arc) == _rows(Archive(root)) and 0 < max(hashed) <= archive_module._GUARD_BYTES
    scan = list(arc.iter_records(ResultRecord, copy_records=False))
    assert [r.gpu_h for r in taken] == [1.]  # a lookup is a snapshot at its call
    assert arc.records_with(ResultRecord, "result_id", "d") == [r for r in scan if r.result_id == "d"]
    assert [r.result_id for r in arc.records_with(ResultRecord, "parent_ids", "c1")] == ["d", "d", "e"]
    assert arc.latest_by(ResultRecord, "result_id")["d"].gpu_h == 2. and list(arc.latest_by(ResultRecord, "result_id"))[-2:] == ["d", "e"]
    assert arc.count_with(ResultRecord, "target_id", "t") == 1203
    replaced = path.read_bytes().replace(b'"r0"', b'"q0"', 1)
    (root / "x").write_bytes(replaced)
    os.replace(root / "x", path)
    assert [r.result_id for r in arc.iter_records(ResultRecord)][:1] == ["q0"]
    assert arc.records_with(ResultRecord, "result_id", "r0") == [] and len(arc.records_with(ResultRecord, "result_id", "q0")) == 1


def test_yielded_records_stay_mutation_isolated_across_growth(tmp_path):
    arc = Archive(tmp_path / "c")
    arc.append(_result("r1"))
    first = next(arc.iter_records(ResultRecord))
    first.bins["x"] = 1
    arc.append(_result("r2"))
    rows = list(arc.iter_records(ResultRecord))
    assert [r.result_id for r in rows] == ["r1", "r2"] and "x" not in rows[0].bins
    rows[1].bins["y"] = 2
    arc.append(_result("r3"))
    assert all(not r.bins for r in arc.iter_records(ResultRecord))


# ------------------------------------------------------------------ root Foldseek threads (default 8, CPU-capped)
def test_default_options_are_the_frozen_single_thread_options():
    assert easy_cluster_options(0.6, 1) == ["--tmscore-threshold", "0.6", "--min-seq-id", "0.0", "--cov-mode", "0",
                                            "--threads", "1", "--alignment-type", "1"]
    eight = easy_cluster_options(0.6, 1, 8)
    assert eight[eight.index("--threads") + 1] == "8"


@pytest.mark.parametrize("bad", [0, -1, True, "8", 1.5, None])
def test_invalid_thread_counts_raise(bad):
    with pytest.raises(ValueError, match="positive integer"):
        easy_cluster_options(0.6, 1, bad)


def test_root_pool_uses_eight_threads_or_half_the_cpus(monkeypatch):
    import os
    from trex.foldseek_clusterer import live_pool_foldseek_threads
    for cpus in (1, 3, 16, 32):
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid, n=cpus: set(range(n)))
        roots, pools = structural_roots.root_foldseek_threads(), live_pool_foldseek_threads()
        assert roots == max(1, min(8, cpus // 2))
        # The two clusterings run at the same time; together they stay within the CPUs.
        assert roots + pools <= max(2, cpus)


def test_cache_key_and_call_are_unchanged_for_one_thread(monkeypatch, tmp_path):
    pdb = tmp_path / "x.pdb"
    write_pdb(pdb)
    structures = {"a": (pdb, "B"), "b": (pdb, "B")}
    calls = _stub_clusters(monkeypatch, {"a": "foldseek:a", "b": "foldseek:a"})
    default = cache.cluster_structures_cached(structures, target_id="t", pool_scope=POOL_SCOPE)
    one = cache.cluster_structures_cached(structures, target_id="t", pool_scope=POOL_SCOPE, threads=1)
    assert len(calls) == 1 and "threads" not in calls[0]
    assert one.provenance["input_fingerprint"] == default.provenance["input_fingerprint"]
    eight = cache.cluster_structures_cached(structures, target_id="t", pool_scope=POOL_SCOPE, threads=8)
    assert len(calls) == 2 and calls[1]["threads"] == 8
    assert eight.provenance["input_fingerprint"] != default.provenance["input_fingerprint"]


def test_root_receipt_records_the_thread_count(monkeypatch, lineage):  # noqa: F811
    rows, _ = lineage
    calls = _stub_clusters(monkeypatch, {"rootA": "foldseek:rootA", "rootB": "foldseek:rootA",
                                         "rootC": "foldseek:rootC"})
    base = root_clusters(rows, target_id="t", generator_families=GENERATORS)
    more = root_clusters(rows, target_id="t", generator_families=GENERATORS, foldseek_threads=8)
    assert [c.get("threads") for c in calls] == [None, 8]
    options = base.receipt["foldseek"]["options"]
    assert options[options.index("--threads") + 1] == "1"
    options = more.receipt["foldseek"]["options"]
    assert options[options.index("--threads") + 1] == "8"
    assert base.cluster_by_root == more.cluster_by_root


# --------------------------------------------------------------------------- skipped copies
def test_evidence_view_is_unchanged_and_private(ready_current_campaign):  # noqa: F811
    from copy import deepcopy
    from trex import decision_context as dc
    from trex.execution import campaign_runtime as rt
    adapter, evidence, _, candidate = ready_current_campaign
    evidence = rt.project_evidence(adapter, evidence, actions=[candidate], classified_results=[],
                                   spawning_actions={}, slots=1)
    before = json.dumps(to_jsonable(evidence), sort_keys=True, default=str)
    view = dc.evidence_view(evidence)
    expected = dc.evidence_view(deepcopy(evidence))
    assert json.dumps(view, sort_keys=True, default=str) == json.dumps(expected, sort_keys=True, default=str)
    # The view owns its data: changing it leaves the record unchanged.
    for value in view.values():
        if isinstance(value, dict):
            value["mutated"] = True
        elif isinstance(value, list):
            value.append("mutated")
    assert json.dumps(to_jsonable(evidence), sort_keys=True, default=str) == before


# --------------------------------------------------------------------------- one stat per tick
def test_a_stat_once_call_stats_each_file_once_and_the_next_tick_sees_changes(tmp_path, monkeypatch):
    """A tick's evidence stages share one StatOnce: each path is stat'ed once between them."""
    path, absent = tmp_path / "design.pdb", tmp_path / "absent.pdb"
    path.write_text("A")
    seen, real_stat = [], os.stat
    monkeypatch.setattr(os, "stat", lambda p, *a, **k: seen.append(os.fspath(p)) or real_stat(p, *a, **k))

    def checks():
        return file_memo.signature(path), file_memo.is_file(path), file_memo.is_file(absent)
    once = file_memo.StatOnce()
    first = once(checks)()
    assert once(checks)() == first and first[1] and not first[2]
    assert seen.count(str(path)) == 1 and seen.count(str(absent)) == 1
    path.write_text("BB")
    assert file_memo.signature(path) != first[0] and file_memo.StatOnce()(checks)()[0] != first[0]

"""Resident AF2 evaluation worker (trex.af2_resident_worker + trex.backends.af2_resident).

A CPU fake ``colabdesign`` package reproduces the ColabDesign behaviour the resident worker
depends on (af/prep.py ``_prep_model``: jitted functions built on the first prep_inputs,
subbatch_size fixed from that design; af/loss.py: target/binder lengths baked into a trace
that is cached by total length only). Its outputs depend on every traced value, so a stale
trace or subbatch setting changes the result files. Designs run through the real
``trex.native.launch._exec_af2_refilter_async`` in both evaluator modes, with real server
processes, and the result files are compared.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.backends import af2_resident
from trex.backends.process_management import terminate_process_group
from trex.native import launch

REPO = Path(__file__).resolve().parents[2]

FAKE_MODEL = textwrap.dedent('''
    import hashlib, json, os, signal, time
    from types import SimpleNamespace
    import numpy as np
    from .prep import prep_pdb

    def _event(kind, **values):
        path = os.environ.get("FAKE_AF2_EVENTS")
        if path:
            with open(path, "a") as handle:
                handle.write(json.dumps({"event": kind, "pid": os.getpid(), **values}) + "\\n")

    class _FakeJit:
        """jax.jit stand-in: traces once per input shape and bakes model attributes in."""
        def __init__(self, model):
            self.model, self.cache = model, {}
        def __call__(self, coords, seed):
            shape = coords.shape
            if shape not in self.cache:
                m = self.model
                self.cache[shape] = (m._target_len, m._binder_len, m._cfg.model.global_config.subbatch_size)
                _event("trace", shape=list(shape), baked=list(self.cache[shape]))
            tl, bl, subbatch = self.cache[shape]
            digest = hashlib.sha256(json.dumps([coords.round(3).tolist(), tl, bl, subbatch, seed]).encode())
            return [int(digest.hexdigest()[i:i + 6], 16) / float(16 ** 6) for i in (0, 6, 12, 18, 24)]

    class mk_af_model:
        def __init__(self, protocol="binder", use_multimer=True, data_dir=".", model_names=None, num_seq=1,
                     use_bfloat16=True, use_remat=True, use_initial_guess=False):
            _event("construct", spec=[protocol, use_bfloat16, use_remat, use_initial_guess])
            self._model_names = list(model_names or ["model_1_multimer_v3"])
            self._cfg = SimpleNamespace(model=SimpleNamespace(global_config=SimpleNamespace(subbatch_size=None)))
            self._args = {"realign": True}
            self.prep_inputs = self._prep_binder
        def _prep_binder(self, pdb_filename, target_chain="A", binder_chain=None, rm_binder_seq=True,
                         rm_template_ic=False, **kwargs):
            kwargs.pop("use_binder_template", None)
            text = open(pdb_filename).read()
            for marker in ("HANG", "CRASH", "SIGKILL"):
                if "REMARK " + marker in text:
                    self._marker = marker
                    break
            else:
                self._marker = None
            self._pdb = prep_pdb(pdb_filename, chain=f"{target_chain},{binder_chain}")
            chain = self._pdb["idx"]["chain"]
            self._target_len = int(sum((chain == c).sum() for c in target_chain.split(",")))
            self._binder_len = int(sum((chain == c).sum() for c in binder_chain.split(",")))
            self._lengths = [self._target_len, self._binder_len]
            self._coords = self._pdb["xyz"]
            self._inputs = {"asym_id": np.array([0] * self._target_len + [1] * self._binder_len)}
            self._prep_model()
        def _prep_model(self):
            if not hasattr(self, "_model") or self._cfg != self._model["runner"].config:
                self._cfg.model.global_config.subbatch_size = None
                self._model = {"fn": _FakeJit(self), "runner": SimpleNamespace(config=self._cfg)}
                if sum(self._lengths) > 384:
                    self._cfg.model.global_config.subbatch_size = 4
                    self._model["fn"] = _FakeJit(self)
                _event("build", lengths=list(self._lengths), subbatch=self._cfg.model.global_config.subbatch_size)
        def set_seq(self, mode=None):
            self._seq_mode = mode
        def predict(self, num_models=1, num_recycles=3, sample_models=False, dropout=False,
                    return_aux=True, verbose=False, seed=None):
            if self._marker == "HANG":
                time.sleep(3600)
            if self._marker == "CRASH":
                raise RuntimeError("fake ColabDesign failure")
            if self._marker == "SIGKILL":
                os.kill(os.getpid(), signal.SIGKILL)
            values = self._model["fn"](self._coords, seed)
            self._last = values
            return {"losses": {"i_pae": values[0], "plddt": values[1], "rmsd": values[2] * 5, "con": values[3]},
                    "i_ptm": values[4]}
        def save_pdb(self, path, get_best=False):
            with open(path, "w") as handle:
                handle.write("REMARK fake prediction " + json.dumps(self._last) + "\\n")
                for i, (c, xyz) in enumerate(zip(self._pdb["idx"]["chain"], self._coords), 1):
                    x, y, z = (xyz + self._last[0]).tolist()
                    handle.write(f"ATOM  {i:5d}  CA  ALA {c}{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C\\n")
                handle.write("END\\n")
''')

FAKE_PREP = textwrap.dedent('''
    import numpy as np
    def prep_pdb(pdb_filename, chain=None, ignore_missing=True):
        wanted = chain.split(",")
        chains, xyz = [], []
        for line in open(pdb_filename):
            if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] in wanted:
                chains.append(line[21])
                xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        order = sorted(range(len(chains)), key=lambda i: wanted.index(chains[i]))
        return {"idx": {"chain": np.array([chains[i] for i in order])}, "xyz": np.array([xyz[i] for i in order])}
''')


def _community(root: Path) -> Path:
    package = root / "community" / "colabdesign"
    (package / "af").mkdir(parents=True)
    (package / "__init__.py").write_text("from .af.model import mk_af_model\n")
    (package / "af" / "__init__.py").write_text("")
    (package / "af" / "model.py").write_text(FAKE_MODEL)
    (package / "af" / "prep.py").write_text(FAKE_PREP)
    (root / "af2").mkdir()
    return root / "community"


def _pdb(path: Path, target: int, binder: int, *, shift: float = 0.0, marker: str | None = None) -> Path:
    rows = [f"REMARK {marker}"] if marker else []
    serial = 0
    for chain, count in (("A", target), ("B", binder)):
        for index in range(1, count + 1):
            serial += 1
            x, y, z = 3.8 * index + shift, 1.5 * (chain == "B") + 0.1 * index, 0.2 * serial
            rows.append(f"ATOM  {serial:5d}  CA  ALA {chain}{index:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C")
    path.write_text("\n".join(rows) + "\nTER\nEND\n")
    return path


@pytest.fixture
def af2_world(tmp_path, monkeypatch):
    community = _community(tmp_path)
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "native_af2")
    monkeypatch.setenv("FAKE_AF2_EVENTS", str(tmp_path / "events.jsonl"))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("TREX_AF2_COMPILATION_CACHE_DIR", raising=False)
    monkeypatch.delenv(af2_resident.MODE_ENVIRONMENT_VARIABLE, raising=False)
    (tmp_path / "tmp").mkdir()
    runtime = SimpleNamespace(complexa_python=Path(sys.executable), af2_data_dir=tmp_path / "af2",
                              community_models_root=community, repo_root=REPO)
    pool = af2_resident.ResidentAF2Pool()
    monkeypatch.setattr(af2_resident, "_POOL", pool)
    world = SimpleNamespace(root=tmp_path, runtime=runtime, pool=pool, count=0)

    def dispatch(parent: Path, *, gpu="0", mode=None):
        if mode is not None:
            monkeypatch.setenv(af2_resident.MODE_ENVIRONMENT_VARIABLE, mode)
        world.count += 1
        out = tmp_path / "out" / f"{world.count:02d}_{parent.stem}"
        # The candidate id seeds native_af2 evaluations: the same design keeps the same id.
        cand = SimpleNamespace(candidate_id=f"cand_{parent.stem}", config_delta={})
        proc, output = launch._exec_af2_refilter_async(cand, out, parent, "A", "B", gpu,
                                                       runtime_paths=runtime, campaign_seed=0)
        return proc, Path(output)

    def events():
        path = tmp_path / "events.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    world.dispatch, world.events = dispatch, events
    yield world
    pool.shutdown(timeout=10)


def _comparable(output: Path) -> dict:
    report = json.loads((output / "af2_refilter_result.json").read_text())
    for key in ("runtime_wall_seconds", "runtime_phases"):
        report.pop(key)
    text = json.dumps(report, sort_keys=True).replace(str(output.resolve()), "<OUT>").replace(str(output), "<OUT>")
    return {"report": json.loads(text),
            "prediction": (output / "af2_refilter_prediction.pdb").read_bytes()}


def _run(world, parents, mode, *, timeout=120):
    outputs = []
    for parent in parents:
        proc, output = world.dispatch(parent, mode=mode)
        assert proc.wait(timeout=timeout) == 0, (output / "worker.log").read_text()
        outputs.append(output)
    return outputs


@pytest.mark.native_library  # fake ColabDesign emulates only the native_af2 runner output (no canonical metric audit)
def test_resident_results_equal_one_shot_and_key_compiled_state_by_lengths(af2_world):
    w = af2_world
    # Same total length (5), different target/binder split; repeats; then a new length.
    parents = [_pdb(w.root / "p1.pdb", 3, 2), _pdb(w.root / "p2.pdb", 2, 3, shift=1.0),
               _pdb(w.root / "p3.pdb", 3, 2, shift=2.0), _pdb(w.root / "p4.pdb", 4, 3, shift=3.0)]
    one_shot = [_comparable(o) for o in _run(w, parents, "per_process")]
    procs = []
    for parent in parents:
        proc, output = w.dispatch(parent, mode="resident")
        assert isinstance(proc, af2_resident.ResidentDesign)
        assert proc.wait(timeout=120) == 0, (output / "worker.log").read_text()
        procs.append((proc, output))
    resident = [_comparable(o) for _, o in procs]
    assert resident == one_shot
    assert len({p.pid for p, _ in procs}) == 1  # one server, model loaded once
    events = [e for e in w.events() if e["pid"] == procs[0][0].pid]
    assert [e["event"] for e in events].count("construct") == 1
    # Keyed by (target_len, binder_len): the (2, 3) split got its own build despite total 5.
    assert [tuple(e["lengths"]) for e in events if e["event"] == "build"] == [(3, 2), (2, 3), (4, 3)]
    assert [p.response["model_events"] for p, _ in procs] == [
        ["model_built", "compiled_new_key"], ["compiled_new_key"], ["compiled_reused"], ["compiled_new_key"]]
    log = (procs[0][1] / "worker.log").read_text()
    assert '"schema_version": "af2_refilter_result.v1"' in log  # the runner's own stdout


@pytest.mark.native_library  # fake ColabDesign emulates only the native_af2 runner output (no canonical metric audit)
def test_resident_rebuilds_model_when_fresh_subbatch_size_differs(af2_world):
    w = af2_world
    parents = [_pdb(w.root / "small.pdb", 3, 2), _pdb(w.root / "large.pdb", 380, 10, shift=.5),
               _pdb(w.root / "small2.pdb", 3, 2, shift=1.5)]
    one_shot = [_comparable(o) for o in _run(w, parents, "per_process")]
    procs = []
    for parent in parents:
        proc, output = w.dispatch(parent, mode="resident")
        assert proc.wait(timeout=120) == 0, (output / "worker.log").read_text()
        procs.append((proc, output))
    assert [_comparable(o) for _, o in procs] == one_shot
    assert [p.response["model_events"][0] for p, _ in procs] == [
        "model_built", "model_rebuilt_subbatch", "model_rebuilt_subbatch"]
    builds = [e for e in w.events() if e["event"] == "build" and e["pid"] == procs[0][0].pid]
    assert [e["subbatch"] for e in builds] == [None, 4, None]


@pytest.mark.native_library  # fake ColabDesign emulates only the native_af2 runner output (no canonical metric audit)
def test_rss_limit_restarts_server_after_the_design(af2_world):
    w = af2_world
    w.pool.rss_limit_bytes = 1  # every design exceeds it
    first, out1 = w.dispatch(_pdb(w.root / "a.pdb", 3, 2))
    assert first.wait(timeout=120) == 0
    assert first.response["restart"] and "rss" in first.response["restart_reason"]
    assert (out1 / "af2_refilter_result.json").is_file()  # the design itself completed
    second, out2 = w.dispatch(_pdb(w.root / "b.pdb", 3, 2, shift=1.0))
    assert second.wait(timeout=120) == 0
    assert second.pid != first.pid
    assert second.response["restart"]
    w.pool.rss_limit_bytes = af2_resident.RSS_LIMIT_BYTES  # below the limit: the server stays
    third, _ = w.dispatch(_pdb(w.root / "c.pdb", 3, 2, shift=2.0))
    assert third.wait(timeout=120) == 0 and third.pid != second.pid and not third.response["restart"]
    fourth, _ = w.dispatch(_pdb(w.root / "d.pdb", 3, 2, shift=3.0))
    assert fourth.wait(timeout=120) == 0 and fourth.pid == third.pid


@pytest.mark.native_library  # fake ColabDesign emulates only the native_af2 runner output (no canonical metric audit)
def test_hung_design_is_stopped_like_a_process_and_the_next_design_gets_a_new_server(af2_world):
    w = af2_world
    ok, _ = w.dispatch(_pdb(w.root / "ok.pdb", 3, 2))
    assert ok.wait(timeout=120) == 0
    hung, out = w.dispatch(_pdb(w.root / "hang.pdb", 3, 2, marker="HANG"))
    assert hung.pid == ok.pid
    with pytest.raises(subprocess.TimeoutExpired):
        hung.wait(timeout=1.0)
    assert hung.poll() is None
    started = time.monotonic()
    terminate_process_group(hung)  # what the lease watcher / supervision call at the attempt cap
    assert time.monotonic() - started < 10
    assert hung.returncode == -signal.SIGTERM
    assert not (out / "af2_refilter_result.json").exists()
    after, out2 = w.dispatch(_pdb(w.root / "after.pdb", 3, 2, shift=1.0))
    assert after.wait(timeout=120) == 0 and after.pid != hung.pid
    assert (out2 / "af2_refilter_result.json").is_file()


@pytest.mark.native_library  # fake ColabDesign emulates only the native_af2 runner output (no canonical metric audit)
@pytest.mark.parametrize("marker,expected", [("CRASH", 1), ("SIGKILL", -signal.SIGKILL)])
def test_crash_matches_one_shot_exit_status_and_restarts_server(af2_world, marker, expected):
    w = af2_world
    parent = _pdb(w.root / f"{marker}.pdb", 3, 2, marker=marker)
    one_shot, out_one = w.dispatch(parent, mode="per_process")
    assert isinstance(one_shot, subprocess.Popen)
    assert one_shot.wait(timeout=120) == expected
    good, _ = w.dispatch(_pdb(w.root / "good.pdb", 3, 2), mode="resident")
    assert good.wait(timeout=120) == 0
    crashed, out_res = w.dispatch(parent, mode="resident")
    assert crashed.wait(timeout=120) == expected and crashed.pid == good.pid
    for output in (out_one, out_res):
        assert not (output / "af2_refilter_result.json").exists()
    if marker == "CRASH":
        for output in (out_one, out_res):
            log = (output / "worker.log").read_text()
            assert "Traceback (most recent call last)" in log and "RuntimeError: fake ColabDesign failure" in log
        assert crashed.response["restart"]
    later, _ = w.dispatch(_pdb(w.root / "later.pdb", 3, 2, shift=1.0), mode="resident")
    assert later.wait(timeout=120) == 0 and later.pid != good.pid


@pytest.mark.slow
@pytest.mark.native_library  # fake ColabDesign emulates only the native_af2 runner output (no canonical metric audit)
def test_gpu_hours_are_charged_per_design_from_dispatch_to_completion(af2_world):
    """Worker supervision charges clock() - launched_at; server idle time is in no interval."""
    from trex.campaign.runtime.worker import WorkerSlot
    from trex.execution.worker_supervision import WorkerSupervisionDependencies, supervise_worker_slots
    w = af2_world
    charged = []
    deps = WorkerSupervisionDependencies(
        parse_worker_output=lambda slot, **kw: charged.append((slot.cand.candidate_id, kw["elapsed_gpu_hours"],
                                                                kw["return_code"])) or 0,
        record_parse_failure=lambda *a, **k: None, parse_incremental_output=lambda *a, **k: 0,
        resolve_hard_ceiling_seconds=lambda family: 1e9,
        terminate_worker_process=terminate_process_group)
    archive = SimpleNamespace()
    measured = []
    for index in range(2):
        slot = WorkerSlot(slot_id=0, gpu_id="0")
        proc, output = w.dispatch(_pdb(w.root / f"g{index}.pdb", 3, 2, shift=index))
        slot.proc, slot.out_dir = proc, output
        slot.cand = SimpleNamespace(candidate_id=f"g{index}", method_family="structure_refilter", config_delta={})
        slot.launched_at = time.time()
        while not slot.is_done():
            time.sleep(0.01)
        done_at = time.time()
        measured.append(done_at - slot.launched_at)
        supervise_worker_slots([slot], archive=archive, target=None, auto_chain_sequence=[],
                               dependencies=deps, clock=lambda: done_at)
        assert not slot.busy  # parsed and freed; the server stays alive, idle
        time.sleep(1.5)  # server idle between designs
    assert [c[0] for c in charged] == ["g0", "g1"] and [c[2] for c in charged] == [0, 0]
    for (_, hours, _), seconds in zip(charged, measured):
        assert hours * 3600 == pytest.approx(seconds)
        assert seconds < 1.5  # each interval is one design, never the 1.5 s idle gap


@pytest.mark.native_library  # fake ColabDesign emulates only the native_af2 runner output (no canonical metric audit)
def test_mode_switch(af2_world, monkeypatch):
    w = af2_world
    parent = _pdb(w.root / "m.pdb", 3, 2)
    proc, _ = w.dispatch(parent, mode="per_process")
    assert isinstance(proc, subprocess.Popen) and proc.wait(timeout=120) == 0
    assert w.pool.servers == []
    proc, _ = w.dispatch(parent, mode="resident")
    assert isinstance(proc, af2_resident.ResidentDesign) and proc.wait(timeout=120) == 0
    monkeypatch.delenv(af2_resident.MODE_ENVIRONMENT_VARIABLE)
    assert af2_resident.evaluator_mode() == af2_resident.RESIDENT  # default for runs without the switch
    with pytest.raises(ValueError):
        af2_resident.evaluator_mode({af2_resident.MODE_ENVIRONMENT_VARIABLE: "batched"})


@pytest.mark.native_library  # fake ColabDesign emulates only the native_af2 runner output (no canonical metric audit)
def test_server_is_reused_only_for_an_identical_launch_environment(af2_world, monkeypatch):
    w = af2_world
    first, _ = w.dispatch(_pdb(w.root / "e1.pdb", 3, 2))
    assert first.wait(timeout=120) == 0
    same, _ = w.dispatch(_pdb(w.root / "e2.pdb", 3, 2, shift=1.0))
    assert same.wait(timeout=120) == 0 and same.pid == first.pid
    monkeypatch.setenv("TREX_AF2_COMPILATION_CACHE_DIR", str(w.root / "cache"))
    changed, _ = w.dispatch(_pdb(w.root / "e3.pdb", 3, 2, shift=2.0))
    assert changed.wait(timeout=120) == 0 and changed.pid != first.pid
    other_gpu, _ = w.dispatch(_pdb(w.root / "e4.pdb", 3, 2, shift=3.0), gpu="1")
    assert other_gpu.wait(timeout=120) == 0 and other_gpu.pid not in {first.pid, changed.pid}
    assert first._server.retiring  # replaced for the changed environment; never reused


@pytest.mark.native_library  # fake ColabDesign emulates only the native_af2 runner output (no canonical metric audit)
def test_dispatch_identity_and_log_path_match_the_process_contract(af2_world):
    from trex.worker_process import capture
    w = af2_world
    proc, output = w.dispatch(_pdb(w.root / "id.pdb", 3, 2))
    identity, error = capture(proc, process_start_ticks=lambda pid: 1)
    assert error == "" and identity.pid == proc.pid == proc._server.process.pid
    assert os.getpgid(proc.pid) == proc.pid  # isolated session leader, as a one-shot worker
    assert proc._trex_worker_log_path == output / "worker.log"
    assert proc.wait(timeout=120) == 0


@pytest.mark.native_library  # fake ColabDesign emulates only the native_af2 runner output (no canonical metric audit)
def test_evaluator_mode_file_in_both_modes_and_result_files_unchanged(af2_world):
    """af2_evaluator_mode.txt records the evaluator; worker.log and result files are untouched."""
    w = af2_world
    parents = [_pdb(w.root / "f1.pdb", 3, 2), _pdb(w.root / "f2.pdb", 3, 2, shift=1.0),
               _pdb(w.root / "f3.pdb", 380, 10, shift=2.0)]
    one_shot = _run(w, parents, "per_process")
    resident = []
    for parent in parents:
        proc, output = w.dispatch(parent, mode="resident")
        assert proc.wait(timeout=120) == 0
        resident.append((proc, output))
    pid = resident[0][0].pid
    assert {p.pid for p, _ in resident} == {pid}
    for output in one_shot:
        assert (output / af2_resident.MODE_FILE_NAME).read_text() == "mode=per_process\n"
    assert [(o / af2_resident.MODE_FILE_NAME).read_text() for _, o in resident] == [
        f"mode=resident\nworker_pid={pid}\nworker_designs_served=1\nmodel_rebuilt=true\n",
        f"mode=resident\nworker_pid={pid}\nworker_designs_served=2\nmodel_rebuilt=false\n",
        f"mode=resident\nworker_pid={pid}\nworker_designs_served=3\nmodel_rebuilt=true\n"]  # subbatch change
    for a, (_, b) in zip(one_shot, resident):
        assert _comparable(a) == _comparable(b)
        for name in ("af2_refilter_prediction.pdb", "af2_expected_input.json", "af2_expected_protocol.json"):
            assert (a / name).read_bytes() == (b / name).read_bytes()
        assert sorted(p.name for p in a.iterdir()) == sorted(p.name for p in b.iterdir())
        for output in (a, b):
            log = (output / "worker.log").read_text()
            assert "af2_evaluator" not in log and "mode=" not in log
            report = (output / "af2_refilter_result.json").read_text()
            assert af2_resident.MODE_FILE_NAME not in report and "mode=" not in report


@pytest.mark.native_library  # fake ColabDesign emulates only the native_af2 runner output (no canonical metric audit)
def test_failed_resident_design_also_records_its_evaluator(af2_world):
    w = af2_world
    good, _ = w.dispatch(_pdb(w.root / "ok.pdb", 3, 2))
    assert good.wait(timeout=120) == 0
    crashed, out = w.dispatch(_pdb(w.root / "boom.pdb", 3, 2, marker="CRASH"))
    assert crashed.wait(timeout=120) == 1
    assert (out / af2_resident.MODE_FILE_NAME).read_text() == (
        f"mode=resident\nworker_pid={good.pid}\nworker_designs_served=2\nmodel_rebuilt=false\n")

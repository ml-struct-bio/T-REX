"""Resident AF2 evaluation workers on the controller side (``trex.af2_resident_worker``).

``TREX_AF2_EVALUATOR_MODE`` selects how a canonical AF2 evaluation runs:
``resident`` (default) sends the design to a resident worker process of its GPU;
``per_process`` starts ``python -m trex.af2_refilter_runner`` for every design.

Both modes share one command contract: ``prepare_af2_refilter_launch`` resolves the
argv and environment of a one-shot worker. A resident server is started with exactly that
environment and receives the argv after ``-m trex.af2_refilter_runner``; a server is reused
only for a design whose launch has the identical interpreter, environment (including
``CUDA_VISIBLE_DEVICES`` and ``JAX_COMPILATION_CACHE_DIR``) and community root, and only
while it runs no other design. At most one design runs on a server at a time, so a GPU holds
at most as many servers as it has concurrent AF2 evaluations.

Each design gets a :class:`ResidentDesign` handle with the ``subprocess.Popen`` surface the
controller uses (``pid``, ``poll``, ``wait``, ``returncode``, ``terminate``, ``kill``):
``pid`` is the server's (an isolated session leader), so dispatch identity, the lease
watcher's ``terminate_process_group`` (attempt cap: the hung server is killed and the next
design starts a new one) and restart fencing act on the process that runs the design. The
handle completes when the server reports the design's exit status, or with the server's own
exit status if it died first. The controller's clock therefore spans one design (dispatch
to reported completion), and server idle time belongs to no design.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path

from .. import af2_resident_worker  # the server's code is part of this launch path's closure
from .process_management import WorkerLaunch, popen_kwargs

MODE_ENVIRONMENT_VARIABLE = "TREX_AF2_EVALUATOR_MODE"
RESIDENT = "resident"
PER_PROCESS = "per_process"
MODES = (RESIDENT, PER_PROCESS)
#: A server exits after a design that leaves its resident set above this (8 GB).
RSS_LIMIT_BYTES = 8 * 1024 ** 3
#: Per design, in its output directory: which evaluator ran it. A separate file, so worker.log
#: (whose tail is hashed into failure records) and the result files are left untouched.
MODE_FILE_NAME = "af2_evaluator_mode.txt"
RUNNER_MODULE = "trex.af2_refilter_runner"
SERVER_MODULE = af2_resident_worker.__name__
POLL_INTERVAL_S = 0.05


def evaluator_mode(environment=None) -> str:
    """The configured AF2 evaluator mode; an unknown value is an error, never a fallback."""
    value = (os.environ if environment is None else environment).get(MODE_ENVIRONMENT_VARIABLE) or RESIDENT
    if value not in MODES:
        raise ValueError(f"{MODE_ENVIRONMENT_VARIABLE} must be one of {MODES}, not {value!r}")
    return value


def write_per_process_mode(output_dir: Path) -> None:
    """Record the one-shot evaluator in the design's output directory."""
    (Path(output_dir) / MODE_FILE_NAME).write_text("mode=per_process\n")


def _runner_argv(launch: WorkerLaunch) -> list[str]:
    argv = list(launch.argv)
    if argv[1:3] != ["-m", RUNNER_MODULE]:
        raise ValueError(f"Resident AF2 evaluation needs a '{RUNNER_MODULE}' launch, not {argv[:3]}")
    return argv[3:]


def _option(argv: list[str], name: str) -> str | None:
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else None


def server_key(launch: WorkerLaunch) -> str:
    """Launch facts a resident server is bound to (anything else is per design)."""
    argv = _runner_argv(launch)
    material = {"python": launch.argv[0], "cwd": str(launch.cwd) if launch.cwd else None,
                "environment": sorted(launch.environment.items()),
                "community_root": _option(argv, "--community-root")}
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()


class _Server:
    def __init__(self, launch: WorkerLaunch, *, key: str, gpu_id: str, rss_limit_bytes: int):
        self.key, self.gpu_id = key, gpu_id
        self.responses: dict[str, dict] = {}
        self.eof = threading.Event()
        self.retiring = False
        self.current: ResidentDesign | None = None
        temporary = Path(launch.environment.get("TMPDIR") or "/tmp") / "trex_af2_resident"
        temporary.mkdir(parents=True, exist_ok=True)
        self.log_path = temporary / f"server_{time.strftime('%Y%m%dT%H%M%S')}_gpu{gpu_id}_{uuid.uuid4().hex[:8]}.log"
        with self.log_path.open("w") as log:
            self.process = subprocess.Popen(
                [launch.argv[0], "-m", SERVER_MODULE, "--rss-limit-bytes", str(int(rss_limit_bytes))],
                cwd=str(launch.cwd) if launch.cwd else None, env=launch.environment,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, **popen_kwargs())
        self.reader = threading.Thread(target=self._read, name=f"af2_resident:{self.process.pid}", daemon=True)
        self.reader.start()
        print(f"  [af2_resident][gpu={gpu_id}] started server pid={self.process.pid} log={self.log_path}", flush=True)

    def _read(self):
        try:
            for line in self.process.stdout:
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if message.get("restart"):
                    self.retiring = True
                    print(f"  [af2_resident][gpu={self.gpu_id}] server pid={self.process.pid} exits after "
                          f"{message.get('designs_served')} designs: {message.get('restart_reason')}", flush=True)
                self.responses[message.get("id")] = message
        except (OSError, ValueError):
            pass
        finally:
            self.eof.set()

    def available(self) -> bool:
        return (not self.retiring and not self.eof.is_set() and self.process.poll() is None
                and (self.current is None or self.current.poll() is not None))

    def send(self, request: dict) -> None:
        self.process.stdin.write((json.dumps(request, sort_keys=True) + "\n").encode())
        self.process.stdin.flush()

    def retire(self) -> None:
        """Ask an idle server to exit (stdin EOF); it is reaped by a later poll."""
        self.retiring = True
        try:
            self.process.stdin.close()
        except OSError:
            pass


class ResidentDesign:
    """One design on a resident server, with the Popen surface worker supervision uses."""

    def __init__(self, server: _Server, request_id: str, args: list[str]):
        self._server, self._id, self.args = server, request_id, args
        self.returncode: int | None = None
        self.response: dict | None = None

    @property
    def pid(self) -> int:
        return self._server.process.pid

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        response = self._server.responses.get(self._id)
        if response is not None:
            self.response = response
            self.returncode = int(response["returncode"])
        elif self._server.eof.is_set():
            # The reader has consumed every response; the server ended before this one.
            code = self._server.process.poll()
            if code is not None:
                self.returncode = code
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(self.args, timeout)
            time.sleep(POLL_INTERVAL_S if deadline is None else
                       max(0.0, min(POLL_INTERVAL_S, deadline - time.monotonic())))
        return self.returncode

    def terminate(self) -> None:
        if self.poll() is None:
            self._server.process.terminate()

    def kill(self) -> None:
        if self.poll() is None:
            self._server.process.kill()


class ResidentAF2Pool:
    """Resident AF2 servers of one controller process, grouped by worker GPU."""

    def __init__(self, *, rss_limit_bytes: int = RSS_LIMIT_BYTES):
        self.rss_limit_bytes = rss_limit_bytes
        self.servers: list[_Server] = []
        self._lock = threading.Lock()

    def _reap(self) -> None:
        """Forget servers that have exited (their handles keep their own reference)."""
        alive = []
        for server in self.servers:
            if server.process.poll() is None:
                alive.append(server)
            else:
                server.retire()
        self.servers = alive

    def submit(self, launch: WorkerLaunch, *, gpu_id: str, log_path: Path) -> ResidentDesign:
        argv = _runner_argv(launch)
        key = server_key(launch)
        log_path = Path(log_path)
        log_path.open("w").close()  # As the one-shot launcher: a fresh worker.log per launch
        request = {"id": uuid.uuid4().hex, "argv": argv, "log_path": str(log_path.resolve()),
                   "mode_file": str((Path(launch.output_dir) / MODE_FILE_NAME).resolve())}
        with self._lock:
            self._reap()
            server = next((s for s in self.servers if s.gpu_id == gpu_id and s.key == key and s.available()), None)
            for attempt in range(2):
                if server is None:
                    for other in self.servers:
                        if other.gpu_id == gpu_id and other.key != key and other.available():
                            other.retire()  # launch facts changed; never reuse it
                    server = _Server(launch, key=key, gpu_id=gpu_id, rss_limit_bytes=self.rss_limit_bytes)
                    self.servers.append(server)
                handle = ResidentDesign(server, request["id"], [launch.argv[0], "-m", RUNNER_MODULE, *argv])
                server.current = handle
                try:
                    server.send(request)
                    return handle
                except (BrokenPipeError, OSError, ValueError):
                    # The server ended before it read anything: nothing ran; use a new one.
                    server.current, server.retiring = None, True
                    if attempt:
                        raise
                    server = None
        raise AssertionError("unreachable")

    def shutdown(self, timeout: float = 30.0) -> None:
        """Close every server's request pipe and wait for idle servers to exit."""
        with self._lock:
            for server in self.servers:
                server.retire()
            deadline = time.monotonic() + timeout
            for server in self.servers:
                try:
                    server.process.wait(timeout=max(0.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    server.process.kill()
                    server.process.wait()
            self.servers = []


_POOL: ResidentAF2Pool | None = None


def pool() -> ResidentAF2Pool:
    """The controller process's resident AF2 pool."""
    global _POOL
    if _POOL is None:
        _POOL = ResidentAF2Pool()
    return _POOL


__all__ = ["MODE_ENVIRONMENT_VARIABLE", "MODE_FILE_NAME", "PER_PROCESS", "RESIDENT", "RSS_LIMIT_BYTES", "ResidentAF2Pool",
           "ResidentDesign", "evaluator_mode", "pool", "server_key", "write_per_process_mode"]

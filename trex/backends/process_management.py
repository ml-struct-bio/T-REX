"""Shared subprocess lifecycle and environment management for backends."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class WorkerLaunch:
    """A fully resolved, inspectable command for one backend worker."""

    argv: tuple[str, ...]
    output_dir: Path
    environment: dict[str, str]
    cwd: Path | None = None


def popen_kwargs() -> dict[str, Any]:
    """Launch every worker in an isolated process group."""

    return {"start_new_session": True}


# Worst-case wall time terminate_process_group may take (SIGTERM wait + SIGKILL wait).
SIGTERM_GRACE_S = 15.0
SIGKILL_GRACE_S = 5.0
TERMINATION_GRACE_S = SIGTERM_GRACE_S + SIGKILL_GRACE_S


def terminate_process_group(proc: Any) -> None:
    """Terminate a worker tree, escalating to SIGKILL after a grace period."""

    if proc is None:
        return
    # Workers are launched with start_new_session=True, so their group ID is
    # the leader PID. Retain it even if the leader exits before its children.
    pgid = getattr(proc, "pid", None)
    if not isinstance(pgid, int) or pgid <= 1 or pgid == os.getpgrp():
        pgid = None
    try:
        if pgid is None or os.getpgid(proc.pid) != pgid:
            pgid = None
            raise ProcessLookupError("not an isolated worker group")
    except ProcessLookupError:
        # A reaped session leader may still have a live, isolated worker tree.
        pass
    except (OSError, AttributeError):
        pgid = None
    allocation_deadline = float(os.environ.get("TREX_ALLOCATION_DEADLINE_EPOCH", "inf"))
    term_deadline = time.monotonic() + max(0.0, min(
        SIGTERM_GRACE_S, allocation_deadline - time.time()))
    try:
        if pgid is None:
            raise ProcessLookupError("no isolated worker group")
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError, AttributeError):
        try:
            proc.terminate()
        except Exception:
            pass
    leader_exited = False
    try:
        proc.wait(timeout=max(0.0, term_deadline - time.monotonic()))
        leader_exited = True
    except subprocess.TimeoutExpired:
        pass
    if pgid is None and leader_exited:
        return
    # A shell leader may exit before its TERM-responsive children finish
    # flushing. The same grace interval belongs to the owned group, not only
    # its leader; it is never restarted or extended beyond the allocation.
    while pgid is not None and time.monotonic() < term_deadline:
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, PermissionError, OSError):
            break
        time.sleep(min(.05, max(0.0, term_deadline - time.monotonic())))
    try:
        if pgid is None:
            raise ProcessLookupError("no isolated worker group")
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError, AttributeError):
        if not leader_exited:
            try:
                proc.kill()
            except Exception:
                pass
    try:
        proc.wait(timeout=max(0.0, min(SIGKILL_GRACE_S, float(os.environ.get("TREX_ALLOCATION_DEADLINE_EPOCH", "inf")) - time.time())))
    except Exception:
        pass


#: No credential reaches a worker or third-party process (native backends,
#: plugins, observations, the local vLLM server, and anything they dump on a crash).
#: The Claude CLI client builds its own environment and re-reads the private token
#: file at every call (trex.llm.claude_cli_client.subscription_environment).
CREDENTIAL_PREFIXES = ("CLAUDE_", "ANTHROPIC_")
CREDENTIAL_SUFFIXES = ("_TOKEN", "_KEY")


def is_credential_name(name: str) -> bool:
    upper = name.upper()
    return upper.startswith(CREDENTIAL_PREFIXES) or upper.endswith(CREDENTIAL_SUFFIXES)


def worker_environment(*overlays: Mapping[str, str]) -> dict[str, str]:
    """The one environment builder for worker and third-party processes.

    The controller's environment with ``overlays`` applied in order, minus every
    ``CLAUDE_*``, ``ANTHROPIC_*``, ``*_TOKEN`` and ``*_KEY`` variable."""
    env = dict(os.environ)
    for overlay in overlays:
        env.update(overlay)
    return {name: value for name, value in env.items() if not is_credential_name(name)}


def isolated_subprocess_environment(env_root: Path) -> dict[str, str]:
    """Build an environment that protects backend-bundled CUDA libraries.

    Cluster modules can inject a different CUDA runtime through
    ``LD_LIBRARY_PATH``. BindCraft and ProteinMPNN ship their own
    runtime libraries, so backend processes receive only their environment's
    library directory while retaining all unrelated campaign variables
    (credentials excluded).
    """

    env = worker_environment()
    env["PATH"] = f"{env_root}/bin:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = f"{env_root}/lib"
    if not env.get("MPLCONFIGDIR"):
        temporary_root = Path(env.get("TMPDIR", "/tmp"))
        env["MPLCONFIGDIR"] = str(
            temporary_root / f"trex_mplconfig_{os.getuid()}"
        )
        Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    return env


__all__ = [
    "TERMINATION_GRACE_S",
    "WorkerLaunch",
    "is_credential_name",
    "isolated_subprocess_environment",
    "popen_kwargs",
    "terminate_process_group",
    "worker_environment",
]

"""Optional owned local Qwen server; never stop an externally managed server."""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import ProxyHandler, build_opener

from ..native.gpu import physical_gpu  # noqa: F401 - re-exported for existing callers
from .registry import validate_local_qwen_endpoint


class LocalServerConfigurationError(ValueError):
    """A local server configuration error established before the start attempt.

    An invalid ``llm.server``, a configured model the endpoint does not serve, or a missing
    serving Python or model path: restarting the same input cannot fix it, so ``trex
    design`` reports a failed startup preflight (exit 4, not restarted). An exit during
    startup, the startup deadline, no allocation time left and an occupied port keep their
    crash exits, which the launch restart loop restarts."""


def validate_server_config(value, *, base_dir: Path, worker_gpus):
    if not isinstance(value, dict):
        raise LocalServerConfigurationError("llm.server must be an object")
    if not value:
        return {}
    required = {"python", "model_path", "model_manifest", "gpu"}
    allowed = required | {"startup_timeout_s", "max_model_len", "gpu_memory_utilization", "mtp"}
    if set(value) - allowed or required - set(value):
        raise LocalServerConfigurationError(f"llm.server requires {sorted(required)}; unknown keys are rejected")
    if "mtp" in value and not isinstance(value["mtp"], bool):
        raise LocalServerConfigurationError("llm.server.mtp must be true or false")
    value = dict(value)
    for key in ("python", "model_path", "model_manifest"):
        path = Path(value[key]).expanduser()
        # Keep executable symlinks: resolving them can escape the venv.
        value[key] = str(path if path.is_absolute() else base_dir / path)
    gpu = str(value["gpu"])
    if not gpu.isdecimal() or int(gpu) in {int(worker) for worker in worker_gpus}:
        raise LocalServerConfigurationError("llm.server.gpu must be a non-worker logical GPU index")
    value["gpu"] = str(int(gpu))
    for key, default, lower, upper in [("startup_timeout_s", 1500., 1, 3600),
                                      ("max_model_len", 65536, 1024, 262144),
                                      ("gpu_memory_utilization", .90, .1, .95)]:
        n = value.setdefault(key, default)
        if isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) or not lower <= n <= upper:
            raise LocalServerConfigurationError(f"llm.server.{key} must be in [{lower}, {upper}]")
    if not isinstance(value["max_model_len"], int):
        raise LocalServerConfigurationError("llm.server.max_model_len must be an integer")
    return value


def check_endpoint(endpoint: str, model: str, *, timeout: float = 3.0):
    validate_local_qwen_endpoint(endpoint)
    opener = build_opener(ProxyHandler({}))
    with opener.open(endpoint.rstrip("/") + "/models", timeout=timeout) as response:
        payload = json.load(response)
    if model not in {row.get("id") for row in payload.get("data", [])}:
        raise LocalServerConfigurationError("Local server does not serve the configured model")


def serving_decoding_flags() -> list[str]:
    """Server-side decoding flags for the selected Qwen profile.

    ``qwen_v1`` (and any campaign profile) runs the thinking-on server with the
    qwen3 reasoning parser. Without a campaign goal profile in the environment and
    without a qualified profile, the plain server default applies (thinking disabled
    in the chat template).
    """
    from .profiles import qualified_local_profile, campaign_contract_active, selected_local_profile
    if qualified_local_profile(os.environ.get("TREX_LLM_PROFILE")) or campaign_contract_active():
        decoding = getattr(selected_local_profile(), "decoding", {})
        return ["--reasoning-parser", decoding.get("server_reasoning_parser", "qwen3"),
                *decoding.get("server_flags", [])]
    return ["--default-chat-template-kwargs", json.dumps({"enable_thinking": False})]


class LocalServerExited(RuntimeError):
    """The local server this controller started has exited mid-campaign.

    Every later LLM call would fail with a connection error until the campaign ends, so
    the controller stops (a crash exit the launch restart loop restarts, which starts a
    new server) instead of planning against a dead endpoint."""


#: The server process ``managed_local_server`` started in this process, while it runs.
_OWNED_SERVER: dict = {}


def owned_server_stop_requested() -> bool:
    """Whether this campaign deliberately stopped its own serving process."""
    return bool(_OWNED_SERVER.get("stopped"))


def stop_owned_server() -> bool:
    """End the owned server before joining in-flight HTTP calls at operator stop.

    A configured external endpoint has no owned process and is never terminated.
    Use the existing process-group cleanup and allocation deadline.
    """
    proc = _OWNED_SERVER.get("proc")
    if proc is None or owned_server_stop_requested():
        return False
    _OWNED_SERVER["stopped"] = True
    from ..backends.process_management import terminate_process_group
    terminate_process_group(proc)
    return True


def owned_server_exit() -> str | None:
    """Why the owned local server is gone, or None (alive, or no owned server)."""
    proc = _OWNED_SERVER.get("proc")
    code = proc.poll() if proc is not None else None
    if code is None:
        return None
    return f"local Qwen server exited with code {code} mid-campaign; see {_OWNED_SERVER.get('log')}"


@contextmanager
def managed_local_server(archive: Path):
    raw = os.environ.get("TREX_LOCAL_SERVER_CONFIG", "{}")
    config = json.loads(raw)
    if not config:
        yield
        return
    # A missing serving Python or model path fails before the start attempt (exit 4).
    missing = [key for key in ("python", "model_path") if not Path(config[key]).exists()]
    if missing:
        raise LocalServerConfigurationError(
            "llm.server " + ", ".join(f"{key} not found: {config[key]}" for key in missing))
    endpoint = os.environ["TREX_VLLM_BASE_URL"]
    validate_local_qwen_endpoint(endpoint)
    port = urlparse(endpoint).port
    # An occupied port belongs to someone else; do not reuse or kill its process.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    from ..execution.deadline import allocation_deadline
    from ..backends.process_management import terminate_process_group, worker_environment
    deadline = min(time.time() + config["startup_timeout_s"],
                   allocation_deadline(float(os.environ.get("TREX_MAX_WALL_H", "48")))
                   - float(os.environ.get("TREX_CLEANUP_RESERVE_S", "120")))
    if deadline <= time.time():
        raise TimeoutError("No allocation time remains for local server startup")
    # An explicit served_model_name is served as given; otherwise campaign llm.server
    # configurations serve the local Qwen alias.
    from .profiles import local_qwen_model, selected_local_profile
    decoding = getattr(selected_local_profile(), "decoding", {})
    served_name = config.get("served_model_name") or local_qwen_model().split("/", 1)[1]
    if not isinstance(served_name, str) or not served_name.strip() or any(c.isspace() for c in served_name):
        raise LocalServerConfigurationError("served_model_name must be a non-empty name without whitespace")
    command = [config["python"], "-m", "vllm.entrypoints.openai.api_server",
               "--model", config["model_path"], "--served-model-name", served_name,
               "--host", "127.0.0.1", "--port", str(port), "--max-model-len", str(config["max_model_len"]),
               "--gpu-memory-utilization", str(config["gpu_memory_utilization"]),
               *serving_decoding_flags(), "--trust-remote-code",
               # Reuses the computed prefix of a request whose start repeats an earlier one
               # (same-tick re-asks and re-decisions); greedy outputs were identical with and without it.
               "--enable-prefix-caching"]
    if config.get("mtp", False):
        command.extend(["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 3,
                                                               **decoding.get("mtp_options", {})})])
    # The served model process never receives credentials.
    env = worker_environment({"CUDA_VISIBLE_DEVICES": physical_gpu(config["gpu"]),
                              **decoding.get("server_env", {})})
    # Calling a venv Python by absolute path does not activate its command-line
    # tools. FlashInfer invokes ninja by name; keep the venv symlink location.
    python_bin = Path(config["python"]).parent
    if python_bin.is_absolute():
        env["PATH"] = str(python_bin) + os.pathsep + env.get("PATH", os.defpath)
    archive.mkdir(parents=True, exist_ok=True)
    proc = None
    from ..campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    log_paths = (archive / "local_qwen.log",)
    try:
        with log_paths[0].open("ab") as out, log_paths[-1].open("ab") as err:
            proc = subprocess.Popen(command, env=env, stdout=out,
                                    stderr=err if len(log_paths) > 1 else subprocess.STDOUT,
                                    start_new_session=True)
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"Local Qwen exited during startup; see {log_paths[-1]}")
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError("Local Qwen startup deadline exceeded")
            try:
                check_endpoint(endpoint, served_name, timeout=min(3, remaining))
                break
            except (OSError, ValueError):
                time.sleep(min(1, max(0, deadline - time.time())))
        _OWNED_SERVER.update(proc=proc, log=str(log_paths[-1]))
        yield
    finally:
        _OWNED_SERVER.clear()
        if proc is not None:
            terminate_process_group(proc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a controller command is required")
    child = None
    def forward(signum, frame):
        if child is not None:
            child.send_signal(signum)
        else:
            raise KeyboardInterrupt
    previous = {s: signal.signal(s, forward) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        with managed_local_server(args.archive):
            child = subprocess.Popen(command)
            return child.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())

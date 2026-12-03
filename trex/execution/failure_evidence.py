"""Bounded failure evidence. Runtime failures are not binding-quality evidence."""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from .artifact_paths import artifact_directory, resolve_worker_log


def _native_error_event(slot):
    """Read a bounded, exact-launch error receipt, never a foreign/stale event."""
    path = getattr(slot.proc, "_trex_progress_path", None)
    protocol = getattr(slot.proc, "_trex_progress_protocol_id", None)
    candidate = getattr(getattr(slot, "cand", None), "candidate_id", None)
    started = getattr(slot, "launched_at", None)
    if not path or not protocol or not candidate or started is None:
        return None
    try:
        with Path(path).open("rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - 65536))
            lines = handle.read(65536).splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            event = json.loads(line)
            if (not isinstance(event, dict) or event.get("schema_version") != 1
                    or event.get("phase") != "af2_score"
                    or event.get("candidate_id") != candidate or event.get("protocol_id") != protocol
                    or not isinstance(event.get("timestamp"), (int, float))
                    or not started <= event["timestamp"] <= time.time() + 5):
                continue
        except (ValueError, TypeError):
            continue
        # A later attempt/completion supersedes an earlier error in this launch.
        if event.get("event") != "error" or not isinstance(event.get("error_message"), str):
            return None
        return event, {"native_error_event_path": str(path),
                       "native_error_event_sha256": hashlib.sha256(line).hexdigest()}
    return None


def classify_worker_failure(slot, *, return_code: int | None, parser_error: str = ""):
    """Failure category plus, when present, the native final/attempt ledger summary.

    The ledger (written by the BindCraft2 parser before this runs)
    separates unfinished trajectories, native filter rejection and possible
    parser omission for a launch that produced no final records.
    """
    bins, artifacts = _classify_worker_failure(slot, return_code=return_code, parser_error=parser_error)
    from ..output_parsers.native_ledger import LEDGER_FILENAME, ledger_bins, read_ledger
    progress = getattr(slot.proc, "_trex_progress_path", None)
    directory = artifact_directory(output_dir=getattr(slot, "out_dir", None), progress_path=progress)
    ledger = read_ledger(Path(directory)) if directory is not None else None
    if ledger is not None:
        bins = {**bins, **ledger_bins(ledger)}
        artifacts = {**artifacts, "native_ledger_path": str(Path(directory) / LEDGER_FILENAME)}
    if directory is not None:
        checkpoints = Path(directory) / "native_final_checkpoints"
        try:
            if checkpoints.is_dir():
                # Retained raw structures are not scored results or automatic L admission.
                artifacts["native_final_checkpoints"] = str(checkpoints)
        except OSError as exc:
            bins["failure_diagnostic_read_error"] = f"{type(exc).__name__}: {exc}"
    return bins, artifacts


def _classify_worker_failure(slot, *, return_code: int | None, parser_error: str = ""):
    progress = getattr(slot.proc, "_trex_progress_path", None)
    path, read_error = resolve_worker_log(
        output_dir=slot.out_dir, progress_path=progress,
        worker_log_path=getattr(slot.proc, "_trex_worker_log_path", None),
    )
    tail = b""
    if path is not None:
        try:
            with path.open("rb") as handle:
                handle.seek(0, 2)
                handle.seek(max(0, handle.tell() - 65536))
                tail = handle.read(65536)
        except OSError as exc:
            read_error = f"{type(exc).__name__}: {exc}"
    artifacts = {}
    if path is not None and tail:
        artifacts = {"worker_log": str(path),
                     "failure_log_tail_sha256": hashlib.sha256(tail).hexdigest()}
    # A controller signal ends a worker for administrative reasons.  It does
    # not demonstrate that the backend reached its own runtime ceiling.
    if getattr(slot, "interruption_reason", "") and return_code != 0:
        if str(slot.interruption_reason).startswith(("resource_lease_expired:", "resource_watch_unavailable:")):
            bins = {"failure_category": "resource_limit", "failure_certainty": "controller_resource_authority",
                     "failure_phase": "lease_supervision",
                     "failure_excerpt": str(slot.interruption_reason)}
        elif str(slot.interruption_reason).startswith("scientific_stop:"):
            bins = {"failure_category": "scientific_stop", "failure_certainty": "validated_controller_action",
                     "failure_phase": "scientific_review",
                     "failure_excerpt": str(slot.interruption_reason)}
        else:
            bins = {"failure_category": "operator_interrupt",
                     "failure_certainty": "controller_signal",
                     "failure_phase": "campaign_shutdown",
                     "failure_excerpt": str(slot.interruption_reason)}
    else:
        text = tail.decode("utf-8", errors="replace")
        # JAX probes optional platforms on CUDA hosts. These INFO messages can
        # mention a missing libtpu.so without being the cause of a worker failure.
        # Keep the original log/hash, but do not present a benign probe as evidence.
        text = "\n".join(line for line in text.splitlines() if not (
            "jax._src.xla_bridge" in line and re.search(r"\bINFO\b", line)
            and re.search(r"Unable to initialize backend ['\"](?:tpu|rocm)['\"]", line)
        ))
        patterns = (
            ("oom", r"(?im)^.*(?:RESOURCE_EXHAUSTED|CUDA out of memory|OutOfMemoryError|out of memory while trying to allocate).*$"),
            ("runtime_cuda", r"(?im)^.*(?:cuSolver internal error|gpusolverDnCreate.*failed|CUSOLVER_STATUS_INTERNAL_ERROR).*$"),
            ("runtime_dependency", r"(?im)^.*(?:Ninja is required to load C\+\+ extensions|CUDA_HOME environment variable is not set).*$"),
            ("runtime_compilation", r"(?im)^.*(?:fatal error:.*\.(?:h|hpp): No such file or directory|Error building extension ['\"]).*$"),
            ("input", r"(?im)^.*(?:FileNotFoundError|No such file or directory|Invalid contig string|omegaconf\.errors\.(?:InterpolationKeyError|InterpolationResolutionError|MissingMandatoryValue|ConfigKeyError)).*$"),
        )
        category, certainty, excerpt = "unknown", "unresolved", ""
        native = _native_error_event(slot) if return_code != 0 else None
        evidence_text = native[0]["error_message"] if native else text
        # These are observed signatures, not a claim to know the upstream root cause.
        for label, pattern in patterns:
            match = re.search(pattern, evidence_text)
            if match:
                category, certainty, excerpt = label, "observed_signature", match.group()[:500]
                break
        if native:
            if category == "unknown":
                category = "af2_evaluation"
            certainty = "native_error_event"
            excerpt = f"{native[0].get('error_type', 'Error')}: {native[0]['error_message']}"[:500]
        if category == "unknown" and return_code == -1:
            category, certainty = "timeout", "controller_event"
        if category == "unknown" and parser_error:
            category, certainty, excerpt = "parser", "caught_exception", parser_error[:500]
        # A timeout or unclassified native exception still has observable context.
        # Preserve that context for the next LLM input without inventing a root cause.
        if not excerpt and text.strip():
            excerpt = "\n".join(line.rstrip() for line in text.splitlines() if line.strip())[-500:]
        bins = {
            "failure_category": category, "failure_certainty": certainty,
            "failure_phase": "af2_score" if native else ("output_parse" if category == "parser" else "backend_execution"),
            "failure_excerpt": excerpt,
        }
        if native:
            artifacts.update(native[1])
    if return_code is not None:
        bins["return_code"] = str(return_code)
    if read_error:
        bins["failure_diagnostic_read_error"] = read_error
    if parser_error and bins["failure_category"] != "parser":
        bins["secondary_parser_error"] = parser_error[:500]
    return bins, artifacts


def _recorded_mapping(value):
    """Decode a stored JSON object without filling absent native settings."""
    if value is None or value == "":
        return None, "missing"
    from ..identity import digest
    try:
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            return None, "invalid"
        digest(parsed)  # Reject non-finite values that cannot enter exact JSON evidence.
    except (ValueError, TypeError):
        return None, "invalid"
    return parsed, "recorded"


def recorded_launch_configuration(value):
    """(recorded effective launch configuration as the LLMs read it, status); see
    ``af2_models.launch_configuration_view``."""
    from ..af2_models import launch_configuration_view
    configuration, status = _recorded_mapping(value)
    return launch_configuration_view(configuration), status


def failure_summary(record):
    """Keep one result's observed diagnostic and recorded execution conditions together."""
    from ..identity import digest
    from ..schemas import to_jsonable
    bins, artifacts = record.bins or {}, record.artifacts or {}
    category = bins["failure_category"]
    excerpt = bins.get("failure_excerpt", "")
    secondary = bins.get("secondary_parser_error")
    if secondary:
        label = ("Controller stop reason" if category in {"resource_limit", "scientific_stop"}
                 else "Primary diagnostic")
        excerpt = f"{label}: {excerpt}\nSecondary parser error: {secondary}"
    configuration, status = recorded_launch_configuration(bins.get("effective_launch_config"))
    summary = {"result_id": record.result_id, "category": category,
               "certainty": bins.get("failure_certainty", "unresolved"),
               "phase": bins.get("failure_phase"), "excerpt": excerpt,
               "worker_log": artifacts.get("worker_log"),
               "log_tail_sha256": artifacts.get("failure_log_tail_sha256"),
               "execution": {"launch_key": bins.get("worker_launch_key") or None,
                             "configuration_status": status, "configuration": configuration}}
    try:
        summary["result_sha256"] = digest(to_jsonable(record))
    except (ValueError, TypeError) as exc:
        summary["result_sha256"] = None
        summary["result_identity_error"] = f"{type(exc).__name__}: {exc}"[:240]
    native_keys = ("classification", "reasons", "finals", "trajectories")
    if any("native_ledger_" + key in bins for key in native_keys):
        native = {key: bins.get("native_ledger_" + key) for key in ("classification", "reasons")}
        invalid = []
        for key in ("finals", "trajectories"):
            native[key], native_status = _recorded_mapping(bins.get("native_ledger_" + key))
            if native_status == "invalid":
                invalid.append(key)
        if invalid:
            native["invalid_fields"] = invalid
        summary["native_diagnostics"] = native
    return summary


def compact_failure_facts(summary):
    """Decision facts only; logs, hashes and other provenance stay with the source."""
    execution = summary.get("execution") or {}
    configuration = execution.get("configuration")
    return {"category": summary.get("category", "unresolved"),
            "config": configuration,
            "reason": (summary.get("excerpt") or "")[:300]}


def compact_result_failure(record):
    """Use recorded diagnostics/settings; absence stays unknown, not native defaults."""
    own = (failure_summary(record) if record.bins.get("failure_category") else {
        "category": "unresolved", "excerpt": record.bins.get("failure_excerpt", ""),
        "execution": {"configuration": recorded_launch_configuration(
            record.bins.get("effective_launch_config"))[0]}})
    return compact_failure_facts(own)


def summarize_failures(records):
    failures = [r for r in records if (r.bins or {}).get("failure_category")
                and (r.bins or {}).get("failure_category") != "operator_interrupt"]
    counts = {}
    for record in failures:
        key = record.bins["failure_category"]
        counts[key] = counts.get(key, 0) + 1
    return counts, [failure_summary(record) for record in failures[-4:]]


def bind_launch_configuration(slot):
    """Bind a newly written native sidecar once, at the actual worker start."""
    import os
    from .worker_identity import launch_key
    directory = artifact_directory(output_dir=slot.out_dir,
        progress_path=getattr(slot.proc, "_trex_progress_path", None))
    if directory is None:
        return
    path = directory / "launch_configuration.json"
    try:
        if path.stat().st_size > 65536:
            return
        data = json.loads(path.read_text())
    except (FileNotFoundError, NotADirectoryError, ValueError):
        return
    if not isinstance(data, dict) or data.get("candidate_id") != slot.cand.candidate_id:
        return
    key = launch_key(slot)
    if "worker_launch_key" in data:
        return  # An older attempt's binding is never reassigned to this worker.
    data["worker_launch_key"] = key
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as handle:
        json.dump(data, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def launch_configuration(slot):
    progress = getattr(slot.proc, "_trex_progress_path", None)
    directory = artifact_directory(output_dir=slot.out_dir, progress_path=progress)
    if directory is None:
        return {}, {}
    from ..identity import StorageWriteError, storage_write
    for name in ("launch_configuration.json",):
        path = Path(directory) / name
        try:
            # Read on every archive append; a transient error is retried
            # (StorageWriteError), never a row without its configuration or a raw error that settles
            # the launch. An absent, unreadable or oversized file is still no configuration.
            with storage_write(f"read {path}"):
                if path.stat().st_size > 65536:
                    continue
                metadata = json.loads(path.read_text())
        except StorageWriteError:
            raise
        except (ValueError, OSError):
            continue
        if not isinstance(metadata, dict):
            continue
        if name == "launch_configuration.json":
            from .worker_identity import launch_key
            if (metadata.get("candidate_id") != slot.cand.candidate_id
                    or metadata.get("worker_launch_key") != launch_key(slot)):
                continue
        keys = ("requested_config", "effective_config", "effective_memory_environment", "progress_protocol_id", "phase_workload",
                "effective_config_scope", "initial_default_profile", "runtime_settings", "native_overrides", "batch_policy")
        view = {k: metadata[k] for k in keys if k in metadata}
        return {"effective_launch_config": json.dumps(view, sort_keys=True)}, {"launch_configuration": str(path)}
    return {}, {}

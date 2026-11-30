"""Opt-in, bounded campaign timeout credits from durable native scores.

This is execution-health evidence, never a ResultRecord, qualification or SU.
No log text, file mtime, reward scalar, or failed prediction earns time.
"""

from __future__ import annotations
from ..evaluation_policy import record_policy

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping



def enabled_environment(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}


@dataclass(frozen=True)
class AdaptiveTimeoutConfig:
    enabled: bool = False
    max_extension_s: float = 5400.0
    work_allowance_s: float = 1800.0
    improvement_credit_s: float = 600.0
    max_improvement_credits: int = 6
    stale_s: float = 1200.0
    min_observations: int = 3
    min_improvement_interval_s: float = 120.0
    max_trials: int = 256  # Range-checked but unused; file/line limits bound ingestion.
    plddt_epsilon: float = 1.0
    ipae_epsilon: float = 0.01
    rmsd_epsilon: float = 0.1

    @classmethod
    def from_mapping(cls, values):
        if not isinstance(values, dict) or set(values) - set(cls.__dataclass_fields__):
            raise ValueError("execution.adaptive_timeout contains unknown fields")
        if "enabled" in values and not isinstance(values["enabled"], bool):
            raise ValueError("adaptive_timeout.enabled must be boolean")
        for name, value in values.items():
            if name != "enabled" and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError(f"adaptive_timeout.{name} must be numeric")
        # Use the same range checks for YAML and environment-variable configuration.
        env = {f"TREX_ADAPTIVE_{k.upper()}": str(v) for k,v in values.items() if k != "enabled"}
        env["TREX_ADAPTIVE_TIMEOUT"] = "1"
        from dataclasses import replace
        return replace(cls.from_environment(env), enabled=values.get("enabled", False))

    @classmethod
    def from_environment(cls, environment=None) -> "AdaptiveTimeoutConfig":
        environment = os.environ if environment is None else environment
        defaults = cls()
        if environment.get("TREX_ADAPTIVE_TIMEOUT", "").lower() not in {"1", "true", "yes"}:
            return defaults
        fields = {"enabled": True}
        # Explicit upper bounds protect against accidentally unlimited renewals.
        limits = {
            "max_extension_s": (0, 21600), "work_allowance_s": (0, 3600),
            "improvement_credit_s": (1, 1800), "max_improvement_credits": (0, 12),
            "stale_s": (1, 3600), "min_observations": (3, 100),
            "min_improvement_interval_s": (30, 3600), "max_trials": (1, 1024),
            "plddt_epsilon": (0.1, 100), "ipae_epsilon": (0.001, 1),
            "rmsd_epsilon": (0.01, 100),
        }
        for name, (lower, upper) in limits.items():
            default = getattr(defaults, name)
            raw = environment.get(f"TREX_ADAPTIVE_{name.upper()}", str(default))
            value = float(raw)
            if not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"invalid TREX_ADAPTIVE_{name.upper()}: {raw}")
            if isinstance(default, int):
                if value != int(value):
                    raise ValueError(f"TREX_ADAPTIVE_{name.upper()} must be integral")
                value = int(value)
            fields[name] = value
        return cls(**fields)


@dataclass(frozen=True)
class ProgressEvidence:
    valid_observations: int = 0
    trials: int = 0
    improvement_credits: int = 0
    last_work_at: float | None = None
    error_seen: bool = False
    rejected_events: int = 0
    read_error: str | None = None


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _metric_vector(event: Mapping, family: str) -> tuple[float, ...] | None:
    metrics = event.get("canonical_metrics")
    if not isinstance(metrics, dict) or any(_finite(v) is None for v in metrics.values()):
        return None
    plddt, ipae = metrics.get("pLDDT"), metrics.get("iPAE")
    if plddt is None or ipae is None or not (0 <= plddt <= 100 and 0 <= ipae <= 1):
        return None
    # Higher is better for every component. Keep one coherent vector, not
    # independently mixed maxima from different predictions.
    vector = (float(plddt), -float(ipae))
    rmsd = metrics.get("binder_scRMSD")
    if rmsd is not None:
        if rmsd < 0:
            return None
        vector += (-float(rmsd),)
    elif family.startswith("complexa_"):
        return None
    return vector


def read_progress(
    path: Path | None, *, family: str, candidate_id: str,
    launched_at: float, now: float, config: AdaptiveTimeoutConfig,
    expected_protocol_id: str | None = None,
) -> ProgressEvidence:
    """Recompute credits deterministically; replay/duplicate events earn nothing.

    An unfinished final JSONL line is ignored until the writer completes it.
    Reader limits fail closed rather than trusting a truncated event history.
    """
    if path is None or not path.exists():
        return ProgressEvidence()
    try:
        with path.open("rb") as handle:
            data = handle.read(8 * 1024 * 1024 + 1)
        if len(data) > 8 * 1024 * 1024:
            return ProgressEvidence(read_error="progress_file_too_large")
        lines = data.splitlines(keepends=True)
        if len(lines) > 10000:
            return ProgressEvidence(read_error="too_many_progress_events")
    except OSError as error:
        return ProgressEvidence(read_error=type(error).__name__)
    seen_work: dict[tuple[str, str, str], int] = {}
    baselines: dict[str, tuple[float, ...]] = {}
    counts: dict[str, int] = {}
    observations = improvements = rejected = 0
    last_work = None
    last_grant = launched_at
    previous_timestamp = launched_at - 1.0
    error_seen = False
    epsilons = (config.plddt_epsilon, config.ipae_epsilon, config.rmsd_epsilon)
    for raw in lines:
        if not raw.endswith(b"\n"):
            continue
        try:
            event = json.loads(raw)
        except (ValueError, UnicodeError):
            rejected += 1
            continue
        if not isinstance(event, dict) or event.get("schema_version") != 1:
            rejected += 1
            continue
        timestamp = _finite(event.get("timestamp"))
        if (timestamp is None or timestamp < previous_timestamp or timestamp > now
                or timestamp < launched_at - 1.0
                or not candidate_id or event.get("candidate_id") != candidate_id):
            rejected += 1
            continue
        previous_timestamp = timestamp
        if event.get("event") == "error":
            error_seen = True
            continue
        protocol, trial, phase = (event.get(k) for k in ("protocol_id", "trial_id", "phase"))
        work = event.get("completed_work")
        vector = _metric_vector(event, family)
        if (event.get("event") != "progress" or phase != "af2_score"
                or (expected_protocol_id is not None and event.get("launch_protocol_id", protocol) != expected_protocol_id)
                or not isinstance(protocol, str) or not 1 <= len(protocol) <= 128
                or not isinstance(trial, str) or not 1 <= len(trial) <= 4096
                or isinstance(work, bool) or not isinstance(work, int) or work < 1
                or vector is None):
            rejected += 1
            continue
        key = (protocol, trial, phase)
        if work <= seen_work.get(key, 0):
            continue
        # Do not mistake a busy worker for a stalled one after 256 trials.
        # Exact deduplication is already bounded by the 8 MiB / 10,000-line
        # reader guards; retain all valid observations within that envelope.
        seen_work[key] = work
        observations += 1
        last_work = timestamp
        counts[protocol] = counts.get(protocol, 0) + 1
        if protocol not in baselines:
            baselines[protocol] = vector
            continue
        baseline = baselines[protocol]
        if len(vector) != len(baseline):
            continue  # A changed scoring schema is not comparable.
        delta = tuple(a - b for a, b in zip(vector, baseline))
        if (counts[protocol] >= config.min_observations
                and improvements < config.max_improvement_credits
                and timestamp - last_grant >= config.min_improvement_interval_s
                and all(d >= -1e-12 for d in delta)
                and any(d >= epsilon for d, epsilon in zip(delta, epsilons))):
            improvements += 1
            baselines[protocol] = vector
            last_grant = timestamp
    return ProgressEvidence(observations, len(seen_work), improvements, last_work,
                            error_seen, rejected)


def result_progress(archive, slot, *, now, config):
    """Verified completed outputs can earn bounded time on any backend.

    Persisted observation times survive restart; duplicate sequences and re-parses
    cannot renew time. Only canonical strict outputs earn a quality bonus. Native
    confidence is never converted to an AF2 threshold or pH/affinity endpoint.
    """
    from ..schemas import ResultRecord
    from ..success_criteria import is_strict_success
    from .worker_accounting import launch_key
    if archive is None or not hasattr(archive, "iter_records"):
        return ProgressEvidence()
    key = launch_key(slot)
    seen, successful = set(), []
    errors = False
    for record in archive.iter_records(ResultRecord):
        bins = record.bins or {}
        if bins.get("worker_launch_key") != key:
            continue
        if record.exit_status != "ok":
            errors = True
            continue
        if bins.get("output_chain_identity") != "verified" or not record.artifacts.get("pdb_path"):
            continue
        try:
            mapping = json.loads(record.artifacts["output_chain_map"])
            sequence = mapping["sequence_sha256"][mapping["binder_chain"]]
            observed = float(bins["worker_observed_at"])
        except (KeyError, TypeError, ValueError):
            continue
        if (not isinstance(sequence, str) or sequence in seen or not math.isfinite(observed)
                or not slot.launched_at <= observed <= now):
            continue
        seen.add(sequence)
        strict = (bins.get("scoring_protocol_status") == "verified"
                  and (record.method_family.startswith("complexa_") or record.method_family == "structure_refilter")
                  and is_strict_success(record.metrics, policy=record_policy(record)))
        successful.append((observed, strict))
    successful.sort()
    credits = 0
    last_grant = slot.launched_at
    for index, (observed, strict) in enumerate(successful, 1):
        if (strict and index >= config.min_observations
                and observed - last_grant >= config.min_improvement_interval_s
                and credits < config.max_improvement_credits):
            credits += 1
            last_grant = observed
    return ProgressEvidence(len(successful), len(successful), credits,
                            successful[-1][0] if successful else None, errors)


def combine_progress(native, completed):
    """Two views of one launch do not add independent observations or credits."""
    times = [x for x in (native.last_work_at, completed.last_work_at) if x is not None]
    return ProgressEvidence(max(native.valid_observations, completed.valid_observations),
                            max(native.trials, completed.trials),
                            max(native.improvement_credits, completed.improvement_credits),
                            max(times) if times else None,
                            native.error_seen or completed.error_seen,
                            native.rejected_events + completed.rejected_events,
                            native.read_error or completed.read_error)


@dataclass(frozen=True)
class AdaptiveDecision:
    timeout_reason: str | None
    reason: str
    deadline: float | None
    extension_s: float
    evidence: ProgressEvidence


def adaptive_timeout_decision(
    *, family: str, stock_reason: str | None, ceiling_s: float,
    launched_at: float, now: float, campaign_deadline: float | None,
    config: AdaptiveTimeoutConfig, evidence: ProgressEvidence,
) -> AdaptiveDecision:
    """Bounded extension, not a replacement for stock early-yield semantics."""
    if not config.enabled:
        return AdaptiveDecision(stock_reason, "stock_policy", None, 0.0, evidence)
    if not family.startswith("complexa_") and evidence.valid_observations == 0:
        return AdaptiveDecision(stock_reason, "stock_policy", campaign_deadline, 0.0, evidence)
    absolute = launched_at + ceiling_s + config.max_extension_s
    if campaign_deadline is not None:
        absolute = min(absolute, campaign_deadline)
        if now >= campaign_deadline:
            return AdaptiveDecision("adaptive-absolute-deadline", "absolute_deadline", absolute, 0.0, evidence)
    if now >= absolute:
        return AdaptiveDecision("adaptive-absolute-deadline", "absolute_deadline", absolute, 0.0, evidence)
    if stock_reason is None:
        return AdaptiveDecision(None, "stock_policy", absolute, 0.0, evidence)
    if evidence.error_seen or evidence.read_error:
        return AdaptiveDecision(stock_reason, "error_no_extension", absolute, 0.0, evidence)
    if evidence.last_work_at is None:
        return AdaptiveDecision(stock_reason, "no_valid_progress", absolute, 0.0, evidence)
    # Completed work earns exactly ONE allowance, never one per trial/stage.
    extension = min(config.max_extension_s, config.work_allowance_s +
                    config.improvement_credit_s * evidence.improvement_credits)
    deadline = min(absolute, launched_at + ceiling_s + extension,
                   evidence.last_work_at + config.stale_s)
    if now >= deadline:
        return AdaptiveDecision(stock_reason, "progress_stale_or_credit_exhausted", deadline, extension, evidence)
    return AdaptiveDecision(None, "finite_progress_extension", deadline, extension, evidence)


def audit_timeout_decision(path: Path, *, candidate_id: str, family: str,
                           now: float, config: AdaptiveTimeoutConfig,
                           decision: AdaptiveDecision,
                           proposed_decision: AdaptiveDecision | None = None) -> None:
    """Separate execution-health JSONL; never fed into scientific archives."""
    record = {"schema_version": 1, "event": "adaptive_timeout_decision",
              "timestamp": now, "candidate_id": candidate_id, "method_family": family,
              "policy": asdict(config), "decision": asdict(decision),
              "diagnostic_only": True, "su_credit": 0}
    if proposed_decision is not None:
        record["proposed_decision"] = asdict(proposed_decision)
    with path.open("a") as handle:
        handle.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


__all__ = ["AdaptiveTimeoutConfig", "ProgressEvidence", "AdaptiveDecision",
           "read_progress", "adaptive_timeout_decision", "audit_timeout_decision",
           "enabled_environment"]

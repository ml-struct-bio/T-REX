"""Evaluator identity and failure classes of canonical L and observation attempts.

``trex.execution.tranche_controller`` re-exports these names. They live here so
that observation and pH modules do not import the controller-side tranche
adapter, and observation receipts do not bind controller/LLM code.
"""
from __future__ import annotations

import re

from ..identity import digest


def evaluator_profile(report: dict) -> dict:
    """Frozen evaluator identity of a canonical L report (content, not mount paths)."""
    provenance = report["evaluator_provenance"]
    from ..campaign_profiles import STRUCTURAL_PROFILES, rmsd_definition
    settings = report["scoring_protocol"]
    profile = report.get("observation_profile")
    if profile in STRUCTURAL_PROFILES:
        # The same prediction settings can produce different strict axes. Bind the
        # v2 metric contract into request/evaluation identity; other profiles hash the
        # prediction settings alone.
        from ..af2_models import CANDIDATE_HASH_MODEL_RULE, model_rule
        if model_rule(profile) == CANDIDATE_HASH_MODEL_RULE:
            # The evaluator binds all five multimer weights and the draw rule; the model a
            # report used is checked against its expected model separately.
            settings = {**settings, "model_names": CANDIDATE_HASH_MODEL_RULE}
        settings = {"prediction": settings, "observation_profile": profile,
                    "rmsd_definition": rmsd_definition(profile)}
    result = {"revision_sha256": digest({"source_files": provenance["source_files"],
                                       "runner_files": provenance["runner_files"]}),
            "weights_sha256": digest({k: v["sha256"] for k, v in provenance["weights"].items()}),
            "settings_sha256": digest(settings)}
    return result


class EvaluationFailure(ValueError):
    """An L attempt failure with its failure class (transient classes retry once)."""

    def __init__(self, failure_class, message):
        super().__init__(message)
        self.failure_class = failure_class


# Worker-log signature (failure_evidence) -> failure class for a process with no AF2 receipt.
_PROCESS_FAILURES = {"oom": "oom", "timeout": "timeout", "resource_limit": "timeout",
                     "runtime_dependency": "evaluator_infrastructure", "runtime_compilation": "evaluator_infrastructure",
                     "input": "io", "operator_interrupt": "administrative_interrupt",
                     "scientific_stop": "administrative_interrupt"}
# Interruption reasons that end an attempt for the campaign's sake: the allocation
# or drain deadline, set by the lease watcher, the supervision loop or the drain; or an
# attempt still recorded running that the controller lost through its own restart.
ADMINISTRATIVE_REASONS = ("allocation_deadline", "campaign_drain_deadline", "controller_restart")
_DETERMINISTIC_TRACEBACK = re.compile(r"(?m)^(?:[\w.]+\.)?(?:ValueError|ChainIdentityError): ")


def classify_evaluation_failure(slot, exc) -> str:
    """Failure class of a failed canonical L attempt; unknown is terminal, never retried blindly."""
    if isinstance(exc, EvaluationFailure) and exc.failure_class != "missing_receipt":
        return exc.failure_class
    if isinstance(exc, EvaluationFailure):
        reason = str(getattr(slot, "interruption_reason", "") or "")
        if reason.startswith(ADMINISTRATIVE_REASONS):
            return "administrative_interrupt"  # The campaign, not the attempt, ended
        if reason.startswith(("resource_lease_expired", "resource_watch_unavailable")):
            return "timeout"
        from ..execution.failure_evidence import classify_worker_failure
        code = getattr(getattr(slot, "proc", None), "returncode", None)
        bins, _ = classify_worker_failure(slot, return_code=code if code is not None else -1)
        if bins["failure_category"] in _PROCESS_FAILURES:
            return _PROCESS_FAILURES[bins["failure_category"]]
        if _DETERMINISTIC_TRACEBACK.search(bins.get("failure_excerpt", "")):
            return "input_invalid"  # runner input/mapping validation: same input fails the same way
        return "process_exit"
    if isinstance(exc, OSError):
        return "io"
    if isinstance(exc, (KeyError, TypeError)):
        return "receipt"
    return "identity"

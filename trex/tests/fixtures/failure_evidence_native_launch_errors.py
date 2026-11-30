"""Fixtures and helpers that ``test_failure_evidence_native_launch_errors.py`` shares with other test modules."""


def event(**changes):
    return dict(dict(schema_version=1, event="error", phase="af2_score", timestamp=101.,
        candidate_id="candidate", protocol_id="protocol", error_type="XlaRuntimeError",
        error_message="operation gpusolverDnCreate(&handle) failed: cuSolver internal error"), **changes)

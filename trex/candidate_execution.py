"""Frozen execution metadata for checked Build and system-produced candidates."""
from __future__ import annotations

from pathlib import Path


def _bucket(value):
    if not isinstance(value, str) or not value or value.startswith("defined_by_"):
        raise ValueError("Frozen execution metadata has no runtime bucket")
    return value


def runtime_bucket_for(candidate, *, binding=None, archive_root=None, output_directory=None):
    """Read the actual frozen run/launch runtime binding.

    Explicit binding is a parser/launch-context value, never a new candidate field.
    File readers reuse the existing file-signature cache, not the live registry.
    """
    from .schemas import ActionCandidate
    if not isinstance(candidate, ActionCandidate):
        raise TypeError("An admitted ActionCandidate record is required")
    if binding is not None:
        return _bucket(binding)
    from .proton.cache import json_file, memo_files
    def metadata(path):
        return memo_files("candidate runtime metadata", [path], None, lambda: json_file(path))
    family = candidate.method_family
    config = candidate.config_delta or {}
    root = Path(archive_root) if archive_root is not None else None
    if root is None and any(config.get(key) for key in
            ("tranche_obligation_id", "evaluator_canary_id", "observation_id")):
        raise ValueError("System observation has no frozen source runtime binding")
    if root is not None:
        if config.get("tranche_obligation_id") or config.get("evaluator_canary_id"):
            path = root / "tranche_controller_config.json"
            if not path.is_file():
                raise ValueError("Canonical obligation has no frozen observation-profile binding")
            return _bucket(metadata(path).get("observation_profile", "canonical_af2_target_aligned"))
        if config.get("observation_id"):
            from .observations.dispatch import payload
            from .observations.ledger import records
            from .execution.tranches import TrancheLedger
            if (root / "sequence_tranches.json").is_file():
                record = records(TrancheLedger(root)._read_view()).get(config["observation_id"])
                if (record is not None and record.get("execution_family") == family
                        and payload(record, config.get("attempt")) == config):
                    return _bucket(record["execution_family"])
            raise ValueError("Advisory action has no matching admitted runtime binding")
        from .methods.resolve import RESOLVED_METHODS_FILE, RESOLVED_SCHEMA
        path = root / RESOLVED_METHODS_FILE
        if path.is_file():
            document = metadata(path)
            if document.get("schema") != RESOLVED_SCHEMA:
                raise ValueError("Unknown frozen method resolution")
            entry = document.get("methods", {}).get(family)
            if entry is not None and entry.get("spec") is not None:
                return _bucket(((entry.get("spec") or {}).get("capability") or {}).get("runtime_bucket_id"))
        path = root / "run_provenance.json"
        if path.is_file():
            rows = metadata(path).get("backend_extensions", [])
            matching = [row for row in rows if row.get("family") == family]
            if len(matching) == 1 and matching[0].get("runtime_bucket_id") is not None:
                return _bucket(matching[0]["runtime_bucket_id"])
    if output_directory is not None:
        directory = Path(output_directory)
        for path in (directory / "launch.json", directory / "results" / "launch.json"):
            if not path.is_file():
                continue
            launch = metadata(path)
            if launch.get("candidate_id") != candidate.candidate_id or launch.get("family") != family:
                raise ValueError("Worker launch belongs to a different candidate or method")
            definition = launch.get("method_definition") or {}
            if definition.get("family") != family:
                raise ValueError("Worker launch method definition differs from its family")
            return _bucket(definition.get("runtime_bucket_id"))
    raise ValueError(f"No frozen runtime binding for {family}")

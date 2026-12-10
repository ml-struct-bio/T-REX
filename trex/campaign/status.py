"""Read-only, compact status view over an append-only campaign archive."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..document_formats import document_schema

from ..archive import Archive
from ..dispatch_outcomes import count_dispatch_outcomes
from ..schemas import DispatchRecord, EvidenceSummary, LaunchDecision, ResultRecord


STATUS_SCHEMA = "trex.campaign-status"


@dataclass(frozen=True)
class CampaignStatus:
    archive_root: Path
    campaign_input: dict[str, Any] | None
    input_artifact_status: str
    record_counts: dict[str, int]
    dispatch_counts: dict[str, int]
    dispatch_outcome_counts: dict[str, int]
    launch_counts: dict[str, int]
    result_counts: dict[str, int]
    latest_evidence: dict[str, Any] | None
    provenance_files: tuple[str, ...]
    skipped_records: dict[str, int]
    warnings: tuple[str, ...]
    runtime_checkpoint: dict[str, Any] | None = None
    operational_health: dict[str, Any] | None = None
    methods: dict[str, Any] | None = None
    llm_calls: dict[str, Any] | None = None
    target: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": STATUS_SCHEMA,
            "archive_root": str(self.archive_root),
            "campaign": self.campaign_input,
            "input_artifact_status": self.input_artifact_status,
            "record_counts": self.record_counts,
            "execution": {
                "dispatch_status": self.dispatch_counts,
                "dispatch_outcome": self.dispatch_outcome_counts,
                "launch_status": self.launch_counts,
                "result_exit_status": self.result_counts,
            },
            "latest_evidence": self.latest_evidence,
            "runtime_checkpoint": self.runtime_checkpoint,
            "operational_health": self.operational_health,
            "methods": self.methods,
            "llm_calls": self.llm_calls,
            "target": self.target,
            "provenance": {
                "present": bool(self.provenance_files),
                "files": list(self.provenance_files),
            },
            "integrity": {
                "scope": "typed read health; run trex-analyze validate for full validation",
                "skipped_records": self.skipped_records,
                "warnings": list(self.warnings),
            },
        }


def _latest_resolved_input(
    root: Path,
) -> tuple[dict[str, Any] | None, str | None]:
    candidates = sorted(
        root.glob("campaign_resolved*.json"),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
    )
    if not candidates:
        return None, None
    try:
        payload = json.loads(candidates[-1].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{candidates[-1].name}: invalid resolved input: {exc}"
    if not isinstance(payload, dict):
        return None, f"{candidates[-1].name}: resolved input must be a JSON object"
    try:
        schema = document_schema(payload)
    except ValueError as exc:
        return None, f"{candidates[-1].name}: {exc}"
    if schema == "trex.paired-job":
        if not payload.get("target_id"):
            return None, f"{candidates[-1].name}: paired input has no target_id"
        return {"name": payload.get("name"), "target": payload.get("target"),
                "target_id": payload["target_id"], "source_sha256": payload.get("source_sha256"),
                "max_wall_hours": payload.get("max_wall_h", payload.get("max_wall_hours")),
                "worker_gpus": payload.get("worker_gpus"),
                "enabled_families": payload.get("enabled_families"),
                "input_schema": schema}, None
    if schema not in (None, "trex.resolved-campaign") or not any(k in payload for k in ("campaign", "target", "run")):
        return None, f"{candidates[-1].name}: unsupported or empty resolved input schema {schema!r}"
    sections: dict[str, dict[str, Any]] = {}
    for section_name in ("campaign", "target", "run"):
        section = payload.get(section_name)
        if section is None:
            sections[section_name] = {}
        elif isinstance(section, dict):
            sections[section_name] = section
        else:
            return None, (
                f"{candidates[-1].name}: resolved input section "
                f"{section_name!r} must be a JSON object"
            )
    campaign = sections["campaign"]
    target = sections["target"]
    run = sections["run"]
    return {
        "name": campaign.get("name"),
        "target": target.get("name"),
        "target_id": target.get("target_id"),
        "source_sha256": campaign.get("source_sha256"),
        "max_wall_hours": run.get("max_wall_hours"),
        "worker_gpus": run.get("worker_gpus"),
        "enabled_families": run.get("enabled_families"),
    }, None


def _compact_evidence(evidence: EvidenceSummary | None) -> dict[str, Any] | None:
    if evidence is None:
        return None
    names = (
        "tick_id",
        "target_id",
        "state_label",
        "completed_children",
        "pending_children",
        "strict_count",
        "run_su_count",
        "elapsed_wall_h",
        "remaining_wall_h",
        "recorded_gpu_h_total",
        "worker_wall_gpu_count",
        "allocated_worker_gpu_h_total",
        "run_su_per_allocated_worker_gpu_h_total",
        "gpu_h_since_last_su",
        "foldseek_su_status",
        "foldseek_su_coverage",
    )
    return {
        name: getattr(evidence, name)
        for name in names
        if hasattr(evidence, name) and getattr(evidence, name) is not None
    }


def _method_table(evidence: EvidenceSummary | None) -> dict[str, Any]:
    """Route-ledger totals per root generator: its own launches, ProteinMPNN/SolubleMPNN redesigns
    of its backbones, and everything descended from its backbones (total). Owned SU sums to run SU."""
    from ..evidence.route_ledger import ledger_row
    ledger = getattr(evidence, "route_ledger", None)
    if not isinstance(ledger, dict) or not isinstance(ledger.get("routes"), dict):
        return {}
    table: dict[str, Any] = {}
    for rid in ledger["routes"]:
        row = ledger_row(ledger, rid) or {}
        family, root = row.get("family"), row.get("root_family")
        root = family if root is None else root if isinstance(root, str) else "mixed"
        parts = table.setdefault(root, {part: {"launches": 0, "gpu_h": 0.0, "evaluated": 0, "strict": 0, "su": 0}
                                        for part in ("own", "proteinmpnn_redesign", "solublempnn_redesign", "total")})
        for part in {"total", "own" if family == root else family} & set(parts):
            cell = parts[part]
            cell["launches"] += sum(n for state, n in (row.get("launches") or {}).items()
                                    if state != "closed_without_finals")
            cell["gpu_h"] += float(row.get("route_gpu_h") or 0.0)
            cell["evaluated"] += int(row.get("canonical_evaluation_admitted") or 0)
            cell["strict"] += int(row.get("strict_rows") or 0)
            cell["su"] += int(row.get("owned_su") or 0)
    return dict(sorted(table.items()))


def _llm_calls(archive: Archive) -> dict[str, Any]:
    from ..schemas import LLMCallRecord
    calls = list(archive.iter_records(LLMCallRecord))
    failed = [call for call in calls if call.fail_reason]
    last = None
    if failed:
        attempts = (failed[-1].provider_usage or {}).get("attempt_failures") or [{}]
        last = attempts[-1].get("rejected_public_text") or failed[-1].fail_reason
    # Failing since the last call that returned output (abstentions without a model call do not count).
    answered = [i for i, call in enumerate(calls) if not call.fail_reason and (call.tokens_out or 0) > 0]
    failing = [i for i, call in enumerate(calls) if call.fail_reason]
    return {"total": len(calls), "failed": len(failed), "last_failure": last,
            "latest_failed": bool(failing) and failing[-1] > max(answered, default=-1)}


def _target_detail(root: Path) -> dict[str, Any] | None:
    path = root.parent / "target_constraint.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return {"chains": data.get("chain_ids"), "hotspots": data.get("hotspots")} if isinstance(data, dict) else None


def _provenance_input_summary(root: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Recover a compact input view for provenance-only Slurm archives."""

    candidates = sorted(
        root.glob("run_provenance*.json"),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
    )
    if not candidates:
        return None, None
    path = candidates[-1]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{path.name}: invalid provenance input: {exc}"
    if not isinstance(payload, dict):
        return None, f"{path.name}: provenance input must be a JSON object"
    target = payload.get("target") if isinstance(payload.get("target"), dict) else {}
    controller = (
        payload.get("controller") if isinstance(payload.get("controller"), dict) else {}
    )
    runtime = payload.get("runtime") if isinstance(payload.get("runtime"), dict) else {}
    return {
        "name": runtime.get("slurm_job_name"),
        "target": target.get("name"),
        "target_id": target.get("target_id"),
        "source_sha256": None,
        "max_wall_hours": controller.get("max_wall_h"),
        "worker_gpus": controller.get("worker_gpus"),
        "enabled_families": controller.get("enabled_families"),
    }, None


def collect_campaign_status(archive_root: Path | str) -> CampaignStatus:
    """Collect status without creating or modifying the requested archive."""

    root = Path(archive_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"campaign archive does not exist: {root}")
    # The same run-or-archive resolution as ``trex report`` (RUN_DIR -> RUN_DIR/archive).
    from ..reporting.cli import archive_from_run
    root = archive_from_run(root, required=False)
    archive = Archive(root)
    record_counts = archive.summary()
    dispatch_records = tuple(archive.iter_records(DispatchRecord))
    dispatch_counts = Counter(record.status for record in dispatch_records)
    launch_counts = Counter(
        record.status for record in archive.iter_records(LaunchDecision)
    )
    result_counts = Counter(
        record.exit_status for record in archive.iter_records(ResultRecord)
    )
    evidence = archive.latest_evidence()
    campaign_input, campaign_input_warning = _latest_resolved_input(root)
    provenance_files = tuple(
        path.name for path in sorted(root.glob("run_provenance*.json"))
    )
    skipped_records = archive.read_skip_counts()
    warnings: list[str] = []
    if campaign_input_warning is not None:
        input_artifact_status = "invalid_campaign_resolved"
        warnings.append(campaign_input_warning)
    elif campaign_input is None:
        provenance_input, provenance_input_warning = _provenance_input_summary(root)
        if provenance_input_warning is not None:
            input_artifact_status = "invalid_provenance"
            warnings.append(provenance_input_warning)
        elif provenance_input is not None:
            input_artifact_status = "provenance_only"
            campaign_input = provenance_input
        else:
            input_artifact_status = "missing"
            warnings.append("no campaign_resolved*.json input artifact")
    else:
        input_artifact_status = "campaign_resolved"
    if campaign_input is None and provenance_files:
        provenance_input, provenance_warning = _provenance_input_summary(root)
        if provenance_input and provenance_input.get("target_id"):
            campaign_input = provenance_input
            input_artifact_status = "provenance_fallback"
        if provenance_warning:
            warnings.append(provenance_warning)
    checkpoint = None
    checkpoint_path = root / "controller_checkpoint.json"
    if checkpoint_path.exists():
        try:
            raw = json.loads(checkpoint_path.read_text())
            target_id = (campaign_input or {}).get("target_id") or getattr(evidence, "target_id", None)
            if (not isinstance(raw, dict) or document_schema(raw) != "trex.controller-checkpoint"
                    or (target_id and raw.get("target_id") != target_id)):
                raise ValueError("checkpoint schema or target mismatch")
            checkpoint = {key: raw.get(key) for key in
                          ("target_id", "tick_id", "elapsed_wall_h", "remaining_wall_h", "updated_at_unix")}
            checkpoint["age_seconds"] = max(0, time.time() - float(raw["updated_at_unix"]))
            checkpoint["scope"] = "runtime clock; scientific SU remains at latest_evidence cutoff"
        except (OSError, ValueError, TypeError, KeyError) as exc:
            warnings.append(f"invalid runtime checkpoint: {exc}")
    if not provenance_files:
        warnings.append("no run_provenance*.json reproducibility artifact")
    if skipped_records:
        warnings.append("one or more malformed/truncated archive records were skipped")
    from ..reporting.health import read_operational_health
    return CampaignStatus(
        archive_root=root,
        campaign_input=campaign_input,
        input_artifact_status=input_artifact_status,
        record_counts=record_counts,
        dispatch_counts=dict(sorted(dispatch_counts.items())),
        dispatch_outcome_counts=count_dispatch_outcomes(dispatch_records),
        launch_counts=dict(sorted(launch_counts.items())),
        result_counts=dict(sorted(result_counts.items())),
        latest_evidence=_compact_evidence(evidence),
        provenance_files=provenance_files,
        skipped_records=skipped_records,
        warnings=tuple(warnings),
        runtime_checkpoint=checkpoint,
        operational_health=read_operational_health(root),
        methods=_method_table(evidence),
        llm_calls=_llm_calls(archive),
        target=_target_detail(root),
    )

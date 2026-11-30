"""Read-only projection of verified existing results into candidate evidence cards."""

from __future__ import annotations
from ..evaluation_policy import record_policy

import json
from dataclasses import replace
from pathlib import Path

from .contracts import CandidateEvidenceCard, Observation, RiskTag, content_hash
from .metrics import METRICS
from .profiles import TaskBundle, digest


class ArtifactIntegrityError(ValueError):
    """Known corrupt evidence cannot be downgraded to merely missing evidence."""


def load_cards(path: Path | str) -> list[CandidateEvidenceCard]:
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, list):
        raise ValueError("Evidence cards must be a JSON array")
    try:
        cards = [CandidateEvidenceCard.from_dict(value) for value in raw]
        base = Path(path).resolve().parent
        return [replace(card, sources=tuple({**source, "artifact_path": str((base / source["artifact_path"]).resolve())}
                                            for source in card.sources), observations=tuple(
            replace(observation, artifact_path=str((base / observation.artifact_path).resolve()))
            if observation.artifact_path is not None and not Path(observation.artifact_path).is_absolute()
            else observation for observation in card.observations
        )) for card in cards]
    except (TypeError, KeyError) as exc:
        raise ValueError(f"Malformed candidate evidence: {exc}") from exc


def cards_from_archive(bundle: TaskBundle, archive_root: Path | str) -> tuple[list[CandidateEvidenceCard], dict]:
    from ..archive import Archive
    from ..methods.contracts import complex_identity
    from ..schemas import ActionCandidate, ResultRecord
    from ..success_criteria import STRICT_SUCCESS, is_near_miss, is_strict_success

    root = Path(archive_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Archive does not exist: {root}")
    archive = Archive(root)
    records = list(archive.iter_records(ResultRecord))
    actions = {action.candidate_id: action for action in archive.iter_records(ActionCandidate)}
    if archive.read_skip_counts():
        raise ValueError("Archive has unreadable result records; repair or inspect before selection")
    by_sequence, warnings, seen_results = {}, [], {}
    spent = 0.0
    for record in records:
        raw_record = json.dumps(record.__dict__, sort_keys=True)
        if record.result_id in seen_results:
            if seen_results[record.result_id] != raw_record:
                raise ValueError("Conflicting duplicate result ID in archive")
            continue
        seen_results[record.result_id] = raw_record
        from .contracts import finite_nonnegative
        spent += finite_nonnegative(record.gpu_h, "record.gpu_h")
        source = record.artifacts.get("pdb_path") or record.artifacts.get("cif_path")
        if record.exit_status != "ok" or not source:
            warnings.append({"result_id": record.result_id, "reason": "execution_failed_or_no_structure"})
            continue
        source = Path(source)
        if not source.is_absolute():
            source = root / source
        try:
            artifact_hash = digest(source.read_bytes())
            claimed_hash = record.artifacts.get("pdb_sha256")
            if claimed_hash and claimed_hash != artifact_hash:
                raise ArtifactIntegrityError(f"{record.result_id}: artifact hash mismatch: {source}")
            matches = []
            for name, state in bundle.states.items():
                if state.target_id != record.target_id or state.conditions:
                    continue
                if record.bins.get("task_state_id") not in (None, name):
                    continue
                try:
                    identity = complex_identity(source, state.target_sequence)
                    matches.append((name, identity["binder_sequence"]))
                except ValueError:
                    continue
            if len(matches) != 1:
                raise ValueError("No unambiguous, compatible full-target state")
            state_id, binder = matches[0]
            binder_hash = digest(binder)
            row = by_sequence.setdefault(binder_hash, {"sequence": binder, "observations": [],
                                                       "lineages": set(), "strict": [], "references": [], "sources": [], "risks": []})
            action = next((actions[parent] for parent in record.parent_ids if parent in actions), None)
            row["sources"].append({"result_id": record.result_id, "parent_ids": record.parent_ids,
                                   "method": record.method_family, "state_id": state_id,
                                   "config_sha256": content_hash(action.config_delta) if action else None,
                                   "config": action.config_delta if action else None,
                                   "artifact_path": str(source.resolve()), "artifact_sha256": artifact_hash,
                                   "origin": "archive_record_requires_origin_review"})
            cluster = record.bins.get("foldseek_bin") or record.bins.get("structure_bin")
            if cluster:
                row["risks"].append(RiskTag("structure", "cluster_" + digest(str(cluster)),
                                            ("result:" + record.result_id,), "observed"))
            lineage = record.bins.get("root_result_id") or record.bins.get("generation_launch_id")
            if lineage:
                row["lineages"].add("lineage_" + digest(str(lineage)))
            canonical = record.method_family == "structure_refilter" or record.method_family.startswith("complexa_")
            artifact_verified = record.artifacts.get("pdb_sha256") == artifact_hash
            report_path = record.artifacts.get("af2_report_path")
            if report_path:
                report_source = Path(report_path)
                if not report_source.is_absolute():
                    report_source = root / report_source
                report = json.loads(report_source.read_text())
                prediction_hash = report.get("prediction_sha256")
                if prediction_hash and prediction_hash != artifact_hash:
                    raise ArtifactIntegrityError(f"{record.result_id}: AF2 report artifact hash mismatch")
                artifact_verified = artifact_verified or (prediction_hash == artifact_hash
                    and report.get("scoring_protocol_sha256") == bundle.protocol_sha256)
            receipt_path = record.artifacts.get("af2_protocol_receipt")
            if not artifact_verified and receipt_path:
                receipt_source = Path(receipt_path)
                if not receipt_source.is_absolute():
                    receipt_source = root / receipt_source
                receipt = json.loads(receipt_source.read_text())
                artifact_verified = receipt.get("pdb_sha256") == artifact_hash
                if receipt.get("pdb_sha256") and not artifact_verified:
                    raise ArtifactIntegrityError(f"{record.result_id}: receipt artifact hash mismatch")
            if not (canonical and artifact_verified
                    and record.bins.get("scoring_protocol_status") == "verified"
                    and record.bins.get("scoring_protocol_id") == bundle.protocol_id
                    and record.bins.get("scoring_protocol_sha256") == bundle.protocol_sha256):
                warnings.append({"result_id": record.result_id, "reason": "metrics_not_verified_for_requested_protocol_or_artifact"})
                continue
            reference = "result:" + record.result_id
            observations = []
            complete_strict_axes = all(key in record.metrics for key in STRICT_SUCCESS)
            derived = {}
            if complete_strict_axes:
                derived = {
                    "af2.strict_success": float(is_strict_success(record.metrics, policy=record_policy(record))),
                    "af2.near_miss": float(is_near_miss(record.metrics, policy=record_policy(record))),
                }
            for metric in METRICS.values():
                value = derived.get(metric.name, record.metrics.get(metric.record_key))
                if value is None:
                    continue
                observations.append(Observation(
                    reference, binder_hash, state_id, bundle.states[state_id].sha256,
                    metric.name, bundle.protocol_id, bundle.protocol_sha256, "computed",
                    metric.validate(value), metric.unit,
                    str(source.resolve()), artifact_hash,
                ))
            row["observations"].extend(observations)
            row["references"].append(reference)
            if state_id == bundle.primary_state and all(key in record.metrics for key in STRICT_SUCCESS):
                row["strict"].append(is_strict_success(record.metrics, policy=record_policy(record)))
        except ArtifactIntegrityError:
            raise
        except (OSError, ValueError, KeyError) as exc:
            warnings.append({"result_id": record.result_id, "reason": str(exc)})
    cards = []
    for binder_hash, row in sorted(by_sequence.items()):
        risks = tuple(row["risks"])
        if row["references"]:
            risks += (RiskTag("prediction", "protocol_" + bundle.protocol_sha256,
                              tuple(sorted(set(row["references"]))), "observed"),)
        if row["lineages"]:
            risks += tuple(RiskTag("lineage", lineage,
                                   tuple("result:" + source["result_id"] for source in row["sources"]), "observed")
                           for lineage in sorted(row["lineages"]))
        cards.append(CandidateEvidenceCard(
            "seq_" + binder_hash, row["sequence"], binder_hash, tuple(row["observations"]),
            next(iter(row["lineages"])) if len(row["lineages"]) == 1 else None,
            risks, canonical_strict=any(row["strict"]) if row["strict"] else None,
            sources=tuple(row["sources"]),
        ))
    return cards, {"source_archive": str(root), "unique_result_records": len(seen_results),
                   "spent_gpu_hours": spent, "warnings": warnings,
                   "eligibility": "unknown_until_researcher_review"}

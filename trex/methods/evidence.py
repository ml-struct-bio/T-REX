"""Campaign-visible model diagnostics/critics; no qualification or automatic reward."""
from __future__ import annotations

import json
import hashlib
import math
import statistics
from collections import Counter, defaultdict

from ..structural_progress import progress
from ..execution.failure_evidence import compact_result_failure

FAMILIES = {"esmfold2_full", "esmfold2_fast", "protenix_v2"}


def _binder_hash(record):
    if record.bins.get("output_chain_identity") != "verified":
        return None
    try:
        mapping = json.loads(record.artifacts["output_chain_map"])
        return mapping["sequence_sha256"][mapping["binder_chain"]]
    except (ValueError, KeyError, TypeError):
        return None


def _evaluation_groups(records):
    """Single source for evaluator membership, result-ID deduplication and strata."""
    from ..backend_extensions import load_backend_adapters
    families = FAMILIES | {name for name, adapter in load_backend_adapters().items()
                           if adapter.evidence_kind == "independent_evaluation"}
    by_id = {r.result_id: r for r in records}
    groups = {}
    for record in by_id.values():
        if record.method_family not in families:
            continue
        # Preserve the controller's target-name-neutral prompt policy while
        # keeping different species/constructs in separate measurement strata.
        scope = hashlib.sha256((record.target_id + ":" + record.bins.get(
            "target_sequence_sha256", "legacy_unrecorded")).encode()).hexdigest()
        key = (record.method_family, record.bins.get("scoring_protocol_sha256", "unrecorded"),
               scope, record.bins.get("critic_usage", "legacy_diagnostic"))
        group = groups.setdefault(key, {"rows": [], "cost": 0., "failures": []})
        group["cost"] += max(0., record.gpu_h) if math.isfinite(record.gpu_h) else 0.
        if record.bins.get("accounting_only") == "1":
            continue
        if record.exit_status != "ok":
            group["failures"].append(record)
        else:
            group["rows"].append(record)
    return by_id, groups


def _excluded_unverified(record, sequence):
    return not sequence or record.bins.get("scoring_protocol_status") != "verified"


def evaluation_feedback(records):
    by_id, groups = _evaluation_groups(records)
    if not groups:
        return {}
    output = []
    for (family, protocol, target_scope, usage), group in sorted(groups.items()):
        measurements = defaultdict(lambda: defaultdict(list))
        sequences, paired, excluded = set(), 0, 0
        paired_candidates, measurement_candidates = [], []
        for record in group["rows"]:
            sequence = _binder_hash(record)
            if _excluded_unverified(record, sequence):
                excluded += 1
                continue
            sequences.add(sequence)
            values = {k: float(v) for k, v in record.metrics.items()
                      if k.startswith(family + "_") and isinstance(v, (int, float))
                      and not isinstance(v, bool) and math.isfinite(v)}
            for key, value in values.items():
                measurements[key][sequence].append(value)
            parent = next((by_id[p] for p in record.parent_ids[1:] if p in by_id), None)
            if values:
                measurement_candidates.append({
                    "evaluation_result_id": record.result_id,
                    "parent_result_id": parent.result_id if (parent is not None
                        and parent.target_id == record.target_id and _binder_hash(parent) == sequence) else None,
                    "binder_sequence_sha256": sequence,
                    "model_metrics": values,
                })
            if (values and parent is not None and _binder_hash(parent) == sequence
                    and parent.target_id == record.target_id and parent.exit_status == "ok"
                    and parent.bins.get("scoring_protocol_status") in {"verified", "complexa_inline_launch_pinned"}
                    and parent.bins.get("scoring_protocol_sha256")):
                canonical = progress({"bins": parent.bins, "metrics": parent.metrics})
                if canonical["status"] in {"strict", "valid_nonstrict"}:
                    paired += 1
                    paired_candidates.append({
                        "evaluation_result_id": record.result_id, "parent_result_id": parent.result_id,
                        "binder_sequence_sha256": sequence, "same_binder_sequence": True,
                        "canonical_metrics": {k: parent.metrics[k] for k in ("pLDDT", "iPAE", "binder_scRMSD")},
                        "canonical_strict": canonical["structural_strict_hit"],
                        "model_metrics": values,
                    })
        # Preserve paired and measurement selections; shared evaluations have one stored row.
        selected_examples = {}
        for example in [*paired_candidates[-3:], *measurement_candidates[-3:]]:
            selected_examples.setdefault(example["evaluation_result_id"], {}).update(example)
        failures = []
        for record in group["failures"][-2:]:
            failures.append({"result_id": record.result_id, **compact_result_failure(record)})
        output.append({
            "family": family, "protocol_sha256": protocol, "target_scope_sha256": target_scope,
            "critic_usage": usage,
            "completed_evaluations": len(group["rows"]), "verified_sequence_count": len(sequences),
            "excluded_unverified": excluded,
            "recorded_gpu_h": group["cost"], "paired_evaluation_count": paired,
            "metrics": {key: {"median_of_sequence_medians": statistics.median(
                                statistics.median(v) for v in per_sequence.values()),
                             "contributing_sequence_count": len(per_sequence)}
                        for key, per_sequence in measurements.items()},
            "examples": list(selected_examples.values()),
            "failures": {"by_category": dict(Counter(
                r.bins.get("failure_category") or "unresolved" for r in group["failures"])),
                "examples": failures},
        })
    # Store every computed group; the shared lookup boundary controls delivery size.
    visible_refs = {row[key] for group in output for row in group["examples"]
                    for key in ("evaluation_result_id", "parent_result_id") if row[key]}
    visible_refs.update(row["result_id"] for group in output for row in group["failures"]["examples"])
    return {"protocols": output,
            "evidence_refs": sorted(visible_refs)}


def bind_failure_refs(feedback, entries):
    """Bind selected failure facts to exact raw snapshot rows before freezing evidence."""
    from copy import deepcopy
    from ..identity import RecordRef, digest
    from ..schemas import ResultRecord
    output = deepcopy(feedback)
    sources = {ref.local_id: (ref, row) for ref, row in entries if ref.kind == "result"}
    for group in output.get("protocols", []):
        for example in group["failures"]["examples"]:
            named = example.get("ref")
            rid = RecordRef.from_json(named).local_id if named is not None else example["result_id"]
            if rid not in sources:
                raise ValueError("Independent failure source absent from the bound snapshot")
            ref, row = sources[rid]
            if named is not None and RecordRef.from_json(named) != ref:
                raise ValueError("Independent failure source revision mismatch")
            raw = ResultRecord(**row)
            if digest(row) != ref.row_sha256:
                raise ValueError("Independent failure source hash mismatch")
            facts = compact_result_failure(raw)
            if digest({key: example.get(key) for key in facts}) != digest(facts):
                raise ValueError("Independent failure facts differ from their raw source")
            example.pop("result_id", None)
            example["ref"] = ref.to_dict()
    return output

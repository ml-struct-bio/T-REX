"""Machine-readable layout and join guidance for T-REX archives."""

from __future__ import annotations

from dataclasses import MISSING, fields
from typing import Any

from .archive import RECORD_FILES
from .schemas import (EvidenceSummary, CandidateDecision, SupervisorDecision,
                      HypothesisCard, AliasedHypothesisCard,
                      DispatchRecord, WorkerProcessIdentity)


_PRIMARY_KEYS: dict[str, tuple[str, ...]] = {
    "task_events.jsonl": ("event_id",),
    "result_records.jsonl": ("result_id",),
    "evidence_summaries.jsonl": ("tick_id",),
    "metric_calibrations.jsonl": ("metric", "source", "backend", "model_digest"),
    "runtime_buckets.jsonl": ("bucket_id",),
    "target_constraints.jsonl": ("target_id",),
    "hypothesis_cards.jsonl": ("hypothesis_id",),
    "action_candidates.jsonl": ("candidate_id",),
    "supervisor_decisions.jsonl": ("tick_id",),
    "llm_call_records.jsonl": ("call_id",),
    "launch_decisions.jsonl": ("launch_id",),
    "dispatch_records.jsonl": ("dispatch_id",),
    "route_records.jsonl": ("route_id",),
    "panel_selections.jsonl": ("panel_id",),
}

_JOIN_KEYS: dict[str, tuple[str, ...]] = {
    "task_events.jsonl": ("bundle_sha256",),
    "result_records.jsonl": ("target_id", "tick_id", "parent_ids"),
    "evidence_summaries.jsonl": ("target_id", "tick_id"),
    "target_constraints.jsonl": ("target_id",),
    "hypothesis_cards.jsonl": ("hypothesis_id", "tick_created"),
    "action_candidates.jsonl": (
        "candidate_id",
        "hypothesis_refs",
        "parent_result_id",
        "intent_contract.primary_comparison_ref",
    ),
    "supervisor_decisions.jsonl": ("tick_id",),
    "llm_call_records.jsonl": ("tick_id", "role"),
    "launch_decisions.jsonl": ("tick_id", "candidate_id", "launch_id"),
    "dispatch_records.jsonl": (
        "tick_id",
        "candidate_id",
        "launch_id",
        "parent_result_id",
    ),
    "panel_selections.jsonl": ("selected_ids",),
}

_STREAM_DESCRIPTIONS = {
    "task_events.jsonl": "Content-addressed task evidence, portfolio snapshots, and decision review; no SU credit.",
    "result_records.jsonl": "Backend outcomes, canonical metrics, lineage, and artifacts.",
    "evidence_summaries.jsonl": "Per-tick aggregate scientific and execution evidence.",
    "metric_calibrations.jsonl": "Metric calibration contracts and thresholds.",
    "runtime_buckets.jsonl": "Immutable runtime and dependency digest groups.",
    "target_constraints.jsonl": "Target identity, geometry, and design constraints.",
    "hypothesis_cards.jsonl": "Evidence-cited proposals inheriting the campaign target/profile; optional alias provenance preserves exact source references.",
    "action_candidates.jsonl": "Validated candidate actions proposed for selection.",
    "supervisor_decisions.jsonl": "Per-tick Supervisor candidate ranking, rationale and selector audit.",
    "llm_call_records.jsonl": "Bounded LLM call provenance and health metadata.",
    "launch_decisions.jsonl": "Selector launch intent or rejection records.",
    "dispatch_records.jsonl": "Worker start, temporary dispatch deferral, dispatch failure or output-collection failure events.",
    "route_records.jsonl": "Multi-stage conversion route outcomes and credit.",
    "panel_selections.jsonl": "Immutable selected-result panels and audits.",
}


_RELATIONSHIPS = (
    ("result_records.jsonl", "target_id", "target_constraints.jsonl", "target_id"),
    (
        "result_records.jsonl",
        "parent_ids",
        "action_candidates.jsonl",
        "candidate_id",
    ),
    ("result_records.jsonl", "parent_ids", "result_records.jsonl", "result_id"),
    ("result_records.jsonl", "tick_id", "evidence_summaries.jsonl", "tick_id"),
    (
        "action_candidates.jsonl",
        "hypothesis_refs",
        "hypothesis_cards.jsonl",
        "hypothesis_id",
    ),
    (
        "action_candidates.jsonl",
        "parent_result_id",
        "result_records.jsonl",
        "result_id",
    ),
    ("action_candidates.jsonl", "intent_contract.primary_comparison_ref.local_id", "result_records.jsonl", "result_id"),
    ("supervisor_decisions.jsonl", "tick_id", "evidence_summaries.jsonl", "tick_id"),
    ("llm_call_records.jsonl", "tick_id", "evidence_summaries.jsonl", "tick_id"),
    ("launch_decisions.jsonl", "tick_id", "evidence_summaries.jsonl", "tick_id"),
    (
        "launch_decisions.jsonl",
        "candidate_id",
        "action_candidates.jsonl",
        "candidate_id",
    ),
    ("dispatch_records.jsonl", "tick_id", "evidence_summaries.jsonl", "tick_id"),
    (
        "dispatch_records.jsonl",
        "candidate_id",
        "action_candidates.jsonl",
        "candidate_id",
    ),
    ("dispatch_records.jsonl", "launch_id", "launch_decisions.jsonl", "launch_id"),
    ("dispatch_records.jsonl", "parent_result_id", "result_records.jsonl", "result_id"),
    ("panel_selections.jsonl", "selected_ids", "result_records.jsonl", "result_id"),
)


def archive_layout() -> dict[str, Any]:
    """Describe canonical stream fields, nested records and exact join ownership."""

    def record_fields(record_type):
        return [
            {"name": item.name, "type": str(item.type),
             "required": item.default is MISSING and item.default_factory is MISSING}
            for item in fields(record_type)
        ]

    streams = []
    for record_type, file_name in RECORD_FILES.items():
        row = {
            "file_name": file_name,
            "record_type": record_type.__name__,
            "description": _STREAM_DESCRIPTIONS[file_name],
            "primary_key": list(_PRIMARY_KEYS.get(file_name, ())),
            "join_keys": list(_JOIN_KEYS.get(file_name, ())),
            "fields": record_fields(record_type),
        }
        if record_type is DispatchRecord:
            row["nested_records"] = {"worker_process": {
                "fields": record_fields(WorkerProcessIdentity),
                "serialization": "four observed facts; PGID derives from PID for isolated launches; partial and null observations remain explicit"}}
        elif record_type is SupervisorDecision:
            row["nested_records"] = {"candidate_decisions": {
                "fields": record_fields(CandidateDecision)}}
        elif record_type is HypothesisCard:
            row["alias_fields"] = record_fields(AliasedHypothesisCard)
        streams.append(row)
    return {
        "format": "JSON Lines; one object per line; append-only",
        "key_semantics": (
            "primary_key is the logical record identifier; list-valued join fields "
            "must be exploded before a tabular join. Relationships describe valid links, "
            "not mandatory foreign-key constraints. ActionCandidate.hypothesis_refs bind "
            "archive_id, kind, local_id and row_sha256 to each exact source revision. "
            "Candidate comparisons are owned by intent_contract.primary_comparison_ref; "
            "local-ID joins require matching archive scope and retain the exact row hash. "
            "Proposal evidence belongs to the exact source HypothesisCard. Supervisor "
            "review, system selection and actual dispatch are separate records. "
            "LaunchDecision.tick_id names the selection round; DispatchRecord.tick_id "
            "names the actual dispatch round. ResultRecord.tick_id retains its "
            "originating dispatch round (or null when unknown); EvidenceSummary.tick_id "
            "names the observation/decision round of that summary. Equal result/summary "
            "tick IDs identify dispatch-round context, not the first observation of a result. "
            "A tick ID is neither a unique execution identity nor a duration."
        ),
        "lineage_semantics": (
            "ResultRecord.parent_ids is polymorphic: the spawning candidate_id is "
            "normally first and an optional concrete parent result_id is normally second. "
            "Classify exploded values by their candidate or result stream; do not rename "
            "every token to parent_result_id."
        ),
        "streams": streams,
        "relationships": [
            {"source_stream": source_stream, "source_field": source_field,
             "target_stream": target_stream, "target_field": target_field,
             **({"join_condition": "Match archive_id to the target archive and retain row_sha256; never join a foreign local ID."}
                if source_stream == "action_candidates.jsonl" and source_field == "intent_contract.primary_comparison_ref.local_id" else {})}
            for source_stream, source_field, target_stream, target_field in _RELATIONSHIPS
        ],
    }

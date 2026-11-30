"""Native final/attempt ledger for generator outputs.

One launch → one ``trex.native-final-ledger.v1`` document, rebuilt from the native
output directory on every parse (deterministic, no wall-clock fields) and written
atomically next to the native outputs as ``trex_native_ledger.json``.

Separate states, never merged into one label:

* ``native_stage`` / ``native_outcome`` – what the native tool did (accepted,
  rejected, passed, terminated:<stage>, unfinished, prefilter_failed …).
* ``is_final`` – a complete final complex (accepted *and* rejected finals count);
  stage-1 trajectories, prefilter failures and checkpoints are attempts only.
* ``eligibility`` – eligible | not_eligible | review_required for entering the
  canonical pool (structure present, chain/sequence/target mapping verified).
  ``not_eligible`` is not an L failure and not a virtual SU0 sample.
* ``failed_filters.status`` – ``native`` (tool recorded per-design reasons),
  ``derived`` (recomputed from this row's values with the exact, hash-bound
  native filter settings), ``derived_incomplete`` (some thresholded filters were
  not evaluable from the row), ``unknown`` (no per-design reason and no bound
  settings) or ``not_applicable``.
* ``failure_margins`` – one item per failed filter in that filter's own unit;
  margins of different units are never summed.

Finals are deduplicated by molecule + pose + protocol; every merged source stays
in ``provenance`` (accepted/refolded/ranked copies).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

LEDGER_SCHEMA = "trex.native-final-ledger.v1"
LEDGER_FILENAME = "trex_native_ledger.json"

ELIGIBILITY = frozenset({"eligible", "not_eligible", "review_required"})
FAILED_FILTER_STATUS = frozenset({"native", "derived", "derived_incomplete", "unknown", "not_applicable"})

# Emission ordinal provenance (``native_final_emission_order_v1``).
CONTENT_HASH_FALLBACK = "unavailable_content_hash_fallback"


def stable_id(*parts: Any) -> str:
    blob = json.dumps(list(parts), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False, default=str).encode()).hexdigest()


def finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


# ---------------------------------------------------------------------------
# Filters: derived reasons and per-filter margins.
# ---------------------------------------------------------------------------

def filter_threshold(rule: Mapping[str, Any]) -> float | None:
    """Numeric threshold of one native filter rule; None/∞/non-numeric → None."""
    raw = rule.get("threshold") if isinstance(rule, Mapping) else None
    if isinstance(raw, str) and raw.strip().lower() in {"infinity", "inf", "-infinity", "-inf", "nan"}:
        return None
    return finite(raw)


def failure_margin(name: str, value: float | None, rule: Mapping[str, Any], unit: str) -> dict:
    """Per-filter margin in the filter's own unit (positive = amount failing)."""
    threshold = filter_threshold(rule)
    higher = bool(rule.get("higher"))
    item = {"filter": name, "value": value, "threshold": threshold, "unit": unit,
            "direction": "min_threshold_higher_is_better" if higher else "max_threshold_lower_is_better"}
    if value is None or threshold is None:
        item["margin"] = None
        item["margin_status"] = "not_computable"
    else:
        item["margin"] = (threshold - value) if higher else (value - threshold)
        item["margin_status"] = "computed"
    return item


def evaluate_filters(values: Mapping[str, Any], filters: Mapping[str, Mapping[str, Any]],
                     unit_of) -> tuple[list[str], list[dict], list[str]]:
    """Recompute native threshold checks: (failed, margins, not_evaluable).

    Semantics follow BindCraft ``check_filters``: a filter without a numeric
    threshold or without a value is skipped; ``higher`` fails when value <
    threshold, otherwise when value > threshold. Missing thresholded values are
    reported as ``not_evaluable`` instead of being treated as passes.
    """
    failed, margins, not_evaluable = [], [], []
    for name in sorted(filters):
        rule = filters[name]
        if not isinstance(rule, Mapping) or "threshold" not in rule:
            continue
        threshold = filter_threshold(rule)
        if threshold is None:
            continue
        value = finite(values.get(name))
        if value is None:
            not_evaluable.append(name)
            continue
        fails = value < threshold if rule.get("higher") else value > threshold
        if fails:
            failed.append(name)
            margins.append(failure_margin(name, value, rule, unit_of(name)))
    return failed, margins, not_evaluable


# ---------------------------------------------------------------------------
# Entries.
# ---------------------------------------------------------------------------

def make_entry(*, family: str, native_stage: str, native_outcome: str, design: str,
               is_final: bool, eligibility: str, eligibility_reason: str = "",
               failed_filters: Mapping[str, Any] | None = None,
               failure_margins: Iterable[Mapping[str, Any]] = (),
               sequence: str | None = None, molecule: str | None = None,
               pose_sha256: str | None = None, protocol_key: str | None = None,
               emission_ordinal: int | None = None,
               emission_source: str = CONTENT_HASH_FALLBACK,
               provenance: Iterable[Mapping[str, Any]] = (),
               extra: Mapping[str, Any] | None = None) -> dict:
    if eligibility not in ELIGIBILITY:
        raise ValueError(f"Unknown eligibility {eligibility!r}")
    ff = dict(failed_filters or {"status": "unknown", "names": None,
                                 "basis": "no per-design native reason recorded"})
    if ff.get("status") not in FAILED_FILTER_STATUS:
        raise ValueError(f"Unknown failed_filters status {ff.get('status')!r}")
    if eligibility != "eligible" and not eligibility_reason:
        raise ValueError("Non-eligible ledger entries need an explicit reason")
    entry = {
        # Stable across reparses: later provenance (e.g. ranked copies) never renames an entry.
        "entry_id": stable_id(family, native_stage, design, (list(provenance) or [{}])[0].get("path")),
        "family": family, "native_stage": native_stage, "native_outcome": native_outcome,
        "design": design, "is_final": bool(is_final),
        "eligibility": eligibility, "eligibility_reason": eligibility_reason or None,
        "failed_filters": ff, "failure_margins": [dict(m) for m in failure_margins],
        "binder_sequence": sequence, "binder_length": len(sequence) if sequence else None,
        "molecule_key": molecule, "pose_sha256": pose_sha256, "protocol_key": protocol_key,
        "emission": {"ordinal": emission_ordinal,
                     "source": emission_source if emission_ordinal is not None else CONTENT_HASH_FALLBACK},
        "provenance": [dict(p) for p in provenance],
        "result_id": None,
    }
    if extra:
        overlap = set(extra) & set(entry)
        if overlap:
            raise ValueError(f"Ledger extras overwrite protected fields: {sorted(overlap)}")
        entry.update(extra)
    return entry


def resolve_duplicates(entries: list[dict], *, stage_rank: Mapping[str, int] | None = None) -> list[dict]:
    """Merge finals with identical molecule + pose + protocol; keep all provenance.

    The primary is the earliest native emission (then stage rank, then entry id).
    Its ``stage_outcomes`` lists every merged stage outcome; ``native_outcome``
    becomes the outcome of the latest stage (e.g. refolded:passed → ranked:accepted).
    Entries without a complete key (missing molecule/pose/protocol) are never merged.
    """
    rank = dict(stage_rank or {})
    groups: dict[tuple, list[dict]] = {}
    out: list[dict] = []
    for entry in entries:
        key = (entry.get("molecule_key"), entry.get("pose_sha256"), entry.get("protocol_key"))
        if not entry.get("is_final") or entry.get("eligibility") == "not_eligible" or not all(key):
            out.append(entry)
            continue
        groups.setdefault(key, []).append(entry)
    for members in groups.values():
        def order(e):
            ordinal = e["emission"]["ordinal"]
            return (ordinal is None, ordinal if ordinal is not None else 0,
                    rank.get(e["native_stage"], 99), e["entry_id"])
        members = sorted(members, key=order)
        primary = dict(members[0])
        if len(members) > 1:
            latest = max(members, key=lambda e: (rank.get(e["native_stage"], -1), e["entry_id"]))
            primary["stage_outcomes"] = {e["native_stage"]: e["native_outcome"] for e in members}
            primary["native_outcome"] = latest["native_outcome"]
            primary["provenance"] = [p for e in members for p in e["provenance"]]
            primary["merged_entry_ids"] = [e["entry_id"] for e in members[1:]]
            primary["duplicate_resolution"] = "molecule+pose+protocol"
        out.append(primary)
    return out


# ---------------------------------------------------------------------------
# Summary and zero-final diagnosis.
# ---------------------------------------------------------------------------

def summarize(entries: list[dict], *, native_counters: Mapping[str, Any] | None = None,
              unaccounted: Iterable[str] = (), launch_error: str | None = None) -> dict:
    finals = [e for e in entries if e["is_final"]]
    attempts = [e for e in entries if not e["is_final"]]
    trajectories = [e for e in attempts if e["native_stage"] == "trajectory"]
    terminated = Counter(e["native_outcome"].split(":", 1)[1] for e in trajectories
                         if e["native_outcome"].startswith("terminated:"))
    prefilter = [e for e in attempts if e["native_outcome"] == "prefilter_failed"]
    unaccounted = sorted(set(unaccounted))
    summary = {
        "finals": {"total": len(finals),
                   "by_outcome": dict(sorted(Counter(e["native_outcome"] for e in finals).items())),
                   "by_eligibility": dict(sorted(Counter(e["eligibility"] for e in finals).items())),
                   "not_eligible_reasons": dict(sorted(Counter(
                       e["eligibility_reason"].split(":", 1)[0] for e in finals
                       if e["eligibility"] == "not_eligible").items())),
                   "emitted_records": sum(1 for e in finals if e.get("result_id"))},
        "trajectories": {"observed": len(trajectories),
                         "completed": sum(1 for e in trajectories if e["native_outcome"] == "completed"),
                         "terminated": dict(sorted(terminated.items())),
                         "unfinished": sum(1 for e in trajectories if e["native_outcome"] == "unfinished")},
        "sequence_candidates_prefilter_failed": len(prefilter),
        "native_counters": dict(native_counters or {}),
        "unaccounted_native_artifacts": unaccounted,
        "launch_error": launch_error,
    }
    summary["diagnosis"] = diagnose(summary)
    return summary


def diagnose(summary: Mapping[str, Any]) -> dict:
    """Explain a launch's final count without inventing a root cause.

    Labels are about where native work stopped; they are not binding evidence.
    """
    finals = summary["finals"]
    trajectories = summary["trajectories"]
    reasons = []
    if summary.get("launch_error"):
        reasons.append("launch_level_parse_error")
    if summary["unaccounted_native_artifacts"]:
        reasons.append("parser_omission_suspected")
    if finals["total"]:
        eligible = finals["by_eligibility"].get("eligible", 0) + finals["by_eligibility"].get("review_required", 0)
        classification = ("finals_present" if eligible else "finals_present_none_eligible")
    else:
        if trajectories["unfinished"]:
            reasons.append("trajectory_unfinished_at_worker_stop")
        if trajectories["terminated"]:
            reasons.append("native_trajectory_termination")
        if summary["sequence_candidates_prefilter_failed"]:
            reasons.append("native_sequence_prefilter_rejection")
        rejected_counter = (summary.get("native_counters") or {}).get("candidates_rejected")
        if rejected_counter:
            reasons.append("native_candidate_filter_rejection_without_saved_structure")
        if not trajectories["observed"] and not summary["sequence_candidates_prefilter_failed"]:
            reasons.append("no_native_trajectory_observed")
        if summary["unaccounted_native_artifacts"]:
            classification = "parser_omission_suspected"
        elif summary.get("launch_error"):
            classification = "launch_level_parse_error"
        elif not reasons:
            classification = "zero_finals_unexplained"
        elif trajectories["unfinished"] and len([r for r in reasons if r != "trajectory_unfinished_at_worker_stop"]) == 0:
            classification = "zero_finals_unfinished_only"
        elif trajectories["unfinished"]:
            classification = "zero_finals_native_rejection_and_unfinished"
        elif "no_native_trajectory_observed" in reasons:
            classification = "zero_finals_no_native_activity"
        else:
            classification = "zero_finals_native_rejection"
    return {"classification": classification, "reasons": reasons,
            "interpretation": "execution/native-filter accounting only; not binding or nonbinding evidence"}


def build_ledger(*, family: str, backend_revision: str | None, entries: list[dict],
                 launch: Mapping[str, Any], filter_settings: Mapping[str, Any] | None,
                 autotune: Mapping[str, Any] | None, native_counters: Mapping[str, Any] | None = None,
                 unaccounted: Iterable[str] = (), launch_error: str | None = None) -> dict:
    ordered = sorted(entries, key=lambda e: (not e["is_final"],
                                             e["emission"]["ordinal"] is None,
                                             e["emission"]["ordinal"] if e["emission"]["ordinal"] is not None else 0,
                                             e["native_stage"], e["entry_id"]))
    return {"schema": LEDGER_SCHEMA, "family": family, "backend_revision": backend_revision,
            "launch": dict(launch), "filter_settings": dict(filter_settings or {"status": "unknown"}),
            "autotune": dict(autotune or {"status": "unknown"}), "entries": ordered,
            "summary": summarize(ordered, native_counters=native_counters,
                                 unaccounted=unaccounted, launch_error=launch_error)}


def write_ledger(directory: Path, ledger: Mapping[str, Any]) -> Path:
    """Atomic rewrite; the ledger is derived from native files and may grow."""
    directory = Path(directory)
    path = directory / LEDGER_FILENAME
    payload = json.dumps(ledger, indent=1, sort_keys=True, allow_nan=False, default=str) + "\n"
    if path.is_file() and path.read_text() == payload:
        return path
    with tempfile.NamedTemporaryFile("w", dir=directory, prefix=".trex_native_ledger.",
                                     suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def read_ledger(directory: Path) -> dict | None:
    path = Path(directory) / LEDGER_FILENAME
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) and value.get("schema") == LEDGER_SCHEMA else None


def ledger_bins(ledger: Mapping[str, Any]) -> dict[str, str]:
    """Compact launch-level bins (strings) for a synthetic/summary record."""
    summary = ledger.get("summary") or {}
    diagnosis = summary.get("diagnosis") or {}
    finals = summary.get("finals") or {}
    trajectories = summary.get("trajectories") or {}
    return {
        "native_ledger_schema": str(ledger.get("schema")),
        "native_ledger_classification": str(diagnosis.get("classification")),
        "native_ledger_reasons": ",".join(diagnosis.get("reasons") or []),
        "native_ledger_finals": json.dumps({"total": finals.get("total"),
                                            "by_eligibility": finals.get("by_eligibility")},
                                           sort_keys=True, separators=(",", ":")),
        "native_ledger_trajectories": json.dumps(trajectories, sort_keys=True, separators=(",", ":")),
    }


def main(argv: list[str] | None = None) -> int:
    """Read-only diagnosis of a native output directory (never writes there)."""
    import argparse
    parser = argparse.ArgumentParser(description="Native final/attempt ledger (read-only)")
    parser.add_argument("family", choices=["bindcraft2"])
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args(argv)
    from ..methods.catalog import import_plugin
    ledger = import_plugin("trex_bindcraft2.parser").build_ledger(args.output_dir)
    print(json.dumps(ledger["summary"] if args.summary_only else ledger, indent=1, sort_keys=True,
                     default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

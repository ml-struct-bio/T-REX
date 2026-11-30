"""Bounded, source-matched diagnostic progress; never a substitute for SU.

Only structural confidence/consistency axes participate in allocation. pH,
species, affinity proxies and developability belong to candidate assessment.
"""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict

# Deliberately small: correlated confidence axes cannot accumulate independent
# rewards. Existing native quality margins set a provisional minimum effect;
# this is an exploration heuristic, not an experimentally calibrated endpoint.
AXES = frozenset({"binder_pLDDT_avg", "ipTM", "avg_ipsae", "min_ipae"})
MIN_TRIALS = 3
MAX_CREDIT = 0.5


def _identity(record):
    """A verified sequence and protocol are required for automatic credit."""
    if record.bins.get("output_chain_identity") != "verified":
        return None
    try:
        mapping = json.loads(record.artifacts.get("output_chain_map", "{}"))
        sequence = mapping["sequence_sha256"][mapping["binder_chain"]]
    except (ValueError, KeyError, TypeError):
        return None
    protocol = record.bins.get("scoring_protocol_sha256")
    if not protocol or record.bins.get("scoring_protocol_status") != "verified":
        return None
    if not record.bins.get("generation_launch_id") or record.exit_status != "ok":
        return None
    return (record.target_id, record.method_family, record.bins.get("observation_profile") or "",
            protocol), str(record.bins["generation_launch_id"]), sequence


def progress_summary(records, recent_ids, definitions, get_value):
    """Compare disjoint trial medians within an exact scientific route.

    A launch straddling the window is excluded. Repeated sequences, including
    repeated evaluations, cannot manufacture new trials. Signed regressions
    block credit in that source stratum. Source changes start a fresh comparison.
    """
    strata = defaultdict(list)
    invalid = 0
    seen_results = set()
    for record in records:
        if record.result_id in seen_results:
            continue
        seen_results.add(record.result_id)
        identity = _identity(record)
        if identity is None:
            invalid += 1
            continue
        source, trial, sequence = identity
        strata[source].append((record, trial, sequence, record.result_id in recent_ids))
    summaries = []
    credited_refs = set()
    for source, rows in sorted(strata.items()):
        phases = defaultdict(set)
        for _, trial, _, recent in rows:
            phases[trial].add(recent)
        clean = [row for row in rows if len(phases[row[1]]) == 1]
        # One sequence is one observation, even across different launches.
        unique = {}
        for row in clean:
            unique.setdefault(row[2], row)
        clean = list(unique.values())
        source_axes = []
        regressed = False
        for axis in sorted(AXES & definitions.keys()):
            _, quality, direction, margin = definitions[axis]
            if not margin or margin <= 0:
                continue
            trials = {False: defaultdict(list), True: defaultdict(list)}
            refs = []
            for record, trial, _, recent in clean:
                value = get_value(record, axis)
                if value is None or not math.isfinite(value):
                    continue
                trials[recent][trial].append(float(value))
                refs.append(record.result_id)
            prior = [statistics.median(v) for v in trials[False].values()]
            recent = [statistics.median(v) for v in trials[True].values()]
            row = {"axis": axis, "prior_trials": len(prior), "recent_trials": len(recent),
                   "prior_median": statistics.median(prior) if prior else None,
                   "recent_median": statistics.median(recent) if recent else None,
                   "quality_threshold": quality, "credit": 0.0,
                   "status": "insufficient_evidence", "evidence_refs": sorted(set(refs))}
            if len(prior) >= MIN_TRIALS and len(recent) >= MIN_TRIALS:
                before, after = row["prior_median"], row["recent_median"]
                delta = (after-before) * (1 if direction == "increase" else -1)
                mad = max(statistics.median(abs(x-before) for x in prior),
                          statistics.median(abs(x-after) for x in recent))
                threshold = max(float(margin), 2.0 * mad)
                row.update(signed_delta=delta, minimum_effect=threshold,
                           status="unchanged")
                if delta < -threshold:
                    row["status"] = "regressed"
                    regressed = True
                elif delta > threshold:
                    row["status"] = "improved"
                    row["credit"] = min(MAX_CREDIT, MAX_CREDIT * (delta-threshold)/threshold)
            source_axes.append(row)
        credit = 0.0 if regressed else max((x["credit"] for x in source_axes), default=0.0)
        if credit:
            credited_refs.update(ref for x in source_axes if x["credit"] for ref in x["evidence_refs"])
        summaries.append({"source": list(source), "axes": source_axes,
                          "regression_guard": regressed, "credit": credit})
    credit = max((x["credit"] for x in summaries), default=0.0)
    return {"policy": "bounded_structural_progress_v1", "credit": credit,
            "credit_cap": MAX_CREDIT, "minimum_trials_per_period": MIN_TRIALS,
            "strata": summaries, "excluded_unverified_records": invalid,
            "evidence_refs": sorted(credited_refs),
            "interpretation": "bounded_rescue_evidence_not_SU_or_affinity"}


def as_legacy_signal(summary):
    axes = [f'{x["axis"]}:progress={x.get("signed_delta", 0):.4g}:'
            f'n_trials={x["prior_trials"]}/{x["recent_trials"]}'
            for s in summary["strata"] for x in s["axes"] if x["status"] == "improved"]
    n = max((min(x["prior_trials"], x["recent_trials"])
             for s in summary["strata"] for x in s["axes"]), default=0)
    return summary["credit"], axes[:3], n

def compact_progress(summary):
    """Bound LLM payload size; full record-level diagnostics remain in the archive."""
    if not summary:
        return {}
    output = {k: summary[k] for k in (
        "policy", "credit", "credit_cap", "minimum_trials_per_period",
        "excluded_unverified_records", "interpretation") if k in summary}
    strata = sorted(summary.get("strata", []), key=lambda s: -s.get("credit", 0))
    output["source_strata_total"] = len(strata)
    output["strata"] = [
        {"source": s["source"], "credit": s["credit"], "regression_guard": s["regression_guard"],
         "axes": [{k: v for k, v in row.items() if k != "evidence_refs"}
                  for row in s["axes"][:4]]}
        for s in strata[:3]]
    return output

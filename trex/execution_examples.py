"""Snapshot-bound execution examples; presentation, never admission or filtering."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from math import isfinite

from .execution_example_config import execution_example_counts
from .identity import RecordRef, digest
from .schemas import ResultRecord, to_jsonable
from .evidence.attribution import _su_key, is_canonical_su_record, resolve_generating_record
from .execution.failure_evidence import failure_summary, recorded_launch_configuration

SEMANTICS = (
    "Examples are observed physical executions, not independent designs or quotas. "
    "Recent uses first archived native result; failure/SU use latest matching observation. "
    "The category union is deduplicated by family and worker launch key. Missing keys stay "
    "separate source records, not inferred executions. Output records, canonical strict records "
    "and newly owned SU are distinct. With classification_unavailable_records > 0, strict/SU "
    "counts cover verified rows only; zero does not establish absence of strict/SU output. "
    "SU ownership uses the current classified pool; unavailable "
    "owners never transfer credit to a visible duplicate. Costs are recorded result increments, "
    "not allocation/idle cost or campaign SU/GPU-h. Configuration is recorded launch overrides "
    "and profile defaults, not a reconstruction of unrecorded upstream settings."
)


def _matches(result, row):
    from .output_identity import MAP_KEY, STATUS_KEY
    classified = to_jsonable(result)
    derived = {MAP_KEY, "binder_chain", "binder_chain_id", "target_chains"} if (
        result.bins.get(STATUS_KEY) in {"verified", "unresolved"}) else set()

    def stable(value):
        return {
            **{k: v for k, v in value.items() if k not in {"bins", "artifacts"}},
            "artifacts": {k: v for k, v in (value.get("artifacts") or {}).items() if k not in derived},
            "execution_identity": {k: (value.get("bins") or {}).get(k) for k in (
                "worker_launch_key", "effective_launch_config", "refilter_source", "refilter_role",
                "canonical_primary", "canonical_evaluation_class", "evaluation_status", "observation_profile", "evaluation_policy")},
        }
    return digest(stable(classified)) == digest(stable(row))


def _key(record):
    launch = (record.bins or {}).get("worker_launch_key")
    return (record.method_family, "launch" if launch else "record", launch or record.result_id)


def _output(record):
    diagnostic = {"worker_log", "failure_log_tail_sha256", "launch_configuration", "worker_receipt"}
    return (record.exit_status == "ok" and not record.bins.get("accounting_only")
            and not record.bins.get("failure_category")
            and bool(record.metrics or set(record.artifacts) - diagnostic))


def build(origin, entries, results, spawning, *, counts=None, su_status="ok"):
    """Return receipt entries and bounded examples; raw rows own identity/config/cost."""
    counts = execution_example_counts(counts)
    visible = {ref.local_id: (ref, row) for ref, row in entries
               if ref.kind == "result" and ref.archive_id == origin}
    raw = {rid: ResultRecord(**row) for rid, (_, row) in visible.items()}
    pool = list(raw.values()) if results is None else list(results)
    if results is None:
        su_status = "classification_unavailable"
    by_id = {r.result_id: r for r in pool}
    verified = {r.result_id: r for r in pool if r.result_id in visible
                and _matches(r, visible[r.result_id][1])}
    spawning = spawning or {}
    # Reserve owners first: a hidden owner must not promote a visible duplicate.
    from .evidence_reducer import _strict_su_owned
    owners, seen = set(), set()
    for record, _ in _strict_su_owned(pool, by_id, spawning):
        key = _su_key(record)
        if key is not None and key not in seen:
            owners.add(record.result_id)
            seen.add(key)
    pool_sha = digest([to_jsonable(r) for r in pool])
    groups = {}
    ordinal = {rid: i for i, rid in enumerate(raw)}
    for rid, record in raw.items():
        generator = resolve_generating_record(record, by_result_id=raw, spawning_actions=spawning)
        key = _key(generator)
        if key not in groups:
            launch = generator.bins.get("worker_launch_key") or None
            groups[key] = {
                "execution": {"method_family": generator.method_family,
                              "worker_launch_key": launch,
                              "identity_status": "recorded" if launch else "unavailable"},
                "native": [], "evaluation": [], "failures": [], "strict": [], "su": [],
                "unkeyed_strict": 0, "unavailable": 0, "recent": ordinal[generator.result_id],
            }
        group = groups[key]
        lane = "native" if generator.result_id == rid else "evaluation"
        group[lane].append(record)
        if lane == "native":
            group["recent"] = min(group["recent"], ordinal[rid])
        category = record.bins.get("failure_category")
        if category and category != "operator_interrupt":
            group["failures"].append(record)
        elif (not category and record.exit_status not in {"ok", "interrupted"}
              and not record.bins.get("accounting_only")):
            # A clean completion's accounting-only tail is a cost record, not a failure.
            group["failures"].append(record)
        classified = verified.get(rid)
        if classified is not None:
            classified_generator = resolve_generating_record(
                classified, by_result_id=by_id, spawning_actions=spawning)
            if (classified_generator.result_id != generator.result_id
                    or generator.result_id not in verified):
                classified = None
        if classified is None:
            group["unavailable"] += 1
        elif is_canonical_su_record(classified, spawning):
            group["strict"].append(classified)
            if _su_key(classified) is None:
                group["unkeyed_strict"] += 1
            if su_status in {"ok", "cached_ok"} and rid in owners:
                group["su"].append(classified)

    families = {}
    for key, group in groups.items():
        families.setdefault(key[0], []).append((key, group))
    receipts, summaries = [], {}
    for family, family_groups in families.items():
        ranked = {
            "recent": sorted(family_groups, key=lambda item: item[1]["recent"], reverse=True),
            "failure": sorted((item for item in family_groups if item[1]["failures"]),
                              key=lambda item: max(ordinal[r.result_id] for r in item[1]["failures"]),
                              reverse=True),
            "su": sorted((item for item in family_groups if item[1]["su"]),
                         key=lambda item: max(ordinal[r.result_id] for r in item[1]["su"]), reverse=True),
        }
        selected = {}
        for category, ordered in ranked.items():
            for key, group in ordered[:counts[category]]:
                selected.setdefault(key, (group, []))[1].append(category)
        examples = []
        for key, (group, selected_for) in selected.items():
            native, evaluation = group["native"], group["evaluation"]
            configurations = {}
            config_states = Counter()
            for record in native:
                value, status = recorded_launch_configuration(record.bins.get("effective_launch_config"))
                config_states[status] += 1
                if status == "recorded":
                    configurations[digest(value)] = value
            config_status = ("conflicting" if len(configurations) > 1 else
                             "recorded" if configurations else
                             "invalid" if config_states["invalid"] else "missing")
            configuration = {"status": config_status,
                             "value": next(iter(configurations.values())) if config_status == "recorded" else None}
            costs = {"recorded_native_gpu_h": 0., "recorded_canonical_eval_gpu_h": 0.,
                     "missing_cost_records": 0}
            for lane, records in (("native", native), ("canonical_eval", evaluation)):
                for record in records:
                    cost = record.gpu_h
                    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and isfinite(cost) and cost >= 0:
                        costs["recorded_" + lane + "_gpu_h"] += cost
                    else:
                        costs["missing_cost_records"] += 1
            failure = None
            if group["failures"]:
                record = max(group["failures"], key=lambda r: ordinal[r.result_id])
                if record.bins.get("failure_category"):
                    failure = failure_summary(record)
                    failure.pop("result_sha256", None)
                    failure.pop("result_id", None)
                else:
                    value, status = recorded_launch_configuration(record.bins.get("effective_launch_config"))
                    failure = {"category": "unclassified", "certainty": "unresolved",
                               "exit_status": record.exit_status, "excerpt": "",
                               "execution": {"launch_key": record.bins.get("worker_launch_key") or None,
                                             "configuration_status": status, "configuration": value}}
                failure["detail_ref"] = visible[record.result_id][0].to_dict()
            outcomes = {
                "output_records": sum(_output(r) for r in native),
                "strict_records": len(group["strict"]),
                "owned_su": len(group["su"]) if su_status in {"ok", "cached_ok"} else None,
                "strict_without_su_key": group["unkeyed_strict"],
                "classification_unavailable_records": group["unavailable"],
                "su_status": su_status,
                "native_exit_status_counts": dict(Counter(r.exit_status for r in native)),
                "evaluation_records": len(evaluation),
                "failure_records": len(group["failures"]),
            }
            summary = {"execution": group["execution"], "selected_for": selected_for,
                       "configuration": configuration, "outcomes": outcomes, "costs": costs,
                       "failure": failure}
            sources = sorted(native + evaluation, key=lambda r: ordinal[r.result_id])
            strict_ids = {r.result_id for r in group["strict"]}
            su_ids = {r.result_id for r in group["su"]}
            receipt = {
                **deepcopy(summary),
                "source_refs": [visible[r.result_id][0].to_dict() for r in sources],
                "configuration_coverage": dict(config_states),
                "configuration_variants": list(configurations.values()),
                "classification": [
                    {"source_ref": visible[r.result_id][0].to_dict(),
                     "derived_classification_bins": {k: v for k, v in verified[r.result_id].bins.items()
                         if (raw[r.result_id].bins or {}).get(k) != v},
                     "strict": r.result_id in strict_ids, "owns_su": r.result_id in su_ids}
                    for r in sources if r.result_id in verified],
                "classification_pool_sha256": pool_sha, "semantics": SEMANTICS,
            }
            ref = RecordRef(origin, "receipt", "execution:" + digest(key), digest(receipt))
            receipts.append((ref, receipt))
            examples.append({**summary, "detail_ref": ref.to_dict()})
        summaries[family] = {
            "counts": dict(counts), "available": {k: len(v) for k, v in ranked.items()},
            "shown": len(examples), "omitted": len(family_groups) - len(examples),
            "examples": examples, "semantics": SEMANTICS,
        }
    return receipts, summaries

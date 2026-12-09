"""Route ledger and per-family route accounting (campaign evidence; reported only).

One row per requested GENERATOR setup (parent/input + method + validated config): its launches
by execution state, finals, canonical L admitted/complete/incomplete, strict and near-miss rows,
owned SU and the GPU-h it cost (native vs canonical L). It is a read-only join of the tranche
ledger's batches (one batch = one generation launch = one ActionCandidate) to the routes of the
archived results; observation routes are excluded.

Family efficiency uses owned SU / sum(full-route route_gpu_h), null
for unknown/zero total. Unrelated running and closed setups cannot offset costs.
The three family counts are derived by route_views. Other observations include
raw recorded/settled cost components, root credit for downstream descendants,
unit costs and advisory runtime signals (controller family ceilings and the
family circuit breaker, as computed values the tranche controller never enforces).
The circuit-breaker and no-yield flags are report-only; the LLM view
(``accounting_view``) leaves them out so the model judges from the results.

Ownership is SU's one-owner rule: the first archived strict row of each SU cluster owns it.
Nothing here feeds the state classifier, selector, quotas, SU or admission.
"""
from __future__ import annotations

import hashlib
import json
from math import isfinite
from typing import Any

from .route_views import query_routes
from ..refilter_roles import infer_refilter_role
from ..schemas import ActionCandidate, ResultRecord
from ..score_conversion import pending_score_conversion_parents
from .attribution import (_refilter_role_for_record, _su_key, is_canonical_su_record, is_complexa_inline_record,
                          is_near_miss_credit)
from .attribution import resolve_generating_record
from .recent_window import RECENT_ROUTE_KEYS


def _omitted_recent(omitted):
    """Recent counters and cost summed over the routes below the cap; the ratio is recomputed."""
    out = {key: (sum(values) if all(type(value) is int for value in values) else None)
           for key in ('evaluated', 'strict', 'new_su')
           for values in [[(row.get('recent') or {}).get(key) for row in omitted]]}
    costs = [(row.get('recent') or {}).get('route_gpu_h') for row in omitted]
    cost = (round(sum(costs), 4) if all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in costs)
            else None)
    out['route_gpu_h'] = cost
    out['new_su_per_route_gpu_h'] = (round(out['new_su'] / cost, 3)
                                     if out['new_su'] is not None and cost else None)
    return out

PROFILE = "route_ledger_v1"
OBSERVATION_PREFIX = "observation_"
L_FAMILY = "structure_refilter"
LAUNCH_STATES = {"reserved": "queued", "claimed": "running", "closed": "closed",
                 "cancelled": "cancelled", "released_unstarted": "cancelled"}
#: Additive columns summed over the routes the LLM view omits (the archived ledger keeps every
#: route; ``view`` applies the route cap, ``trex.llm.context_blocks.CAPS["routes"]``).
OMITTED_SUM_COLUMNS = ("finals", "unique_sequences", "canonical_evaluation_admitted", "canonical_evaluation_complete_valid", "canonical_evaluation_incomplete", "strict_rows",
                       "near_miss_rows", "owned_su", "native_gpu_h", "canonical_evaluation_gpu_h",
                       "closed_without_finals_gpu_h", "route_gpu_h",
                       "pending_score_conversion_count", "pending_promising_score_conversion_count")
#: Controller limits the tranche controller does not enforce; kept in the archived evidence
#: for the report and left out of the LLM view.
REPORT_ONLY_SIGNALS = ("circuit_breaker_would_trip", "no_yield_window_exceeded")
OMITTED_MEANING = ("sums over the routes below the cap (lowest by the order); every route, these included, is in the "
                   "archived evidence row (task_context.summary_ref, field route_ledger)")


#: Columnar rows (one list per route, values in this order) keep the ledger within ~8 KB.
COLUMNS = ("family", "operator_id", "root_family", "launches", "finals", "unique_sequences", "canonical_evaluation_admitted",
           "canonical_evaluation_complete_valid", "canonical_evaluation_incomplete", "strict_rows", "near_miss_rows", "near_miss_clusters", "owned_su",
           "native_gpu_h", "canonical_evaluation_gpu_h", "canonical_evaluation_failed_axes", "closed_without_finals_gpu_h",
           "median_completed_launch_gpu_h", "config", "execution_scope",
           "effective_configurations", "evaluation_conditions", "route_gpu_h", "su_per_route_gpu_h",
           "pending_score_conversion_count", "pending_promising_score_conversion_count", "recent")
LEDGER_MEANING = ("Result input_rows.route_id links to this table; null means attribution is unavailable. "
                  "one row per parent-bound requested generator setup (columns; config = explicit validated parameters, none "
                  "dropped; omitted ones run native defaults; unique_sequences = per-launch unique valid finals, "
                  "summed); launches by "
                  "execution state; finals/L from the tranche ledger; strict/near-miss rows and owned SU (first "
                  "strict row of a SU cluster owns it) of the route's designs; canonical_evaluation_failed_axes = how many evaluated "
                  "non-strict canonical L or Complexa inline rows fail each strict axis (a row can fail several); "
                  "closed_without_finals_gpu_h = GPU-h of launches that ended with no final; "
                  "median_completed_launch_gpu_h = median GPU-h of launches that ended with finals (a lease "
                  "shorter than this rarely completes); execution_scope preserves the exact parent revision and frozen input when "
                  "recorded, otherwise the local parent only; effective_configurations and evaluation_conditions report "
                  "observed variants and unknowns, not interchangeable experiments or independent replicates; "
                  "route_gpu_h = max(native result GPU-h, settled closed-generation launch GPU-h) + canonical L GPU-h; "
                  "su_per_route_gpu_h = owned_su / route_gpu_h (null for unknown or zero denominator); "
                  "route_gpu_h retains that exact denominator; component GPU-h rounded to 1e-4; "
                  "pending_score_conversion_count = generated result records with usable structures but no linked returned canonical "
                  "evaluation record (including unregistered/queued/running candidates); a failed returned attempt is not "
                  "pending or successful; pending_promising_score_conversion_count is its existing native/proxy-promising "
                  "subset, not extra work or a queue count; family/root totals have broader scope; observation routes excluded; "
                  "recent.evaluated/strict/new_su count first-collected canonical primary evaluations in recent_window; "
                  "recent.route_gpu_h = GPU-h recorded on the route's result rows (generation, canonical L, failures) "
                  "first collected in recent_window; recent.new_su_per_route_gpu_h = new_su / that cost. Both are by "
                  "collection time: new SU usually come from launches paid for before the window, so a route with few "
                  "recent launches gives a noisy ratio. null means unknown")
#: Strict-axis comparison by the policy's operator (evaluation_policy.OPERATORS).
_PASSES = {"ge": lambda value, threshold: value >= threshold, "le": lambda value, threshold: value <= threshold,
           "lt": lambda value, threshold: value < threshold}


def failed_strict_axes(r: ResultRecord) -> tuple[str, ...]:
    """Strict axes a valid canonical L measurement fails, under that record's own policy."""
    from ..evaluation_policy import record_policy
    from ..success_criteria import canonical_metrics_valid
    metrics = r.metrics or {}
    if not canonical_metrics_valid(metrics):
        return ()
    return tuple(axis.name for axis in record_policy(r).axes
                 if not _PASSES[axis.operator](metrics[axis.name], axis.threshold))


def _row(row: dict) -> list:
    roots = row["root_families"]
    root = next(iter(roots)) if len(roots) == 1 else (roots or None)
    L = row["af2_refold"]
    values = {**row, "root_family": root, "canonical_evaluation_admitted": L["admitted"], "canonical_evaluation_complete_valid": L["complete_valid"],
              "canonical_evaluation_incomplete": L["incomplete"]}
    return [values[c] for c in COLUMNS]


def ledger_row(ledger: dict, rid: str) -> dict | None:
    """One ledger route as a mapping (tests, readers)."""
    values = (ledger.get("routes") or {}).get(rid)
    return dict(zip(ledger.get("columns") or COLUMNS, values)) if values is not None else None


def route_id(family: str, config: dict | None, execution_scope=None, *,
             source_recorded: bool = True, refilter_role: str | None = None) -> str:
    """Exact route identity; every validated config value enters the key."""
    from .route_identity import route_component_key
    key = route_component_key(family, config, source_recorded=source_recorded, refilter_role=refilter_role)
    if execution_scope is not None:
        from ..identity import digest
        key += ":" + digest(execution_scope)
    return "route::" + hashlib.sha1(key.encode()).hexdigest()[:10]


def execution_scope(candidate):
    """Requested input identity, never inferred from a comparison baseline."""
    if candidate is None:
        return {"status": "unrecorded_candidate"}
    contract = candidate.intent_contract or {}
    parent = contract.get("execution_parent_ref")
    if parent is None and candidate.parent_result_id is None:
        return None  # De novo; a comparison baseline is not an execution parent.
    return {"parent_ref": parent, "legacy_parent_result_id": candidate.parent_result_id,
            "frozen_parent_sha256": (contract.get("frozen_parent") or {}).get("sha256"),
            "frozen_metric_reference_sha256": (contract.get("frozen_metric_reference") or {}).get("sha256"),
            "identity_status": "recorded_revision" if parent and parent.get("row_sha256") else "legacy_local_id_only"}


def requested_route_id(candidate, family):
    """The ledger's requested setup identity, including unknown source and parent scope."""
    config = dict(candidate.config_delta or {}) if candidate is not None else {}
    return route_id(family, config, execution_scope(candidate),
                    source_recorded=candidate is not None, refilter_role=infer_refilter_role(candidate))


def candidate_route_id(candidate):
    return requested_route_id(candidate, candidate.method_family)


def _observed_variant(table, body):
    from ..identity import digest
    key = digest(body)
    entry = table.setdefault(key, {"value": body, "records": 0})
    entry["records"] += 1


#: Per-launch native overrides (the split of backends.complexa.progress_protocol_id): every
#: launch of one setup has its own run name and seed, so keeping them would make each launch
#: a separate observed variant and grow the route row by one entry per launch.
PER_LAUNCH_OVERRIDES = ("++run_name=", "++seed=")


def _effective_configuration(record):
    raw = (record.bins or {}).get("effective_launch_config")
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError):
        value = None
    if not isinstance(value, dict):
        return None
    overrides = value.get("native_overrides")
    if isinstance(overrides, list):
        value = {**value, "native_overrides": [o for o in overrides
                                               if not (isinstance(o, str) and o.startswith(PER_LAUNCH_OVERRIDES))]}
    # Under the drawing rule the reward model override (and the protocol id derived from it) is
    # per launch too, and never shown (trex.af2_models).
    from ..af2_models import launch_configuration_view
    return launch_configuration_view(value)


def _evaluation_conditions(record):
    from ..evaluation_policy import record_definition
    bins = record.bins or {}
    policy = record_definition(record)
    return {"observation_profile": bins.get("observation_profile"),
            "scoring_protocol_sha256": bins.get("scoring_protocol_sha256"),
            "scoring_protocol_status": bins.get("scoring_protocol_status"),
            "evaluation_policy_sha256": policy.document()["sha256"] if policy else None,
            "policy_source": "recorded" if policy else "installed_legacy_default"}


def candidate_history(candidate, ledger):
    """The candidate's ledger row, independent of the global top-route cap."""
    rid = candidate_route_id(candidate)
    try:
        found = query_routes(ledger, {"route_id": rid}, limit=1)
    except ValueError as exc:
        return {"route_id": rid, "status": "unavailable", "row": None,
                "source": "EvidenceSummary.route_ledger", "meaning": str(exc)}
    row = found["rows"][0]["row"] if found["rows"] else None
    return {"route_id": rid, "status": "recorded" if row is not None else "no_matching_setup_in_ledger",
            "row": row, "source": "EvidenceSummary.route_ledger", "meaning": found["meaning"]}


def root_generator_record(r: ResultRecord, by_id: dict, spawning: dict) -> ResultRecord:
    """Walk parent-bound actions back to the root generator design (cycle-safe)."""
    seen: set[str] = set()
    current = r
    while True:
        gen = resolve_generating_record(current, by_result_id=by_id, spawning_actions=spawning)
        if gen.result_id in seen:
            return gen
        seen.add(gen.result_id)
        action = spawning.get(gen.result_id)
        parent = getattr(action, "parent_result_id", None) if action is not None else None
        if not parent and len(gen.parent_ids or []) == 1:
            parent = gen.parent_ids[0]
        if parent and parent in by_id and parent not in seen:
            current = by_id[parent]
            continue
        return gen


def _is_L_row(r: ResultRecord, spawning: dict) -> bool:
    from ..refilter_roles import CANONICAL_SCORE_CONVERSION
    return (r.method_family == L_FAMILY
            and _refilter_role_for_record(r, spawning_actions=spawning) == CANONICAL_SCORE_CONVERSION)


def result_route_source(record, by_result_id, spawning):
    """The same generator/role join for route accounting and result presentation."""
    if record.method_family.startswith(OBSERVATION_PREFIX):
        return None
    canonical = _is_L_row(record, spawning)
    if record.method_family == L_FAMILY and not canonical:
        return None
    generator = resolve_generating_record(record, by_result_id=by_result_id, spawning_actions=spawning)
    if generator.method_family.startswith(OBSERVATION_PREFIX) or generator.method_family == L_FAMILY:
        return None
    return generator, spawning.get(generator.result_id), canonical


def result_route_id(record, by_result_id, spawning, ledger):
    """Resolve a result's source and look up its route in the frozen ledger."""
    source = result_route_source(record, by_result_id, spawning)
    if source is None:
        return None
    return route_id_for_source(source, ledger)


def route_id_for_source(source, ledger):
    """Match a resolved source to the exact family, config and execution scope."""
    generator, candidate, _ = source
    if candidate is None or candidate.method_family != generator.method_family:
        return None
    if not isinstance(ledger, dict) or not isinstance(ledger.get("routes"), dict):
        return None
    rid = requested_route_id(candidate, generator.method_family)
    row = ledger_row(ledger, rid)
    if row is None or any(row.get(key) != expected for key, expected in (
            ("family", generator.method_family), ("config", candidate.config_delta),
            ("execution_scope", execution_scope(candidate)))):
        return None
    return rid


def _num(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        value = float(value)
        return value if isfinite(value) and value >= 0 else None
    except (TypeError, ValueError):
        return None


def _sum_cost(values):
    values = list(values)
    if any(v is None for v in values):
        return None
    total = sum(values)
    return total if _num(total) is not None else None


def _max_cost(values):
    values = list(values)
    return None if any(v is None for v in values) else max(values, default=0.)


def _round_cost(value):
    return round(value, 4) if value is not None else None


def _recorded_unit_costs(records: list[tuple[ResultRecord, bool]]) -> dict:
    """Descriptive arithmetic on the same attributed records, before rounding.

    Native failure cost is amortized over ok native outputs. Canonical cost is
    per returned record, including failures/retries, not per unique binder or
    valid measurement. Unreturned/pending work and idle costs are not estimated.
    """
    costs = [0.0, 0.0]
    missing = [0, 0]
    counts = [0, 0]
    for record, is_l in records:
        index = int(is_l)
        counts[index] += int(is_l or record.exit_status == "ok")
        cost = record.gpu_h
        if (not isinstance(cost, (int, float)) or isinstance(cost, bool)
                or not isfinite(cost) or cost < 0):
            missing[index] += 1
        else:
            costs[index] += cost
    rates = [costs[i] / counts[i]
             if counts[i] and not missing[i] and isfinite(costs[i]) else None
             for i in range(2)]
    return {"native_ok_records": counts[0], "canonical_L_records": counts[1],
            "native_missing_cost_records": missing[0], "canonical_L_missing_cost_records": missing[1],
            "native_gpu_h_per_ok_record": rates[0], "canonical_L_gpu_h_per_record": rates[1]}


def build(results: list[ResultRecord], spawning: dict[str, ActionCandidate], candidates: dict[str, ActionCandidate], batches: dict[str, dict], leases: dict[str, dict] | None=None, near_miss_clusters: dict[str, str] | None=None, root_clusters: dict[str, str] | None=None, *, recent_window=None, su_status='ok') -> dict:
    from ..evidence_reducer import near_miss_pool_key
    by_id = {r.result_id: r for r in results}
    pending_parents = pending_score_conversion_parents(results, spawning)
    leases = leases or {}
    routes: dict[str, dict] = {}
    families: dict[str, dict] = {}
    roots: dict[str, dict] = {}
    root_of: dict[str, tuple[str, str | None]] = {}
    route_by_result = {}

    def route_for(candidate: ActionCandidate | None, family: str) -> tuple[str, dict]:
        operator = None
        config = dict(candidate.config_delta or {}) if candidate is not None else {}
        scope = execution_scope(candidate)
        rid = requested_route_id(candidate, family)
        row = routes.get(rid)
        if row is None:
            row = routes[rid] = {'family': family, 'operator_id': operator, 'config': config, 'execution_scope': scope, 'effective_configurations': {}, 'evaluation_conditions': {}, 'root_families': {}, 'launch_ids': set(), 'launches': {'queued': 0, 'running': 0, 'closed': 0, 'cancelled': 0, 'closed_without_finals': 0}, 'finals': 0, 'unique_sequences': 0, 'af2_refold': {'admitted': 0, 'complete_valid': 0, 'incomplete': 0}, 'strict_rows': 0, 'near_miss_rows': 0, '_nm': set(), 'owned_su': 0, 'native_gpu_h': 0.0, 'canonical_evaluation_gpu_h': 0.0, 'canonical_evaluation_failed_axes': {}, 'closed_without_finals_gpu_h': 0.0, '_completed_gpu_h': [], 'pending_score_conversion_count': 0, 'pending_promising_score_conversion_count': 0}
        return (rid, row)

    def fam(name: str) -> dict:
        return families.setdefault(name, {'owned_su': 0, 'strict_rows': 0, 'native_gpu_h': 0.0, 'canonical_evaluation_gpu_h': 0.0, 'canonical_L_rows': 0, 'canonical_L_valid': 0, 'timeouts': 0, 'near_miss_rows': 0})
    owner: dict[str, tuple[str, str]] = {}
    by_launch: dict[str, dict] = {}
    for r in results:
        source = result_route_source(r, by_id, spawning)
        if source is None:
            continue
        gen, candidate, L_row = source
        (rid, row) = route_for(candidate, gen.method_family)
        route_by_result[r.result_id] = rid
        if not L_row and r.result_id in pending_parents:
            row['pending_score_conversion_count'] += 1
            row['pending_promising_score_conversion_count'] += int(pending_parents[r.result_id])
        launch = {}
        if candidate is not None:
            row['launch_ids'].add(candidate.candidate_id)
            launch = by_launch.setdefault(candidate.candidate_id, {'gpu_h': 0.0, 'evaluated': 0, 'strict': 0, 'su': 0})
        if gen.result_id not in root_of:
            root = root_generator_record(gen, by_id, spawning)
            root_of[gen.result_id] = (root.method_family, (root_clusters or {}).get(root.result_id) or (root.bins or {}).get('structural_root_cluster_id'))
        root_family = root_of[gen.result_id][0]
        row['root_families'][root_family] = row['root_families'].get(root_family, 0) + 1
        f = fam(gen.method_family)
        f.setdefault('_unit_cost_records', []).append((r, L_row))
        gpu_h = _num(r.gpu_h)
        if launch:
            launch['gpu_h'] = _sum_cost((launch['gpu_h'], gpu_h))
            launch['evaluated'] += int(L_row or is_complexa_inline_record(r))
        if L_row:
            _observed_variant(row['evaluation_conditions'], _evaluation_conditions(r))
        else:
            _observed_variant(row['effective_configurations'], _effective_configuration(r))
        if not L_row and is_complexa_inline_record(r):
            f['inline_evaluated'] = f.get('inline_evaluated', 0) + 1
        if L_row:
            row['canonical_evaluation_gpu_h'] = _sum_cost((row['canonical_evaluation_gpu_h'], gpu_h))
            f['canonical_evaluation_gpu_h'] = _sum_cost((f['canonical_evaluation_gpu_h'], gpu_h))
            f['canonical_L_rows'] += 1
            if r.exit_status == 'ok' and r.metrics:
                f['canonical_L_valid'] += 1
        else:
            row['native_gpu_h'] = _sum_cost((row['native_gpu_h'], gpu_h))
            f['native_gpu_h'] = _sum_cost((f['native_gpu_h'], gpu_h))
            if r.exit_status == 'timeout':
                f['timeouts'] += 1
        root_row = roots.setdefault(root_family, {'strict_rows': 0, 'su': 0, 'near_miss_rows': 0})
        strict = is_canonical_su_record(r, spawning)
        if strict:
            row['strict_rows'] += 1
            f['strict_rows'] += 1
            if launch:
                launch['strict'] += 1
            root_row['strict_rows'] += 1
            key = _su_key(r)
            if key is not None and key not in owner:
                owner[key] = (rid, gen.method_family)
                row['owned_su'] += 1
                f['owned_su'] += 1
                root_row['su'] += 1
                if launch:
                    launch['su'] += 1
        elif L_row or is_complexa_inline_record(r):
            for axis in failed_strict_axes(r):
                row['canonical_evaluation_failed_axes'][axis] = row['canonical_evaluation_failed_axes'].get(axis, 0) + 1
        if not strict and is_near_miss_credit(r):
            row['near_miss_rows'] += 1
            row['_nm'].add(near_miss_pool_key(r, near_miss_clusters))
            f['near_miss_rows'] += 1
            root_row['near_miss_rows'] += 1
    for (batch_id, batch) in (batches or {}).items():
        candidate = candidates.get(batch_id)
        if candidate is None or candidate.method_family.startswith(OBSERVATION_PREFIX) or candidate.method_family == L_FAMILY:
            continue
        (rid, row) = route_for(candidate, candidate.method_family)
        row['launch_ids'].add(batch_id)
        state = LAUNCH_STATES.get(batch.get('dispatch_state'), batch.get('dispatch_state') or 'unknown')
        row['launches'][state] = row['launches'].get(state, 0) + 1
        finals = int(batch.get('final_rows') or 0) if not isinstance(batch.get('final_rows'), list) else len(batch['final_rows'])
        if state == 'closed' and finals == 0:
            row['launches']['closed_without_finals'] += 1
        row['finals'] += finals
        row['unique_sequences'] += int(batch.get('unique_sequences') or 0)
        row['af2_refold']['admitted'] += int(batch.get('admitted_canonical_evaluations') or 0)
        row['af2_refold']['complete_valid'] += int(batch.get('valid_canonical_evaluation_complete') or 0)
        row['af2_refold']['incomplete'] += int(batch.get('incomplete') or 0)
        lease = leases.get(batch_id) or {}
        charged = _num(lease.get('charged_gpu_h') if lease.get('charged_gpu_h') is not None else batch.get('charged_gpu_h'))
        if state == 'closed':
            if finals == 0:
                row['closed_without_finals_gpu_h'] = _sum_cost((row['closed_without_finals_gpu_h'], charged))
            else:
                row['_completed_gpu_h'].append(charged)
        if state == 'closed':
            row['_charged_gpu_h'] = _sum_cost((row.get('_charged_gpu_h', 0.0), charged))
        f = fam(candidate.method_family)
        f.setdefault('_launch_gpu_h', []).append((state, finals, charged))
    from .recent_window import route_counts
    recent = route_counts(results,spawning,route_by_result,recent_window,su_status=su_status)
    out_routes = {}
    for (rid, row) in routes.items():
        row['recent'] = recent.get(rid, {'evaluated':0,'strict':0,'new_su':0,'route_gpu_h':0.0,'new_su_per_route_gpu_h':None}
                                   if recent_window is not None else dict.fromkeys(RECENT_ROUTE_KEYS))
        nm = row.pop('_nm')
        row['near_miss_clusters'] = len(nm)
        row['launches_total'] = len(row.pop('launch_ids'))
        from statistics import median
        completed = row.pop('_completed_gpu_h')
        row['median_completed_launch_gpu_h'] = round(median(completed), 4) if completed and None not in completed else None
        row['closed_without_finals_gpu_h'] = _round_cost(row['closed_without_finals_gpu_h'])
        row['native_gpu_h'] = _round_cost(row['native_gpu_h'])
        row['canonical_evaluation_gpu_h'] = _round_cost(row['canonical_evaluation_gpu_h'])
        total = _sum_cost((_max_cost((row['native_gpu_h'], row.pop('_charged_gpu_h', 0.0))), row['canonical_evaluation_gpu_h']))
        row['route_gpu_h'] = total
        row['su_per_route_gpu_h'] = row['owned_su'] / total if total is not None and total > 0 else None
        row['launches'] = {k: v for (k, v) in row['launches'].items() if v}
        row['effective_configurations'] = list(row['effective_configurations'].values())
        row['evaluation_conditions'] = list(row['evaluation_conditions'].values())
        out_routes[rid] = row
    ordered = sorted(out_routes.items(), key=lambda kv: _order(kv[1], kv[0]))
    ledger = {'profile': PROFILE, 'columns': list(COLUMNS), 'routes': {rid: _row(row) for (rid, row) in ordered}, 'shown': len(ordered), 'total': len(ordered), 'order': 'owned_su, strict_rows, near_miss_rows (desc)', 'meaning': LEDGER_MEANING}
    if recent_window is not None:
        ledger['recent_window'] = dict(recent_window)
    accounting = {}
    from ..backend_extensions import get_backend_adapter
    from ..campaign.runtime.timeouts import DEFAULT_HARD_CEILING_S, FAMILY_TIMEOUT_S, HARD_CEILING_S
    for (name, f) in sorted(families.items()):
        launches = f.pop('_launch_gpu_h', [])
        charged = _sum_cost((g for (state, _, g) in launches if state == 'closed'))
        total = _sum_cost(row['route_gpu_h'] for row in out_routes.values() if row['family'] == name)
        adapter = get_backend_adapter(name)  # plugin families declare their own ceiling
        ceiling = HARD_CEILING_S.get(name, adapter.hard_ceiling_seconds if adapter is not None else DEFAULT_HARD_CEILING_S)
        over = [g for (state, _, g) in launches if state in ('running', 'closed') and g is not None and (g * 3600.0 > ceiling)]
        no_finals = [g for (state, finals, g) in launches if state == 'closed' and finals == 0]
        signals = {'reference_runtime_s': FAMILY_TIMEOUT_S.get(name), 'hard_ceiling_s': ceiling, 'launches_over_hard_ceiling': len(over), 'max_launch_charged_gpu_h': _round_cost(_max_cost((g for (_, _, g) in launches))), 'closed_launches_without_finals': len(no_finals), 'family_timeouts': f['timeouts'], 'circuit_breaker_would_trip': bool(f['native_gpu_h'] is not None and f['native_gpu_h'] >= 3.0 and (f['strict_rows'] == 0) and (f['near_miss_rows'] == 0) and (f['timeouts'] >= 2))}
        accounting[name] = {'native_gpu_h': _round_cost(f['native_gpu_h']), 'native_charged_gpu_h': _round_cost(charged), 'canonical_evaluation_gpu_h': _round_cost(f['canonical_evaluation_gpu_h']), 'su_per_route_gpu_h': f['owned_su'] / total if total is not None and total > 0 else None, **({'inline_evaluated': f['inline_evaluated']} if f.get('inline_evaluated') else {}), 'canonical_L_evaluated': f['canonical_L_rows'], 'canonical_L_valid': f['canonical_L_valid'], 'recorded_unit_costs': _recorded_unit_costs(f.get('_unit_cost_records', [])), 'root_credit': roots.get(name, {'strict_rows': 0, 'su': 0, 'near_miss_rows': 0}), 'advisory_runtime_signals': signals}
    return {'route_ledger': ledger, 'family_route_accounting': accounting, 'root_of_generating_design': root_of, 'launch_outcomes': by_launch}


def _order(row: dict, rid: str) -> tuple:
    """The ledger's declared route order: owned SU, strict rows, near-miss rows (desc), then family, id."""
    return -row["owned_su"], -row["strict_rows"], -row["near_miss_rows"], row["family"], rid


def _without_absent_operator_column(ledger):
    """Hide an empty compatibility column in the LLM view, not archived facts."""
    if not isinstance(ledger, dict) or not isinstance(ledger.get("routes"), dict):
        return ledger
    columns = ledger.get("columns") or list(COLUMNS)
    if "operator_id" not in columns:
        return ledger
    index = columns.index("operator_id")
    rows = ledger["routes"]
    if any(not isinstance(row, list) or len(row) != len(columns) or row[index] is not None
           for row in rows.values()):
        return ledger
    return {**ledger, "columns": [column for column in columns if column != "operator_id"],
            "routes": {rid: row[:index] + row[index + 1:] for rid, row in rows.items()}}


def view(ledger: dict, max_routes: int) -> dict:
    """The LLM view of the archived ledger: the first ``max_routes`` routes in the declared order,
    the rest counted and summed (``omitted_routes``). The view layer passes the cap."""
    routes = ledger.get("routes") if isinstance(ledger, dict) else None
    if not isinstance(routes, dict) or len(routes) <= max_routes:
        return _without_absent_operator_column(ledger)
    rows = {rid: ledger_row(ledger, rid) for rid in routes}
    ordered = sorted(rows, key=lambda rid: _order(rows[rid], rid))
    omitted = [rows[rid] for rid in ordered[max_routes:]]
    return _without_absent_operator_column({
        **ledger, "routes": {rid: routes[rid] for rid in ordered[:max_routes]}, "shown": max_routes,
        "omitted_routes": {
            "routes": len(omitted),
            "launches": sum(sum((r["launches"] or {}).values()) for r in omitted),
            "recent": _omitted_recent(omitted),
            **{c: _round_cost(_sum_cost(r.get(c) for r in omitted)) for c in OMITTED_SUM_COLUMNS},
            "meaning": OMITTED_MEANING}})


def accounting_view(entry):
    """A family's route accounting as the LLM view shows it (``REPORT_ONLY_SIGNALS`` left out)."""
    signals = entry.get("advisory_runtime_signals") if isinstance(entry, dict) else None
    if not isinstance(signals, dict):
        return entry
    return {**entry, "advisory_runtime_signals": {k: v for k, v in signals.items() if k not in REPORT_ONLY_SIGNALS}}


def evidence_fields(archive_snapshot_actions, results, spawning, evaluation_state, lease_context,
                    near_miss_clusters=None, *, recent_window=None, su_status='ok') -> dict:
    """EvidenceSummary fields (route_ledger, family_route_accounting) for the campaign tick."""
    candidates = {a.candidate_id: a for a in archive_snapshot_actions}
    batches = (evaluation_state or {}).get("batches") or {}
    leases = (lease_context or {}).get("leases") or {}
    built = build(list(results), dict(spawning), candidates, batches, leases, near_miss_clusters, recent_window=recent_window, su_status=su_status)
    return {"route_ledger": built["route_ledger"], "family_route_accounting": built["family_route_accounting"],
            "launch_outcomes": built["launch_outcomes"]}

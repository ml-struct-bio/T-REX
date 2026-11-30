"""Complexa refinement cost evidence (reported only, never enforced).

A Complexa launch refines EVERY final sample serially when sequence refinement is on
(native ``proteina.py`` ``_apply_refinement`` -> ``SequenceHallucination.refine`` loops over
the batch, ``sequence_hallucination.py`` logs ``Refined sample i/N in Xs`` per sample), so its
GPU-h grows with the final count times a per-final cost that depends on the greedy settings
(n_greedy_iters rounds x ceil(L x greedy_percentage/100) AF2-multimer tries). This module gives
the model the numbers to price that when it sizes a lease:

* static, per family (capability note ``refinement_cost_model``): how many finals a config
  produces and which parameters turn refinement on;
* measured, per family (``execution_realization.by_family[family].runtime_diagnostics``): seconds per refined final by
  greedy setting (the native per-sample log lines of this campaign's own launches), search
  seconds per final (worker GPU-s minus the logged refinement seconds, over the configured
  finals), the resulting lease floor at the family's initial defaults, and the refinement
  progress of running launches (per-final checkpoints on disk). Without a campaign measurement
  the qualification receipt's measured launch is shown, labelled as such; nothing is invented
  (unknown -> null / n=0 / [], which the member's one legend line explains).

Nothing here is read by a validator, the lease/kill logic, the selector or SU.
"""
from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..execution.artifact_paths import artifact_directory, resolve_worker_log, worker_receipt_path

#: Final samples a launch produces (each one is refined when refinement is on). Native sources
#: (Proteina-Complexa runtime, src/proteinfoundation/search/):
#: beam_search.py:134 and fk_steering.py:108 ``shape=(nsamples * beam_width,)``;
#: best_of_n_search.py:42 ``total = nsamples * replicas``; mcts_search.py:83 one final per sample.
FINAL_COUNT_FACTORS: dict[str, tuple[str, ...]] = {
    "complexa_beam": ("nsamples", "beam_width"),
    "complexa_fk_steering": ("nsamples", "beam_width"),
    "complexa_best_of_n": ("nsamples", "replicas"),
    "complexa_mcts": ("nsamples",),
}
#: Native refinement greedy settings when a launch does not state them
#: (configs/pipeline/binder/binder_generate.yaml:99-100).
NATIVE_GREEDY = {"greedy_percentage": 1, "n_greedy_iters": 15}
#: Reviewed reference measurements of the same native runtime on an earlier target: per-final
#: ``Refined sample`` seconds at native greedy 1% (beam/FK/best-of-N, refinement_algorithm only;
#: n=18) and at the paper MCTS recipe's greedy 5% (n=6). Used only where this campaign has no measurement at the
#: same greedy setting, and labelled ``reference`` wherever it is used.
REFERENCE_REFINEMENT_S_PER_FINAL = (
    {"greedy_percentage": 1, "n_greedy_iters": 15, "median": 730.0, "n": 18, "max": 834.0, "binder_length": [54, 115]},
    {"greedy_percentage": 5, "n_greedy_iters": 15, "median": 3163.0, "n": 6, "max": 4030.0},
)
#: The executor's predicate (trex.backends.complexa.refinement_overrides / phase_workload).
REFINEMENT_ENABLED_BY = ("refinement_algorithm=sequence_hallucination or any greedy knob (n_greedy_iters>0, "
                         "enable_greedy_optimization, greedy_percentage)")
#: The one legend (data, not prompt text): sources of every number, and the floor formula.
MEANING = ("advisory, never enforced; s = worker GPU-s (1 GPU/launch). refinement: this campaign's Refined-sample "
           "log lines by greedy setting (pooled = all Complexa families); search: (worker GPU-s - refinement s) / "
           "configured finals; receipt: qualification receipt, search+refinement together; reference: recorded homotrimer-target runs "
           "of this runtime, used only where this campaign has no measurement at that greedy setting (*_basis); "
           "n=0/null/[] = not measured yet. lease_floor_gpu_h = final_count * (search_s_per_final + refinement_s_per_final at the "
           "greedy setting if refined) / 3600")
CHECKPOINTS = "refinement_checkpoints"
MAX_GREEDY_GROUPS = 4
MAX_RUNNING = 8
#: A refined-sample line with its duration on the same line (``in 121.0s``) or, when Rich wraps
#: its source column, on the next line (``in 4932.7s`` / ``4967.3s``).
_REFINED = re.compile(rb"\bRefined sample +(\d+)/(\d+)\b(?:[^\n]*?\bin +(\d+(?:\.\d+)?)s\b"
                      rb"|[^\n]*\n[ \t]*(?:in +)?(\d+(?:\.\d+)?)s\b)")
_ANSI = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]")
_FINALS = re.compile(r"\b(\d+) finals\b")
MAX_LOG_BYTES = 32 * 1024 * 1024
_LOG_CACHE: dict[tuple[str, int, int], tuple[float, ...]] = {}


def static_model(family: str) -> dict | None:
    """Static capability note (travels with the other capability notes)."""
    factors = FINAL_COUNT_FACTORS.get(family)
    if factors is None:
        return None
    return {"final_count_formula": " * ".join(factors), "refinement_enabled_by": REFINEMENT_ENABLED_BY,
            "refines": "every final serially after search; s/final grows with greedy_percentage, n_greedy_iters, "
                       "binder length"}


def refined_sample_seconds(log_path: Path) -> tuple[float, ...]:
    """Durations of the completed ``Refined sample i/N`` lines of one worker log (cached by
    path/size/mtime; a log that cannot be read has no measurement)."""
    try:
        stat = log_path.stat()
    except OSError:
        return ()
    key = (str(log_path), stat.st_size, stat.st_mtime_ns)
    if key in _LOG_CACHE:
        return _LOG_CACHE[key]
    try:
        with log_path.open("rb") as handle:
            if stat.st_size > MAX_LOG_BYTES:
                handle.seek(stat.st_size - MAX_LOG_BYTES)
            data = _ANSI.sub(b"", handle.read())
    except OSError:
        return ()
    out = []
    for match in _REFINED.finditer(data):
        if 0 < int(match.group(1)) <= int(match.group(2)):
            out.append(float(match.group(3) or match.group(4)))
    _LOG_CACHE[key] = tuple(out)
    return _LOG_CACHE[key]


def final_count(family: str, config: Mapping[str, Any], defaults: Mapping[str, Any]) -> int | None:
    """Configured finals: explicit value, else the family's initial default; unknown -> None."""
    if family not in FINAL_COUNT_FACTORS:
        return None
    total = 1
    for name in FINAL_COUNT_FACTORS[family]:
        value = config.get(name, defaults.get(name))
        if type(value) is not int or value < 1:
            return None
        total *= value
    return total


def _number(value):
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def greedy_setting(config: Mapping[str, Any]) -> dict:
    """The greedy settings a refined launch runs: stated values, else the native ones."""
    return {k: _number(config.get(k, v)) for k, v in NATIVE_GREEDY.items()}


def _key(greedy: Mapping[str, Any]) -> tuple:
    return tuple(greedy[k] for k in NATIVE_GREEDY)


def refinement_enabled(family: str, config: Mapping[str, Any]) -> bool | None:
    """The executor's own predicate on what the launch states (profile initial defaults included)."""
    effective = _effective(family, config)
    if effective is None:
        return None
    from ..backends.complexa import phase_workload
    return bool(phase_workload(family, effective)["refinement_enabled"])


def _effective(family: str, config: Mapping[str, Any]) -> dict | None:
    from ..backends.complexa import effective_complexa_config
    try:
        return effective_complexa_config(family, config)
    except (ValueError, TypeError):
        return None


def _read_json(path: Path, limit: int = 65536) -> dict | None:
    try:
        if path.stat().st_size > limit:
            return None
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _initial_values(cap: Mapping[str, Any], family: str) -> dict:
    from ..methods.official_defaults import view
    rows = cap.get("omitted_parameter_defaults") if isinstance(cap, Mapping) else None
    return {k: (v.get("initial") if isinstance(v, dict) else v) for k, v in (rows or view(family) or {}).items()}


def launch_measurements(dispatch_records: Iterable[Any], leases: Mapping[str, Any] | None = None) -> list[dict]:
    """One row per Complexa launch whose worker receipts match its dispatch record: ``terminal``
    (the worker wrote a return code) or ``running`` (its lease is claimed and no return code yet)."""
    from ..methods.official_defaults import view
    latest = {}
    for record in dispatch_records:
        latest[record.candidate_id] = record
    rows = []
    for record in latest.values():
        family = getattr(record, "method_family", None)
        if family not in FINAL_COUNT_FACTORS or record.status != "started" or not record.progress_path:
            continue
        directory = artifact_directory(progress_path=record.progress_path)
        launch = _read_json(directory / "launch_configuration.json")
        if launch is None or launch.get("candidate_id") != record.candidate_id:
            continue
        state = _read_json(worker_receipt_path(progress_path=record.progress_path))
        matches = (state is not None and state.get("candidate_id") == record.candidate_id
                   and (state.get("dispatch_record") or {}).get("dispatch_id") == record.dispatch_id
                   and state.get("started_at") is not None and state.get("started_at") == record.worker_started_at)
        lease = (leases or {}).get(record.candidate_id) or {}
        if matches and type(state.get("return_code")) is int:
            status = "terminal"
        elif lease.get("dispatch_state") == "claimed" and not (matches and "return_code" in state):
            status = "running"
        else:
            continue  # receipts of another attempt, or no longer running: not a measurement
        config = dict(launch.get("effective_config") or {})
        defaults = {k: (v.get("initial") if isinstance(v, dict) else v) for k, v in (view(family) or {}).items()}
        enabled = (launch.get("phase_workload") or {}).get("refinement_enabled")
        gpu_h = state.get("elapsed_gpu_h") if matches else None
        log_path = None
        if status == "terminal":
            log_path, _ = resolve_worker_log(
                progress_path=record.progress_path,
                worker_log_path=getattr(record, "worker_log_path", None),
            )
        rows.append({"family": family, "candidate_id": record.candidate_id, "status": status,
                     "return_code": state.get("return_code") if matches else None,
                     "worker_gpu_s": float(gpu_h) * 3600.0 if isinstance(gpu_h, (int, float)) else None,
                     "finals": final_count(family, config, defaults),
                     "refinement_enabled": enabled, "greedy": greedy_setting(config),
                     "started_at": record.worker_started_at, "directory": directory, "lease": lease,
                     "refined_s": refined_sample_seconds(log_path) if status == "terminal" and log_path is not None else ()})
    return rows


def _groups(rows: list[dict]) -> dict[tuple, dict]:
    groups: dict[tuple, dict] = {}
    for row in rows:
        if row["refined_s"]:
            group = groups.setdefault(_key(row["greedy"]), {**row["greedy"], "seconds": [], "launches": 0})
            group["seconds"].extend(row["refined_s"])
            group["launches"] += 1
    return groups


def _group_view(groups: dict[tuple, dict], pooled: bool = False) -> list[dict]:
    shown = sorted(groups.values(), key=lambda g: (-len(g["seconds"]), _key(g)))[:MAX_GREEDY_GROUPS]
    return [{**{k: g[k] for k in NATIVE_GREEDY}, "median": round(statistics.median(g["seconds"]), 1),
             "n": len(g["seconds"]), "launches": g["launches"], **({"pooled": True} if pooled else {})}
            for g in shown]


def _per_final(family_groups, pooled_groups, greedy) -> tuple[float | None, str | None]:
    """Seconds per refined final at ``greedy`` and its basis: this family, the campaign pooled, the
    reviewed reference table, or (None, None) when nothing was measured at that setting."""
    for basis, groups in (("campaign", family_groups), ("campaign_pooled", pooled_groups)):
        group = groups.get(_key(greedy))
        if group:
            return statistics.median(group["seconds"]), basis
    for row in REFERENCE_REFINEMENT_S_PER_FINAL:
        if _key(row) == _key(greedy):
            return row["median"], "reference"
    return None, None


def _stat(values: list[float]) -> dict:
    return {"median": round(statistics.median(values), 1), "n": len(values)}


def _receipt_launch_s_per_final(cap: Mapping[str, Any]) -> dict | None:
    """Qualification receipt runtime_evidence: native-stage GPU-s per final of its measured launches."""
    evidence = cap.get("runtime_evidence") if isinstance(cap, Mapping) else None
    values = []
    for row in (evidence.get("observations") or []) if isinstance(evidence, dict) else []:
        found = _FINALS.search(str(row.get("outcome") or "")) if isinstance(row, dict) else None
        gpu_h = row.get("worker_gpu_h") if isinstance(row, dict) else None
        if found and int(found.group(1)) > 0 and isinstance(gpu_h, (int, float)) and gpu_h > 0:
            values.append(gpu_h * 3600.0 / int(found.group(1)))
    if not values:
        return None
    return _stat(values)


def _floor(finals, *seconds) -> float | None:
    if finals is None or any(s is None for s in seconds):
        return None
    return round(finals * sum(seconds) / 3600.0, 3)


def _initial_defaults(family, cap, search_s, receipt, family_groups, pooled_groups) -> dict:
    defaults = _initial_values(cap, family)
    effective = _effective(family, {})
    enabled = refinement_enabled(family, {})
    greedy = greedy_setting(effective or {})
    finals = final_count(family, {}, defaults)
    out = {"config": {k: defaults.get(k) for k in FINAL_COUNT_FACTORS[family]}, "final_count": finals,
           "refinement_enabled": enabled, "refinement_greedy": greedy}
    per_final, basis = _per_final(family_groups, pooled_groups, greedy)
    used = False
    if enabled is None:
        out.update(lease_floor_gpu_h=None, reason="initial defaults unresolved (profile/reward contract)")
    elif search_s is not None:
        out["lease_floor_gpu_h"] = _floor(finals, search_s, per_final if enabled else 0.0)
        if not enabled:
            out["lease_floor_gpu_h_if_refined"] = _floor(finals, search_s, per_final)
        used = True
    elif receipt is not None:
        # The receipt measured the initial defaults as a whole (refinement included when enabled).
        out["lease_floor_gpu_h"] = _floor(finals, receipt)
        if not enabled:
            out["lease_floor_gpu_h_if_refined"] = _floor(finals, receipt, per_final)
            used = True
    else:
        out["lease_floor_gpu_h"] = None
    if used and basis is not None:
        out["refinement_basis"] = basis
    return out


def _saved_refinements(directory: Path, candidate_id: str, started_at) -> tuple[int, int]:
    """(per-final refinement checkpoints committed, refinement samples planned) for this launch.

    Read-only view of the native helper's files (refinement_checkpoints/<phase>/phase.json and
    sample_NNNNNN.json, written after each completed final); a manifest of another launch or
    attempt is not counted."""
    saved = planned = 0
    root = directory / CHECKPOINTS
    try:
        phases = sorted(p for p in root.iterdir() if p.is_dir())
    except OSError:
        return 0, 0
    for phase_dir in phases:
        phase = _read_json(phase_dir / "phase.json", 16384)
        if (phase is None or phase.get("candidate_id") != candidate_id
                or not isinstance(phase.get("started_at"), (int, float))
                or (isinstance(started_at, (int, float)) and phase["started_at"] < started_at)):
            continue
        planned += int(phase.get("sample_count") or 0)
        for manifest in phase_dir.glob("sample_*.json"):
            data = _read_json(manifest, 16384)
            if data is not None and data.get("candidate_id") == candidate_id and data.get("completed_at"):
                saved += 1
    return saved, planned


def running_progress(row: dict, per_final, basis, now: float) -> dict:
    """Compact refinement progress of one running refinement launch (from what is on disk)."""
    saved, phase_planned = _saved_refinements(row["directory"], row["candidate_id"], row["started_at"])
    planned = max(row["finals"] or 0, phase_planned) or None
    if phase_planned == 0:
        phase = "search"
    elif saved < phase_planned:
        phase = "refinement"
    elif planned is not None and saved >= planned:
        phase = "reward"
    else:
        phase = "unknown"  # a further batch may still be searching
    lease = row["lease"]
    started = row["started_at"]
    ends = [lease.get("lease_expires_at")]
    if isinstance(lease.get("cap_gpu_h"), (int, float)) and isinstance(started, (int, float)):
        ends.append(started + lease["cap_gpu_h"] * 3600.0)
    ends = [e for e in ends if isinstance(e, (int, float))]
    remaining = None if planned is None else max(0, planned - saved)
    return {"candidate_id": row["candidate_id"], "family": row["family"], "phase": phase,
            "refined_finals_saved": saved, "planned_finals": planned, "greedy": row["greedy"],
            "elapsed_s": round(now - started, 1) if isinstance(started, (int, float)) else None,
            "lease_remaining_s": round(min(ends) - now, 1) if ends else None,
            "est_remaining_refinement_s": (round(remaining * per_final, 1)
                                           if remaining is not None and per_final is not None else None),
            "est_basis": basis}


def build(capabilities: Mapping[str, Any], dispatch_records: Iterable[Any],
          leases: Mapping[str, Any] | None = None, *, now: float | None = None) -> dict:
    """Intermediate runtime aggregate; ``by_family`` places it under execution evidence.

    Includes at most MAX_RUNNING running refinement launches across all families.
    """
    now = time.time() if now is None else now
    families = [f for f in FINAL_COUNT_FACTORS if f in (capabilities or {})]
    if not families:
        return {}
    rows = [r for r in launch_measurements(dispatch_records, leases) if r["family"] in families]
    terminal = [r for r in rows if r["status"] == "terminal"]
    pooled = _groups(terminal)
    out = {}
    for family in families:
        cap = capabilities.get(family) or {}
        own_rows = [r for r in terminal if r["family"] == family]
        own = _groups(own_rows)
        ref = _group_view(own) if own else _group_view(pooled, pooled=True)
        search = []
        for row in own_rows:
            expected = row["finals"] if row["refinement_enabled"] else 0
            # Search time is measurable only on a completed launch whose logged refinements are complete.
            if (row["return_code"] == 0 and row["finals"] and row["worker_gpu_s"] is not None
                    and len(row["refined_s"]) == expected and row["worker_gpu_s"] > sum(row["refined_s"])):
                search.append((row["worker_gpu_s"] - sum(row["refined_s"])) / row["finals"])
        receipt = None
        if search:
            srch = _stat(search)
            search_s = statistics.median(search)
        else:
            srch = {"median": None, "n": 0}
            search_s = None
            receipt = _receipt_launch_s_per_final(cap)
        entry = {"refinement_s_per_final": ref, "search_s_per_final": srch}
        if receipt is not None:
            entry["receipt_launch_s_per_final"] = receipt
        entry["initial_defaults"] = _initial_defaults(
            family, cap, search_s, None if receipt is None else receipt["median"], own, pooled)
        out[family] = entry
    running = []
    for row in rows:
        if row["status"] == "running" and row["refinement_enabled"]:
            own = _groups([r for r in terminal if r["family"] == row["family"]])
            running.append(running_progress(row, *_per_final(own, pooled, row["greedy"]), now))
    result = {"meaning": MEANING, "families": out,
              "reference_applicability": "Historical homotrimer-target measurements; transfer across target/hardware is unvalidated. "
                  "A reference-based forecast is not a current-target measurement or an enforced resource floor.",
              "refinement_reference_s_per_final": [dict(r) for r in REFERENCE_REFINEMENT_S_PER_FINAL]}
    if running:
        running.sort(key=lambda r: (r["lease_remaining_s"] is None, r["lease_remaining_s"] or 0.0))
        result["running_refinement_launches"] = running[:MAX_RUNNING]
        result["running_refinement_launches_total"] = len(running)
    return result


def by_family(value: Mapping[str, Any]) -> dict[str, dict]:
    """Split the aggregate by family without changing measurement or coverage."""
    from copy import deepcopy

    rows = value.get("families")
    if not isinstance(rows, dict) or not rows:
        raise ValueError("Refinement aggregate has no attributable family mapping")
    running = value.get("running_refinement_launches", [])
    if (not isinstance(running, list) or any(not isinstance(item, dict)
            or item.get("family") not in rows for item in running)):
        raise ValueError("Refinement progress has no exact family owner")
    common = {key: item for key, item in value.items()
              if key not in {"families", "running_refinement_launches", "running_refinement_launches_total"}}
    reserved = {"running_refinement_launches", "running_refinement_launches_global_shown",
                "running_refinement_launches_global_total"}
    if set(common) & reserved:
        raise ValueError("Ambiguous refinement common data")
    result = {}
    for family, row in rows.items():
        if (not isinstance(family, str) or not isinstance(row, dict)
                or set(row) & (set(common) | reserved)):
            raise ValueError("Ambiguous refinement family data")
        result[family] = {**deepcopy(common), **deepcopy(row)}
        if "running_refinement_launches" in value:
            result[family]["running_refinement_launches"] = [
                deepcopy(item) for item in running if item.get("family") == family]
            result[family]["running_refinement_launches_global_shown"] = len(running)
        if "running_refinement_launches_total" in value:
            result[family]["running_refinement_launches_global_total"] = value["running_refinement_launches_total"]
    return result

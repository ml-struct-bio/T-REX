"""Conservative paired-pilot commitments, distinct from measured cost forecasts."""
from __future__ import annotations

from ..execution.tranches import (MAX_ATTEMPTS, _amount, _count, _reserved, _ph_usage, generation_block_reason,
                                  never_started)
from ..identity import digest
from .contracts import (OUTPUTS_PER_BLOCK, STAGE_A_FAMILIES, STAGE_A_MAX_OUTPUTS, STAGE_A_MAX_PARENTS,
                        STAGE_AB_MAX_OUTPUTS)

PH_GPU_FRACTION_MAX = 0.1  # campaign config ph_pilot.initial_reserved_worker_GPU_fraction_max


def stage_admission(state, contract) -> dict:
    """Stage A/B caps over blocks already reserved in the ledger (defense in depth).

    Registration-time caps bound the registered plans; this recheck is meant
    to run inside the reservation transaction with the pre-reservation state.
    Contracts without stage/parent fields count as distinct Stage A
    parents (conservative).
    """
    from .registry import stage_cap_check
    existing = []
    for bid, batch in state["batches"].items():
        if batch.get("admission_mode") != "paired_block" or never_started(batch):
            continue  # A released never-started block holds no Stage slot
        prior = batch.get("paired_contract") or {}
        existing.append({"origin_parent_key": prior.get("origin_parent_key") or f"unknown:{bid}",
                         "family": prior.get("family") or f"unknown:{bid}", "stage": prior.get("stage", "A")})
    if not contract.get("origin_parent_key") or not contract.get("family"):
        return {"allowed": False, "reasons": ["paired_contract_lacks_stage_identity"], "stage": None}
    return stage_cap_check(existing, parent_key=contract["origin_parent_key"], family=contract["family"])


def pilot_budget_receipt(state, *, blocks, native_gpu_cap_h, native_cpu_cap_core_h,
                         additional_gpu_h=0., additional_cpu_core_h=0., cost_components=None, contract=None):
    blocks = _count(blocks)
    for value in (native_gpu_cap_h, native_cpu_cap_core_h, additional_gpu_h, additional_cpu_core_h):
        _amount(value)
    if not state.get("ph_limits"):
        raise ValueError("Pilot requires an explicit bounded pH allocation")
    current = _ph_usage(state)
    outputs = blocks * 8
    L = outputs * state["L_cap_gpu_h"] * MAX_ATTEMPTS
    # A block's tau calibration repeats are committed with it.
    from .tau_calibration import block_calibration_gpu_h
    calibration = block_calibration_gpu_h(state, contract) * blocks if contract is not None else 0.
    # No discount for future duplicate sequences or an estimated mean/p95 latency.
    gpu = native_gpu_cap_h * blocks + L + calibration + additional_gpu_h
    cpu = (native_cpu_cap_core_h * blocks + additional_cpu_core_h
           + (L + calibration) * state["ph_L_cpu_threads"])
    ph = state["ph_limits"]
    total_used = state["spent_gpu_h"] + _reserved(state)
    overrun = (generation_block_reason(state) or "").startswith("lease_overrun")
    allowed = (not overrun and current["gpu_h"] + gpu <= ph["gpu_h"] + 1e-10
               and current["cpu_core_h"] + cpu <= ph["cpu_core_h"] + 1e-10
               and total_used + gpu <= state["total_gpu_h"] + 1e-10)
    result = {"schema": "trex.pilot-budget.v1", "ledger_revision": state["revision"],
        "ledger_sha256": digest(state), "blocks": blocks, "max_terminal_outputs": outputs,
        "max_attempts": MAX_ATTEMPTS, "L_attempt_cap_gpu_h": state["L_cap_gpu_h"],
        "mandatory_L_commitment_gpu_h": L, "calibration_commitment_gpu_h": calibration,
        "new_gpu_commitment_h": gpu,
        "L_allocated_cpu_threads": state["ph_L_cpu_threads"],
        "new_cpu_commitment_core_h": cpu, "existing_ph_spent_plus_committed": current,
        "ph_limits": ph, "total_gpu_ceiling_h": state["total_gpu_h"],
        "cost_components": cost_components or {}, "admission_possible": allowed,
        "forecast_cost": None, "budget_grant": False,
        "interpretation": "Preflight only. Atomic ledger reservation grants execution; no arms may be dropped to fit."}
    if contract is not None:
        stage = stage_admission(state, contract)
        result["stage_admission"] = stage
        result["admission_possible"] = allowed and stage["allowed"]
    result["receipt_id"] = digest(result)
    return result


def ledger_stage_a_blocks(state) -> dict:
    """origin parent key -> Stage A paired blocks already reserved/executed in the ledger.

    Contracts without stage/parent fields count as distinct Stage A
    parents (conservative, as in ``stage_admission``).
    """
    out = {}
    for bid, batch in state["batches"].items():
        if batch.get("admission_mode") != "paired_block" or never_started(batch):
            continue  # Never-started released blocks are not executed Stage A blocks
        contract = batch.get("paired_contract") or {}
        if contract.get("stage", "A") != "A":
            continue
        key = contract.get("origin_parent_key") or f"unknown:{bid}"
        out[key] = out.get(key, 0) + 1
    return out


def per_block_commitment(state, *, native_gpu_cap_h: float, native_cpu_cap_core_h: float) -> dict:
    """Mandatory commitment of one complete matched block (no duplicate discount)."""
    L = OUTPUTS_PER_BLOCK * state["L_cap_gpu_h"] * MAX_ATTEMPTS
    return {"gpu_h": native_gpu_cap_h + L, "cpu_core_h": native_cpu_cap_core_h + L * state["ph_L_cpu_threads"],
            "mandatory_L_gpu_h": L}


def pilot_level_budget_receipt(state, *, parents: int, native_gpu_cap_h_per_block: float,
                               native_cpu_cap_core_h_per_block: float, families_per_parent: int = 3,
                               design_cpu_core_h: float = 0., calibration_gpu_h: float = 0.,
                               calibration_cpu_core_h: float = 0., R_gpu_h: float = 0.,
                               overhead_gpu_h: float = 0., cost_components: dict | None = None,
                               parent_keys: list[str] | None = None) -> dict:
    """Pilot-level check before/while the Stage A pilot runs.

    Required GPU = distinct L keys x verified per-attempt cap x max attempts
    (no duplicate discount) + native block caps + calibration + R + overhead;
    CPU includes design/preparation, native and the L allocation. The pH
    reservation must stay within 10% of the campaign worker GPU budget and
    remaining ceilings. If insufficient, whole matched blocks (never arms) are
    reduced. Fewer eligible parents are reported, never filled with PH-P3.

    Stage A blocks already reserved/executed in the ledger are part
    of ``existing_ph_spent_plus_committed`` and are *not* planned again; only
    the remaining new blocks are checked against the remaining pH budget. With
    ``parent_keys`` (eligible origin parent keys) the remainder is computed per
    parent: a parent with ledger blocks needs only its missing families, and
    parents holding ledger blocks occupy Stage A parent slots first.
    """
    if parent_keys is None:
        parents = _count(parents)
    else:
        if not isinstance(parent_keys, list) or any(not isinstance(k, str) or not k for k in parent_keys):
            raise ValueError("Eligible parent keys must be a list of origin parent keys")
        parents = len(set(parent_keys))
    if type(families_per_parent) is not int or not 1 <= families_per_parent <= len(STAGE_A_FAMILIES):
        raise ValueError("Stage A uses one plan per H/D/E family per parent")
    for value in (native_gpu_cap_h_per_block, native_cpu_cap_core_h_per_block, design_cpu_core_h,
                  calibration_gpu_h, calibration_cpu_core_h, R_gpu_h, overhead_gpu_h):
        _amount(value)
    if not state.get("ph_limits"):
        raise ValueError("Pilot requires an explicit bounded pH allocation")
    ph, total = state["ph_limits"], state["total_gpu_h"]
    from ..execution.tranches import shared_goal_budget
    shared = shared_goal_budget(ph)
    existing = ledger_stage_a_blocks(state)
    existing_total = sum(existing.values())
    block_cap = (existing_total + parents * families_per_parent if shared else
                 STAGE_A_MAX_OUTPUTS // OUTPUTS_PER_BLOCK)
    usable_parents = parents if shared else min(parents, STAGE_A_MAX_PARENTS)
    if parent_keys is None:
        planned_blocks = min(usable_parents * families_per_parent, block_cap)
        new_blocks = max(0, planned_blocks - existing_total)
    else:
        keys = list(dict.fromkeys(parent_keys))
        slots = parents if shared else max(0, STAGE_A_MAX_PARENTS - len(existing))
        new_blocks = sum(max(0, families_per_parent - existing[k]) for k in keys if k in existing)
        fresh = [k for k in keys if k not in existing][:slots]
        new_blocks = min(new_blocks + families_per_parent * len(fresh), max(0, block_cap - existing_total))
        usable_parents = len([k for k in keys if k in existing]) + len(fresh)
        planned_blocks = existing_total + new_blocks
    block = per_block_commitment(state, native_gpu_cap_h=native_gpu_cap_h_per_block,
                                 native_cpu_cap_core_h=native_cpu_cap_core_h_per_block)
    per_block_L, per_block_gpu, per_block_cpu = block["mandatory_L_gpu_h"], block["gpu_h"], block["cpu_core_h"]
    # With the controller panel the calibration commitment is the
    # panel rule per new block/parent (admitted and pending repeats are already in the
    # current pH usage); the configured fixed estimate is used only without the panel,
    # net of the calibration already committed, so nothing is counted twice.
    from .tau_calibration import panel_commitment_rule, ph_calibration_usage
    panel = panel_commitment_rule(state)
    if panel is not None:
        fresh_parents = max(0, usable_parents - len(existing))
        per_block_gpu += panel["per_block_gpu_h"]
        per_block_cpu += panel["per_block_gpu_h"] * state["ph_L_cpu_threads"]
        calibration_fixed = fresh_parents * panel["per_new_parent_gpu_h"]
        calibration_basis = panel["basis"]
    else:
        calibration_fixed = max(0., calibration_gpu_h - ph_calibration_usage(state)["gpu_h"])
        calibration_basis = "configured proton.pilot_block_caps.calibration_gpu_h net of committed calibration"
    fixed_gpu = calibration_fixed + R_gpu_h + overhead_gpu_h
    fixed_cpu = design_cpu_core_h + calibration_cpu_core_h
    current = _ph_usage(state)
    remaining_ph_gpu = ph["gpu_h"] - current["gpu_h"]
    remaining_ph_cpu = ph["cpu_core_h"] - current["cpu_core_h"]
    remaining_total = total - state["spent_gpu_h"] - _reserved(state)
    fraction = ph["gpu_h"] / total
    admissible = 0
    for b in range(new_blocks, -1, -1):
        gpu, cpu = b * per_block_gpu + fixed_gpu, b * per_block_cpu + fixed_cpu
        if (gpu <= remaining_ph_gpu + 1e-10 and cpu <= remaining_ph_cpu + 1e-10
                and gpu <= remaining_total + 1e-10):
            admissible = b
            break
    within = (fraction <= 1 + 1e-12) if shared else fraction <= PH_GPU_FRACTION_MAX + 1e-12
    admissible = admissible if within else 0
    required_gpu = new_blocks * per_block_gpu + fixed_gpu
    if not within:
        status = "pH_fraction_exceeds_contract"
    elif (generation_block_reason(state) or "").startswith("lease_overrun"):
        status = "resource_violation"
    elif new_blocks == 0:
        status = "no_new_stage_A_blocks"
    elif admissible == new_blocks:
        status = "fits"
    else:
        status = "reduced_whole_blocks"
    result = {"schema": "trex.pilot-level-budget.v1", "ledger_revision": state["revision"],
              "ledger_sha256": digest(state), "eligible_parents_supplied": parents,
              "stage_A_parent_goal": None if shared else STAGE_A_MAX_PARENTS, "parents_planned": usable_parents,
              "parent_shortfall": None if shared else max(0, STAGE_A_MAX_PARENTS - parents),
              "planned_blocks": planned_blocks, "max_terminal_outputs": planned_blocks * OUTPUTS_PER_BLOCK,
              "existing_stage_A_blocks_in_ledger": existing_total, "new_blocks_to_reserve": new_blocks,
              "per_parent_remainder": parent_keys is not None,
              "stage_A_output_cap": None if shared else STAGE_A_MAX_OUTPUTS,
              "stage_A_plus_B_output_cap": None if shared else STAGE_AB_MAX_OUTPUTS,
              "distinct_L_keys_upper_bound": new_blocks * OUTPUTS_PER_BLOCK,
              "formula": "distinct_L_keys x L_attempt_cap_gpu_h x max_attempts + native caps + calibration + R + overhead",
              "L_attempt_cap_gpu_h": state["L_cap_gpu_h"], "max_attempts": MAX_ATTEMPTS,
              "mandatory_L_commitment_gpu_h": new_blocks * per_block_L,
              "required_gpu_h": required_gpu,
              "required_cpu_core_h": new_blocks * per_block_cpu + fixed_cpu,
              "fixed_components": {"design_cpu_core_h": design_cpu_core_h, "calibration_gpu_h": calibration_fixed,
                                   "configured_calibration_gpu_h": calibration_gpu_h,
                                   "calibration_basis": calibration_basis,
                                   "calibration_cpu_core_h": calibration_cpu_core_h, "R_gpu_h": R_gpu_h,
                                   "overhead_gpu_h": overhead_gpu_h},
              "ph_limits": ph, "existing_ph_spent_plus_committed": current,
              "remaining_ph_gpu_h": remaining_ph_gpu, "remaining_unreserved_campaign_gpu_h": remaining_total,
              "total_gpu_ceiling_h": total, "ph_gpu_fraction": fraction,
              "ph_gpu_fraction_max": ph["max_gpu_fraction"] if shared else PH_GPU_FRACTION_MAX,
              "ph_fraction_within_contract": within,
              "admissible_blocks": admissible,
              "blocks_reduced_by": new_blocks - admissible,
              "arms_dropped": 0, "cost_components": cost_components or {},
              "resource_violation": generation_block_reason(state) if (generation_block_reason(state) or "")
                  .startswith("lease_overrun") else None,
              "pilot_status": status,
              "admission_possible": status == "fits",
              "forecast_cost": None, "budget_grant": False,
              "interpretation": ("Commitment check only; each paired block is still atomically reserved. "
                                 "Blocks already in the ledger are counted as committed, not re-planned. "
                                 "Shortfall reduces whole blocks, never arms or the L obligation.")}
    result["receipt_id"] = digest(result)
    return result

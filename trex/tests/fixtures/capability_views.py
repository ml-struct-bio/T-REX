"""Test-only reference views of the capability prompt tables."""
from __future__ import annotations

from trex.capability_registry import _eval_budget_defaults, _eval_budget_formula, compute_eval_budget, eval_budget_cap


def family_params_schema_for_prompt(registry, families: list[str] | None = None) -> dict[str, dict[str, object]]:
    """Serialize allowed parameters as JSON-safe family-to-parameter mappings."""
    out: dict[str, dict[str, object]] = {}
    keys = families if families is not None else list(registry.capabilities.keys())
    for fam in keys:
        cap = registry.get(fam)
        if cap is None:
            continue
        schema: dict[str, object] = {}
        for k, rng in cap.allowed_params.items():
            if isinstance(rng, tuple) and len(rng) == 2:
                schema[k] = [rng[0], rng[1]]
            elif isinstance(rng, list):
                schema[k] = list(rng)
            else:
                schema[k] = str(rng)
        out[fam] = schema
    return out


def family_eval_budget_schema_for_prompt(registry, families: list[str] | None = None) -> dict[str, dict[str, object]]:
    """Serialize per-family eval-budget formulas/caps for the Planner prompt."""
    out: dict[str, dict[str, object]] = {}
    keys = families if families is not None else list(registry.capabilities.keys())
    for fam in keys:
        cap = registry.get(fam)
        if cap is None:
            continue
        defaults = _eval_budget_defaults(fam)
        formula = _eval_budget_formula(fam)
        if not formula:
            continue
        budget_cap = eval_budget_cap(fam)
        out[fam] = {
            "formula": formula,
            "cap": budget_cap,
            "defaults_when_key_omitted": defaults,
            "default_budget": compute_eval_budget(fam, {}),
            "rule": f"{formula} <= {budget_cap}",
        }
    return out

"""Stable, lineage-aware route identities and display roles."""

from __future__ import annotations

import hashlib
import json
from typing import Any, TypedDict

from ..backend_extensions import is_design_redesign
from ..refilter_roles import CANONICAL_SCORE_CONVERSION, PARENT_MODEL_REFOLD, infer_refilter_role
from ..schemas import ActionCandidate, ResultRecord
from .attribution import _refilter_role_for_record, resolve_generating_record
from .sources import RouteSources


class RouteIdentity(TypedDict):
    """Stable route identity resolved from one result and its lineage."""

    strategy_key: str
    root_family: str
    action_family: str
    scoring_family: str | None
    operator_id: str | None
    config_signature: str
    config_delta: dict[str, Any]
    parent_strategy_key: str | None
    refilter_role: str | None


def _is_path(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("/")


def _signature_text(value: Any) -> Any:
    """Readable form of one config value: nested mappings keep every non-path member (shas, kind,
    protocol); absolute paths never enter a route key (the hash still binds the full value)."""
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}={_signature_text(value[k])}" for k in sorted(value)
                              if not _is_path(value[k])) + "}"
    return value


def family_defaults(family: str | None) -> dict[str, Any]:
    """Initial values of a family's omitted parameters (trex.methods.official_defaults), {} if none."""
    if not family:
        return {}
    try:
        from ..methods.official_defaults import view
        table = view(family) or {}
    except Exception:  # noqa: BLE001 - a missing table only means every key is shown
        return {}
    return {k: (v.get("initial") if isinstance(v, dict) else v) for k, v in table.items()}


def canonical_config_signature(config_delta: dict[str, Any] | None,
                               defaults: dict[str, Any] | None = None) -> str:
    """Stable compact signature for the ACTUAL validated config that ran.

    The readable prefix lists EVERY key whose value differs from the family's
    omitted-parameter default (never cut by count); absolute paths are left out of the text;
    the hash covers the full validated config.
    """
    cd = dict(config_delta or {})
    if not cd:
        return "default"
    payload = json.dumps(cd, sort_keys=True, default=str, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
    defaults = defaults or {}
    bits = [f"{k}={_signature_text(cd[k])}" for k in sorted(cd)
            if not _is_path(cd[k]) and not (k in defaults and defaults[k] == cd[k])]
    return f"{','.join(bits)}#{digest}"


def route_component_key(family: str, config_delta: dict[str, Any] | None, *,
                        source_recorded: bool = True, refilter_role: str | None = None) -> str:
    """The current method/config/action-role key; missing sources stay distinct."""
    signature = canonical_config_signature(config_delta, family_defaults(family))
    profile = "recorded" if source_recorded else "unrecorded"
    role = json.dumps(refilter_role, separators=(",", ":"))
    return f"{profile}:{family}:{role}:{signature}"


def candidate_route_component_key(candidate, family: str | None=None) -> str:
    """Project one recorded action without consulting a mutable method registry."""
    family = family or getattr(candidate, 'method_family', None)
    if not family:
        raise ValueError('A method family is required for an unrecorded action')
    return route_component_key(family, getattr(candidate, 'config_delta', None), source_recorded=candidate is not None, refilter_role=infer_refilter_role(candidate))


def route_role_label(
    action_family: str,
    *,
    refilter_role: str | None = None,
    canonical_refilter_gpu_h: float = 0.0,
    scope: str = "route",
) -> str:
    """Human-facing role label for route rows.

    Backend family names are execution details; route_role is the scientific
    action/accounting role shown to the Planner and audit logs.
    """
    if scope == "family":
        if action_family == "structure_refilter":
            return "af2_refilter_family_rollup"
        if is_design_redesign(action_family):
            return "sequence_redesign_family_rollup"
        return "generator_family_rollup"
    if action_family == "structure_refilter":
        if refilter_role == PARENT_MODEL_REFOLD:
            return "af2_parent_model_refold"
        if refilter_role == CANONICAL_SCORE_CONVERSION:
            return "af2_score_conversion"
        return "af2_refilter"
    if is_design_redesign(action_family):
        return (
            "sequence_redesign_with_af2_score_conversion"
            if canonical_refilter_gpu_h > 0 else "sequence_redesign"
        )
    return (
        "generator_with_af2_score_conversion"
        if canonical_refilter_gpu_h > 0 else "generator"
    )


def _route_identity_for_record(r: ResultRecord, *, by_result_id: dict[str, ResultRecord], spawning_actions: dict[str, ActionCandidate], sources: RouteSources | None = None) -> RouteIdentity:
    """Lineage-aware route identity for cost/SU attribution.

    For a direct generator route this uses its recorded method/config identity. For
    canonical AF2 score-conversion it resolves to the upstream generator route.
    For sequence redesign (e.g. proteinmpnn_redesign) it preserves both the original root generator and
    the MPNN action, so Complexa->MPNN and BindCraft->MPNN are learned as
    distinct routes while SU is still counted once globally.
    """
    role = _refilter_role_for_record(r, spawning_actions=spawning_actions)
    gen = (sources.generating(r) if sources is not None else
           resolve_generating_record(r, by_result_id=by_result_id, spawning_actions=spawning_actions))
    gen_ac = spawning_actions.get(gen.result_id)
    action_family = gen.method_family
    operator_id = None
    action_cfg = dict(gen_ac.config_delta or {} if gen_ac is not None else {})
    root = gen
    root_ac = gen_ac
    parent_strategy_key: str | None = None
    parent_id = gen_ac.parent_result_id if gen_ac is not None else None
    if parent_id and parent_id in by_result_id:
        parent = by_result_id[parent_id]
        root = (sources.generating(parent) if sources is not None else
                resolve_generating_record(parent, by_result_id=by_result_id, spawning_actions=spawning_actions))
        root_ac = spawning_actions.get(root.result_id)
        root_family_tmp = root.method_family
        parent_strategy_key = 'route::' + candidate_route_component_key(root_ac, root_family_tmp)
    root_family = root.method_family
    root_comp = candidate_route_component_key(root_ac, root_family)
    action_comp = candidate_route_component_key(gen_ac, action_family)
    strategy_key = f'route::{action_comp}' if root_comp == action_comp else f'route::{root_comp}->{action_comp}'
    scoring_family = None
    if r.method_family == 'structure_refilter' and role == CANONICAL_SCORE_CONVERSION:
        scoring_family = 'structure_refilter'
    elif r.method_family == 'structure_refilter' and role == PARENT_MODEL_REFOLD:
        scoring_family = 'structure_refilter'
    return {'strategy_key': strategy_key, 'root_family': root_family, 'action_family': action_family, 'scoring_family': scoring_family, 'operator_id': operator_id, 'config_signature': canonical_config_signature(action_cfg, family_defaults(action_family)), 'config_delta': action_cfg, 'parent_strategy_key': parent_strategy_key, 'refilter_role': role}

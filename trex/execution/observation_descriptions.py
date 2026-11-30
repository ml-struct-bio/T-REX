"""Small observation cards derived from execution inputs, not new evaluation policy.

Outside qualification-pinned evaluator sources: presentation cannot grant execution.
"""
from __future__ import annotations

from ..observations import protocols


def describe(adapter, protocol_id, config):
    spec = protocols.spec(protocol_id)
    kind = spec["kind"]
    out = {"credit": "advisory_only; experimental endpoints unmeasured"}
    if kind == "complex_prediction":
        from ..observations.requests import _r_sample_plan
        seeds, models = _r_sample_plan(spec, config)
        # The frozen predictor conditioning (Protenix/Boltz-2 use a target MSA), not always sequence-only.
        conditioning = (spec.get("predictor") or {}).get("conditioning")
        out.update(
            question=("Does sequence-only multichain prediction support the designed pose? Not pH or affinity."
                      if conditioning in (None, "sequence_only") else
                      f"Does independent multichain prediction ({conditioning}) support the designed pose? "
                      "Not pH or affinity."),
            sample_plan={"models": models, "seeds": seeds,
                         "predictions_per_attempt": len(models) * len(seeds) * spec.get('samples_per_seed', 1)},
        )
        if spec.get('samples_per_seed', 1) > 1:
            out['sample_plan'].update(samples_per_seed=spec['samples_per_seed'],
                                     sample_meaning='Native confidence-ranked poses of one molecule, not independent designs or SU')
    elif kind == 'mouse_refold':
        from ..af2_protocol import effective_refilter_protocol
        evaluator = effective_refilter_protocol(spec["evaluator"].get("af2_protocol", "af2_refold"))
        out.update(
            question="Same-sequence mouse target compatibility; not measured cross-reactivity or pH response.",
            sample_plan={"models": evaluator["model_names"], "seeds": [spec["evaluator"]["seed"]],
                         "recycles": evaluator["num_recycles"], "predictions_per_attempt": 1},
        )
    elif kind == "energy_decomposition":
        out["question"] = "Read existing Proton conditional-gap decomposition; not binding free energy."
    if spec.get('target_input') == 'protocol.target_panel':
        from ..observations.target_panel import panel_view
        panel = config['target_panel']
        out.update(question='How does the same binder compare across the authored target states under matched model/seed settings?',
                   target_panel=panel_view(panel))
        out['sample_plan']['predictions_per_attempt'] *= len(panel['states'])
        out['sample_plan']['target_states'] = [state['id'] for state in panel['states']]
    cap = protocols.attempt_cap_s(adapter, protocol_id, config)
    attempts = spec.get("attempts", {}).get("max_attempts", 1)
    out["cost"] = {
        "basis": "reservation ceiling for one request including retry allowance; not measured cost",
        "per_attempt_gpu_h": None if cap is None else cap / 3600,
        "max_attempts": attempts,
        "request_reserved_gpu_h": None if cap is None else cap * attempts / 3600,
    }
    return out


def describe_canonical_L(adapter):
    """Card of the campaign af2_refold protocol (tail admission or alternate-pose AF2)."""
    from .tranches import MAX_ATTEMPTS
    cap = adapter.config.get("canonical_evaluation_attempt_cap_s")
    per_attempt = (cap / 3600 if not isinstance(cap, bool) and isinstance(cap, (int, float)) and cap > 0
                   else None)
    problem = protocols.execution_adapter_problem("observation_af2")
    return {
        "credit": ("canonical primary evaluation for an unclaimed tail sequence; an alternate "
                   "pose of an already claimed sequence is advisory only; experimental endpoints unmeasured"),
        "question": ("Canonical AF2 evaluation of a not yet evaluated final, or the same sequence on another pose under "
                     "the canonical protocol (never replaces the primary evaluation, never strict/SU)."),
        "alternate_pose": {"execution": "observation_af2", "executable": problem is None,
                           "unavailable_reason": problem},
        "cost": {"basis": "reservation ceiling for one request including retry allowance; not measured cost",
                 "per_attempt_gpu_h": per_attempt, "max_attempts": MAX_ATTEMPTS,
                 "request_reserved_gpu_h": None if per_attempt is None else per_attempt * MAX_ATTEMPTS},
    }


def annotate(adapter, view):
    configs = protocols.configured(adapter)
    for pid, entry in view.items():
        if entry.get("kind") == "af2_refold":
            if entry.get("registered") and not entry.get("unavailable_reason"):
                entry["observation_card"] = describe_canonical_L(adapter)
            continue
        if not entry.get("registered"):
            continue
        try:
            entry["observation_card"] = describe(adapter, pid, configs[pid])
        except (KeyError, TypeError, ValueError) as exc:
            # Do not invent a sample plan/cost; request validation remains authoritative.
            entry["observation_card"] = {"status": "description_unavailable", "reason": str(exc)[:160]}
    return view

"""Registered action families, supported settings, resource classes, and availability.

Candidate construction and selection share this registry. Preflight is performed at
campaign setup rather than on every planning cycle.
"""

from __future__ import annotations

from .methods.cards import domains_for as _method_domains, domain as _method_domain, budget_table as _method_budget_table

from dataclasses import dataclass, field, replace
import math
import os
from typing import Any, Callable, Literal, Tuple, Union


from .methods.capability import (
    Availability,
    Capability,
    FamilyRole,
    ParamRange,
    _allowed_category,
    _numeric_param_value,
)


def validate_config_delta(
    capability: "Capability", config_delta: dict[str, object]
) -> tuple[bool, list[str]]:
    """Validate parameter ranges, allowed values, and the per-job evaluation budget.

    Return (ok, reasons), with an empty reasons list when all checks pass.
    """
    reasons: list[str] = []
    normalized = dict(config_delta or {})
    for k, v in (config_delta or {}).items():
        rng = capability.allowed_params.get(k)
        if rng is None:
            reasons.append(f"unknown_param:{k}")
            continue
        if isinstance(rng, tuple) and len(rng) == 2:
            lo, hi = rng
            try:
                fv = _numeric_param_value(capability, k, v)
            except ValueError as exc:
                reasons.append(str(exc))
                continue
            normalized[k] = fv
            if not (lo <= fv <= hi):
                reasons.append(f"out_of_range:{k}={v} not in [{lo},{hi}]")
        elif isinstance(rng, list):
            if not _allowed_category(v, rng):
                reasons.append(f"not_allowed_value:{k}={v} not in {rng}")
        else:
            reasons.append(f"bad_range_spec:{k}")

    # (2) Eval-budget guardrail
    if reasons:
        return False, reasons
    budget = compute_eval_budget(capability.family, normalized)
    cap = eval_budget_cap(capability.family)
    if budget > cap:
        reasons.append(f"eval_budget_exceeded:family={capability.family} "
                        f"budget={budget} > cap={cap} "
                        f"(nsteps×nsamples×beam_width×n_branch or family equivalent)")

    return (len(reasons) == 0, reasons)


# Per-job evaluation-budget limits.

# Per-launch evaluation caps bound search expansion.
DEFAULT_EVAL_BUDGET_CAP: int = 32_768

# Per-family limits use workload settings, not measured GPU time.
EVAL_BUDGET_CAP_PER_FAMILY: dict[str, int] = _method_budget_table('cap', ('complexa_beam', 'complexa_best_of_n', 'complexa_fk_steering', 'complexa_mcts', 'proteinmpnn_redesign', 'structure_refilter'))


# Match the executor default when a setting is omitted: the pinned native
# binder_generate.yaml values (best_of_n replicas 2 :57, mcts n_simulations 20 :73;
# trex.methods.official_defaults).
EVAL_BUDGET_DEFAULTS_PER_FAMILY: dict[str, dict[str, int]] = _method_budget_table('defaults', ('complexa_beam', 'complexa_fk_steering', 'complexa_best_of_n', 'complexa_mcts', 'proteinmpnn_redesign', 'structure_refilter'))

EVAL_BUDGET_FORMULA_PER_FAMILY: dict[str, str] = _method_budget_table('display_formula', ('complexa_beam', 'complexa_fk_steering', 'complexa_best_of_n', 'complexa_mcts', 'proteinmpnn_redesign', 'structure_refilter'))


def eval_budget_cap(family: str) -> int:
    return EVAL_BUDGET_CAP_PER_FAMILY.get(family, DEFAULT_EVAL_BUDGET_CAP)


def _eval_budget_formula(family: str) -> str | None:
    return EVAL_BUDGET_FORMULA_PER_FAMILY.get(family)


def _eval_budget_defaults(family: str) -> dict[str, int]:
    if (family in {"complexa_best_of_n", "complexa_mcts"}
            and os.environ.get("TREX_OFFICIAL_BINDER_DEFAULTS", "0") != "1"):
        from .campaign_profiles import goal_profile
        goal_profile()  # profile validation: raises on an unsupported value
    if family in EVAL_BUDGET_DEFAULTS_PER_FAMILY:
        return EVAL_BUDGET_DEFAULTS_PER_FAMILY[family]
    if family.startswith("complexa_"):
        return EVAL_BUDGET_DEFAULTS_PER_FAMILY["complexa_beam"]
    return {}


def _int_param(config_delta: dict[str, object], key: str, default: int) -> int:
    value = config_delta.get(key, default)
    number = float(value)
    if isinstance(value, bool) or not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"non_integer_budget_param:{key}={value}")
    return int(number)


def _model_names_count(config_delta: dict[str, object], default: str) -> int:
    value = config_delta.get("model_names", default)
    if not isinstance(value, str):
        return 1
    names = [x.strip() for x in value.split(",") if x.strip()]
    return max(1, len(names))


def compute_eval_budget(family: str, config_delta: dict[str, object] | None) -> int:
    """Compute the per-launch eval budget for a given family + config_delta.

    For Complexa search families:
      budget = nsteps × nsamples × beam_width × n_branch
    For MCTS: budget = nsteps × nsamples × n_simulations
    For ProteinMPNN: budget = num_seq_per_target
    For refilters: budget = model/sample count × recycle/step count
    For plugin families: budget = product of the adapter's budget parameters
    """
    cd = config_delta or {}
    defaults = _eval_budget_defaults(family)
    g = lambda k, default: _int_param(cd, k, defaults.get(k, default))  # noqa: E731
    if family.startswith("complexa_"):
        if family == "complexa_mcts":
            return g("nsteps", 400) * g("nsamples", 4) * g("n_simulations", 20)
        if family == "complexa_best_of_n":
            return g("nsteps", 400) * g("nsamples", 4) * g("replicas", 2)
        # beam-family default
        return (g("nsteps", 400) * g("nsamples", 4)
                * g("beam_width", 4) * g("n_branch", 4))
    if family == "proteinmpnn_redesign":
        return g("num_seq_per_target", 8)
    if family == "structure_refilter":
        return _model_names_count(
            cd, "model_1_multimer_v3") * g("num_recycles", 3)
    # TREX_STANDALONE_EXTENSION_BEGIN: multiplicative work-unit contract.
    # Adapter metadata is installed before an extension family becomes
    # feasible. Built-in families return above, so their frozen accounting is
    # unchanged.
    if family in EVAL_BUDGET_DEFAULTS_PER_FAMILY:
        budget = 1
        for key, default in EVAL_BUDGET_DEFAULTS_PER_FAMILY[family].items():
            budget *= max(1, g(key, int(default)))
        return budget
    # TREX_STANDALONE_EXTENSION_END
    # Unknown family: be conservative, return cap so it gets rejected
    return DEFAULT_EVAL_BUDGET_CAP + 1


@dataclass(frozen=True)
class CapabilityRegistry:
    capabilities: dict[str, Capability]

    def get(self, family: str) -> Capability | None:
        return self.capabilities.get(family)

    def is_available(self, family: str) -> bool:
        c = self.capabilities.get(family)
        return c is not None and c.availability == "available"

    def feasible_families(self) -> list[str]:
        return [f for f, c in self.capabilities.items() if c.availability == "available"]


def default_registry(
    *,
    runtime_bucket_id: str = "rb_default",
    unavailable: tuple[str, ...] = (),
) -> CapabilityRegistry:
    """Construct the capability registry; callers can mark backends unavailable after
    preflight.

    Compatibility view: built-in definitions come from
    ``builtin_capabilities``, plugins from the cached ``trex.backends`` discovery.
    ``trex.methods.registry.MethodRegistry`` reads the same helpers without the
    global budget injection below, which only this module's eval-budget guardrail uses.
    """
    caps = builtin_capabilities(runtime_bucket_id=runtime_bucket_id, unavailable=unavailable)
    # TREX_STANDALONE_EXTENSION_BEGIN: additive operator-installed backends.
    # No adapter is loaded in the publication configuration. Collisions with a
    # built-in family fail closed rather than replacing frozen behavior.
    from .backend_extensions import load_backend_adapters

    adapters = load_backend_adapters()
    install_extension_budget_metadata(adapters)
    caps = apply_plugin_search_profile(merge_extension_capabilities(caps, adapters))
    # TREX_STANDALONE_EXTENSION_END
    return CapabilityRegistry(capabilities=caps)


def install_extension_budget_metadata(adapters) -> None:
    """Expose adapter work-unit bounds to the existing deterministic guardrail."""

    for family, adapter in adapters.items():
        EVAL_BUDGET_CAP_PER_FAMILY[family] = adapter.eval_budget_cap
        EVAL_BUDGET_DEFAULTS_PER_FAMILY[family] = dict(adapter.budget_defaults)
        EVAL_BUDGET_FORMULA_PER_FAMILY[family] = adapter.budget_formula


def merge_extension_capabilities(caps: dict[str, Capability], adapters) -> dict[str, Capability]:
    """Append plugin capabilities in discovery order; a built-in collision fails closed."""
    merged = dict(caps)
    for family, adapter in adapters.items():
        if family in merged:
            raise ValueError(
                f"backend extension {family!r} collides with a built-in family"
            )
        merged[family] = adapter.capability
    return merged


def apply_plugin_search_profile(caps: dict[str, Capability]) -> dict[str, Capability]:
    """Campaign search-profile bounds for plugin families (TREX_METHOD_SEARCH_PROFILE)."""
    caps = dict(caps)
    if os.environ.get("TREX_METHOD_SEARCH_PROFILE", "") == "core_method_search":
        plugin_ranges = {
            "bindcraft2": {
                "sequence_candidates": (10.0, 10.0),
                "target_length_min": (60.0, 120.0),
                "target_length_max": (90.0, 150.0),
                "number_of_final_designs": (1.0, 4.0),
            },
            "pxdesign": {"num_samples": (4.0, 16.0)},
            "rfdiffusion3": {
                "num_samples": (1.0, 4.0),
                "sampler_preset": ["binder_recommended", "step_2p5", "step_3p5",
                                   "gamma_0p1", "gamma_0p3"],
            },
            "esmfold2_full": {"critic_usage": ["evaluation_only"],
                              "num_evaluations": (1.0, 1.0)},
        }
        for family, ranges in plugin_ranges.items():
            cap = caps.get(family)
            if cap is not None:
                if not set(ranges).issubset(cap.allowed_params):
                    raise ValueError(f"target-frame search profile mismatches {family} capability")
                caps[family] = replace(cap, allowed_params=ranges)
    return caps


def builtin_capabilities(
    *,
    runtime_bucket_id: str = "rb_default",
    unavailable: tuple[str, ...] = (),
) -> dict[str, Capability]:
    """Built-in family capabilities only: no plugin import and no global mutation."""
    # Allowed settings for the four supported Complexa search families.


    LOCAL_PARAMS = _method_domains(('complexa_beam', 'complexa_best_of_n', 'complexa_fk_steering', 'complexa_mcts', 'proteinmpnn_redesign', 'structure_refilter'))
    # Campaign-scoped search policy: generic methods above remain unchanged.
    # target-frame production fixes canonical AF2 and varies interpretable Complexa axes.
    if os.environ.get("TREX_METHOD_SEARCH_PROFILE", "") == "core_method_search":
        LOCAL_PARAMS["structure_refilter"] = _method_domain('structure_refilter', 'core_method_search')
        LOCAL_PARAMS["complexa_beam"] = _method_domain('complexa_beam', 'core_method_search')

    caps: dict[str, Capability] = {
        "complexa_beam": Capability(
            family="complexa_beam",
            default_operator_id="complexa_beam_default",
            default_lane_id="complexa_beam",
            default_cost_class="standard",
            runtime_bucket_id=runtime_bucket_id,
            availability="available",
            allowed_params=LOCAL_PARAMS["complexa_beam"],
            notes="Flow-based generation with noisy sampling; beam search keeps the top-k reward-ranked branches at each checkpoint. Branch generation is stochastic; survivor selection is top-k.",
        ),
        "complexa_best_of_n": Capability(
            family="complexa_best_of_n",
            default_operator_id="complexa_best_of_n_default",
            default_lane_id="complexa_best_of_n",
            default_cost_class="standard",
            runtime_bucket_id=runtime_bucket_id,
            availability="available",
            allowed_params=LOCAL_PARAMS["complexa_best_of_n"],
            notes="best-of-n: replicas independent samples, take the best.",
        ),
        "complexa_fk_steering": Capability(
            family="complexa_fk_steering",
            default_operator_id="complexa_fk_steering_default",
            default_lane_id="complexa_fk_steering",
            default_cost_class="standard",
            runtime_bucket_id=runtime_bucket_id,
            availability="available",
            allowed_params=LOCAL_PARAMS["complexa_fk_steering"],
            notes="Flow-based generation; FK resamples branches with replacement using probabilities softmax(reward / temperature). Lower temperature concentrates resampling on higher rewards; it is not reward-gradient steering.",
        ),
        "complexa_mcts": Capability(
            family="complexa_mcts",
            default_operator_id="complexa_mcts_default",
            default_lane_id="complexa_mcts",
            default_cost_class="extended",  # MCTS is expensive
            runtime_bucket_id=runtime_bucket_id,
            availability="available",
            allowed_params=LOCAL_PARAMS["complexa_mcts"],
            notes="MCTS: tree search over flow-based generation trajectories. High compute.",
        ),
        "proteinmpnn_redesign": Capability(
            family="proteinmpnn_redesign",
            default_operator_id="interface_redesign",
            default_lane_id="proteinmpnn_redesign",
            default_cost_class="low",
            runtime_bucket_id=runtime_bucket_id,
            availability="available",
            allowed_params=LOCAL_PARAMS["proteinmpnn_redesign"],
            role="seq_redesign",
            requires_parent_pdb=True,
            outputs_diagnostic_only=True,  # no scoring; refold via AF2 chain
            notes="Fixed-backbone conditional sequence redesign of the identified binder chain; target sequence remains fixed. Requires a concrete parent complex, then canonical AF2 and required independent evaluation. Descendants share parent geometry and are not independent generator trials. ProteinMPNN likelihood is not affinity or pH selectivity.",
        ),
        # structure_refilter is an AF2 RE-SCORER, NOT a generator. The same
        # backend has two explicit roles in ActionCandidate.refilter_role:
        # canonical_score_conversion (automatic scoring after diagnostic
        # generators; system chain_refilter lane; SU credit resolves upstream)
        # and parent_model_refold (intentional LLM-selected parent-bound AF2
        # retry/refinement; consumes normal E/R/E budget). Never treat the
        # backend family itself as a de-novo productive generator.
        "structure_refilter": Capability(
            family="structure_refilter",
            default_operator_id="af2_consensus",
            default_lane_id="structure_refilter",
            default_cost_class="low",
            runtime_bucket_id=runtime_bucket_id,
            availability="available",
            allowed_params=LOCAL_PARAMS["structure_refilter"],
            role="refilter",
            requires_parent_pdb=True,
            outputs_diagnostic_only=False,  # AF2-calibrated, feeds strict_success
        ),
    }
    # All 4 complexa_* families share the same role metadata (de-novo
    # generator, no parent needed). Their af2folding reward CSV is canonical
    # AF2-Multimer verifier output, so they mint strict/SU directly.
    from .campaign.runtime.timeouts import (
        COMPLEXA_REFINEMENT_MAX_EXTENSION_FACTOR,
        COMPLEXA_REFINEMENT_PROGRESS_WINDOW_S,
        HARD_CEILING_S,
        complexa_refinement_extension_enabled,
    )
    from .execution.adaptive_progress import AdaptiveTimeoutConfig
    adaptive_timeout = AdaptiveTimeoutConfig.from_environment()
    refinement_extension = complexa_refinement_extension_enabled(adaptive_timeout.enabled)

    for fam in ("complexa_beam", "complexa_best_of_n",
                 "complexa_fk_steering", "complexa_mcts"):
        timeout_note = (
            f" Worker hard ceiling is {HARD_CEILING_S[fam]} seconds per launch. "
            "The search-work budget excludes AF2 sequence-refinement cost. "
            "sequence_hallucination refines finalists serially before final reward "
            "CSV output; increasing finalist count or greedy effort can hit the "
            "ordinary ceiling without scoreable results. When completed-refinement "
            f"markers advance within {COMPLEXA_REFINEMENT_PROGRESS_WINDOW_S} seconds, "
            "the worker may continue up to "
            f"{COMPLEXA_REFINEMENT_MAX_EXTENSION_FACTOR:g} times the ordinary ceiling; "
            "stalled or non-refining jobs are still stopped at the ordinary ceiling."
        ) if refinement_extension else (
            # Ordinary hard ceiling (no refinement extension opt-in).
            f" Worker hard ceiling is {HARD_CEILING_S[fam]} seconds per launch. "
            "The search-work budget excludes AF2 sequence-refinement cost. "
            "sequence_hallucination refines finalists serially before final reward "
            "CSV output; increasing finalist count or greedy effort can hit the "
            "ceiling without scoreable results."
        )
        if adaptive_timeout.enabled:
            timeout_note = (
                f" Ordinary timeout threshold is {HARD_CEILING_S[fam]} seconds. "
                "Durable, valid AF2 evaluations during search can earn bounded extra "
                "time even when sequence refinement is disabled. Current maximum "
                f"extension is {adaptive_timeout.max_extension_s:g} seconds, with a "
                f"{adaptive_timeout.stale_s:g}-second completed-score freshness limit "
                "and the campaign deadline enforced. Final result CSV is written "
                "after search/refinement completes; missing final output does not "
                "by itself establish a stalled worker or poor method quality. "
                "The search-work product cap is an admission bound, not a runtime "
                "estimate or a guarantee of finishing. AF2 search scoring itself "
                "can dominate runtime before any refinement starts."
            )
        caps[fam] = Capability(
            family=caps[fam].family,
            default_operator_id=caps[fam].default_operator_id,
            default_lane_id=caps[fam].default_lane_id,
            default_cost_class=caps[fam].default_cost_class,
            runtime_bucket_id=caps[fam].runtime_bucket_id,
            availability=caps[fam].availability,
            notes=caps[fam].notes + timeout_note + (
                " filter_samples_limit applies AFTER refinement and reward scoring; "
                "it does not limit the number of samples refined. Best-of-N refines "
                "nsamples * replicas finals; Beam/FK refine nsamples * beam_width finals. "
                "For example nsamples=4, replicas=4, filter_samples_limit=4 still "
                "requires 16 refinements. Extra lookahead refinement, when configured "
                "natively, is additional work. Completed refinement checkpoints are "
                "unevaluated recovery artifacts, not SU or final-filter results. "
                "With adaptive timeout enabled, persisted completions allow a next-sample "
                "gap of max(30 min, min(ordinary ceiling, 1.25 * observed completion interval)); "
                "the original 2x refinement ceiling and campaign deadline still apply."
            ),
            allowed_params=caps[fam].allowed_params,
            role="generator",
            requires_parent_pdb=False,
            outputs_diagnostic_only=False,
        )
    for u in unavailable:
        caps[u] = Capability(
            family=u,
            default_operator_id=f"{u}_default",
            default_lane_id=u,
            default_cost_class="standard",
            runtime_bucket_id=None,
            availability="unavailable",
            notes="capability_unavailable: weights/databases not staged in this environment",
        )
    integer_keys = frozenset({
        "beam_width", "n_branch", "nsamples", "nsteps", "batch_size", "replicas",
        "n_simulations", "n_greedy_iters", "filter_samples_limit", "num_seq_per_target",
        "num_recycles", "max_trajectories", "target_length_min", "target_length_max",
        "soft_iterations", "hard_iterations", "greedy_iterations", "num_seqs",
    })
    caps = {name: replace(cap, integer_params=integer_keys.intersection(cap.allowed_params))
            for name, cap in caps.items()}
    return caps

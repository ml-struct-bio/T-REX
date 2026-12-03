"""Explicit execution settings; independent of the chosen decision model."""
from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from copy import deepcopy
from ..campaign_profiles import CANONICAL_OBSERVATION_PROFILES, STRUCTURAL_GOAL_PROFILE, STRUCTURAL_DEFAULT_PROFILE
from ..methods.official_defaults import DEFAULT_COMPLEXA_REWARD_CONTRACT








def validate_worker_timeouts(value) -> None:
    """Validate timeout overrides without parsing unrelated campaign settings."""
    import re
    if not isinstance(value, dict) or len(value) > 32:
        raise ValueError("execution.worker_timeout_s must be a bounded family-to-seconds mapping")
    for family, seconds in value.items():
        if (not isinstance(family, str) or not re.fullmatch(r"[a-z][a-z0-9_]{1,63}", family)
                or isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds) or not 60 <= seconds <= 604800):
            raise ValueError("worker_timeout_s requires valid family names and finite 60..604800 second limits")


def require_simple_controller(evaluation_policy, config_path, *, task_portfolio=False) -> str:
    """Reject execution inputs that would select an engine other than the T-REX controller."""
    if task_portfolio:
        raise ValueError(
            "Only the T-REX controller executes campaigns; policy.mode=task_portfolio (TREX_POLICY_MODE) "
            "cannot execute. Supply an authored T-REX controller campaign instead."
        )
    if evaluation_policy != "sequence_evaluation_batches":
        raise ValueError(
            "Only the T-REX controller executes campaigns; execution.evaluation_policy (TREX_EVALUATION_POLICY) "
            "must be sequence_evaluation_batches with an explicit execution.tranche_config_path (TREX_TRANCHE_CONFIG). "
            "Prepare the authored campaign with `trex prepare`; missing "
            "budget and scoring settings are not inferred."
        )
    if not isinstance(config_path, str) or not config_path.strip():
        raise ValueError(
            "Only the T-REX controller executes campaigns; execution.tranche_config_path (TREX_TRANCHE_CONFIG) "
            "must name an explicit prepared controller configuration. Prepare the "
            "authored campaign with `trex prepare`."
        )
    return config_path


def require_simple_controller_environment(environ=None) -> str:
    """Validate the environment entry without filling in execution settings."""
    values = os.environ if environ is None else environ
    return require_simple_controller(
        values.get("TREX_EVALUATION_POLICY"),
        values.get("TREX_TRANCHE_CONFIG"),
        task_portfolio=values.get("TREX_POLICY_MODE") == "task_portfolio",
    )


@dataclass(frozen=True)
class ExecutionConfig:
    cleanup_reserve_s: float = 120.0
    bindcraft_memory_fraction: float = 0.90
    complexa_max_batch_size: int | None = None
    preserve_planner_scientific_params: bool = False
    official_binder_defaults: bool = False
    bindcraft2_settings_mode: str = "inherit"
    allow_partial_binder_dispatch: bool = False
    require_esmfold2: bool = False
    diagnostic_credit: str = "legacy"
    af2_protocol: str = "af2_refold"
    canonical_observation_profile: str = STRUCTURAL_DEFAULT_PROFILE
    structural_diversity_profile: str = "tm_score_0_6"
    assessment_profile: str = "legacy"
    context_profile: str = "legacy"
    output_profile: str = "legacy"
    reference_profile: str = "full_refs"
    context_preset: str | None = None
    execution_example_counts: dict | None = None  # Display selection only; omitted categories use shared defaults.
    evaluation_policy: str = "sequence_evaluation_batches"
    evaluation_tranche_size: int = 16  # Campaign YAML owns the selected value.
    evaluation_tail_policy: str = "automatic"
    strict_thresholds: dict | None = None
    proton_parent_criteria: dict | None = None  # Tool input floor; never changes strict/SU credit.
    proton_design: dict | None = None  # Native author-example settings, resolved at prepare.
    arcrefine: dict | None = None  # Explicit native overrides; omission uses upstream defaults.
    lease_overrun_policy: str = 'budget_only'
    # None (default): reserve each evaluation attempt at its cap (worst case). 'measured':
    # reserve nothing until 8 attempts have finished, then their measured 95th percentile.
    evaluation_reservation: str | None = None
    evaluator_canary: dict | None = None
    automatic_observation: dict | None = None
    tranche_config_path: str | None = None
    campaign_goal_profile: str = STRUCTURAL_GOAL_PROFILE
    information_profile: str = "structural_task_aware"
    planner_card_profile: str = "hypothesis_cards"
    controller_policy: str = "llm_adaptive"
    adaptive_timeout: dict = field(default_factory=dict)
    worker_timeout_s: dict = field(default_factory=dict)
    binder_length_limits: list[int] | None = None
    # Explicit generator length request ([lo, hi] or {"default"|family: [lo, hi]}).
    # Distinct from the campaign search domain above.
    binder_length_request: list[int] | dict | None = None
    complexa_reward_contract: str = DEFAULT_COMPLEXA_REWARD_CONTRACT
    # Initial default of complexa_mcts when the Planner omits a setting.
    # native_generic = the pinned binder_generate.yaml MCTS config (target-frame unchanged);
    # paper_app_i4_v1 = the Proteina-Complexa App. I.4 MCTS recipe (needs confidence_reward).
    complexa_mcts_initial_default: str = "native_generic"
    # Hotspot anchor of sequence-only families (ESMFold2-design) per site, e.g. ["C82"].
    # None keeps the default first-chain rule. Structure-conditioned families keep the full hotspot list.
    sequence_only_hotspots: list[str] | None = None

    @classmethod
    def parse(cls, value):
        if not isinstance(value, dict) or set(value) - set(cls.__dataclass_fields__):
            raise ValueError("execution must contain only supported execution settings")
        from ..context_profiles import resolve_preset
        result = cls(**resolve_preset(deepcopy(value)))
        if result.campaign_goal_profile == "legacy":
            from ..campaign_profiles import LEGACY_GOAL_PROFILE_REMOVED
            raise ValueError(LEGACY_GOAL_PROFILE_REMOVED)
        from ..execution_example_config import execution_example_counts
        execution_example_counts(result.execution_example_counts)
        if not isinstance(result.adaptive_timeout, dict):
            raise ValueError("execution.adaptive_timeout must be a mapping")
        if result.tranche_config_path is not None and (
                not isinstance(result.tranche_config_path, str) or not result.tranche_config_path.strip()):
            raise ValueError("execution.tranche_config_path must be a nonempty path or null")
        if result.strict_thresholds is not None:
            from ..evaluation_policy import resolve
            resolve(result.canonical_observation_profile, result.strict_thresholds)
            if result.evaluation_policy != 'sequence_evaluation_batches':
                raise ValueError('strict_thresholds requires the canonical sequence_evaluation_batches policy')
        from ..proton.parent_policy import criteria
        criteria(result.proton_parent_criteria)
        if result.proton_design is not None:
            if (not isinstance(result.proton_design, dict)
                    or set(result.proton_design) - {'native_parameters', 'center_compositions'}):
                raise ValueError('execution.proton_design accepts native_parameters and center_compositions')
            from ..proton.profiles import official_profile
            official_profile('low_pH_ON', **result.proton_design)
        if result.arcrefine is not None:
            if not isinstance(result.arcrefine, dict) or set(result.arcrefine) - {'native_parameters'}:
                raise ValueError('execution.arcrefine accepts native_parameters')
            from ..arcrefine_input import validate_native_parameters
            validate_native_parameters(result.arcrefine.get('native_parameters', {}))
        if result.lease_overrun_policy not in {'budget_only', 'operator_acknowledgement'}:
            raise ValueError('Unknown lease_overrun_policy')
        if result.evaluation_tail_policy not in ("automatic", "supervisor"):
            raise ValueError("execution.evaluation_tail_policy must be automatic or supervisor")
        if result.evaluation_reservation not in {None, 'cap', 'measured'}:
            raise ValueError("execution.evaluation_reservation must be 'cap' or 'measured'")
        if result.evaluator_canary is not None:
            from ..execution.tranche_controller import _config_options
            _config_options({'evaluator_canary':result.evaluator_canary})
        from ..observations.automatic import AutomaticObservationPolicy
        AutomaticObservationPolicy.parse(result.automatic_observation)
        if type(result.evaluation_tranche_size) is not int or not 1 <= result.evaluation_tranche_size <= 1024:
            raise ValueError("execution.evaluation_tranche_size must be a positive integer in 1..1024 (existing count contract)")
        from ..assessment_memory import validate_profile as validate_assessment_profile
        validate_assessment_profile(result.assessment_profile)
        from ..context_profiles import configured_profile, configured_output_profile, configured_reference_profile
        presentation = {"campaign": {k:getattr(result,k) for k in
                        ("context_profile", "output_profile", "reference_profile")}}
        configured_profile(presentation)
        configured_output_profile(presentation)
        configured_reference_profile(presentation)
        profiles = (result.campaign_goal_profile, result.information_profile, result.planner_card_profile, result.controller_policy)
        if profiles not in {("target_frame_campaign", "target_frame_task_context", "hypothesis_cards", "llm_adaptive"),
                            (STRUCTURAL_GOAL_PROFILE, "structural_task_aware", "hypothesis_cards", "llm_adaptive")}:
            raise ValueError("Campaign goal/context/card/controller profiles must be enabled together")
        # These campaign profiles share one configured structural-diversity threshold.
        required_diversity = {"target_frame_campaign": "tm_score_0_6"}
        required_diversity[STRUCTURAL_GOAL_PROFILE] = "tm_score_0_6"
        if (result.evaluation_policy != "sequence_evaluation_batches"
                or result.structural_diversity_profile != required_diversity[result.campaign_goal_profile]):
            raise ValueError("Campaign reasoning requires sequence tranches and its single-threshold evidence "
                             f"profile ({required_diversity[result.campaign_goal_profile]})")
        from ..campaign_profiles import observation_for_goal
        if result.canonical_observation_profile != observation_for_goal(result.campaign_goal_profile, result.canonical_observation_profile):
            raise ValueError("Campaign and observation target profiles differ")
        if result.binder_length_limits is not None:
            from ..design_contracts import length_range
            length_range(result.binder_length_limits)
        if result.binder_length_request is not None:
            from ..length_policy import parse_request_declaration
            parse_request_declaration(result.binder_length_request)
        from ..methods.official_defaults import COMPLEXA_REWARD_CONTRACTS, PROFILE_SOURCES
        if result.complexa_reward_contract not in COMPLEXA_REWARD_CONTRACTS:
            raise ValueError("Unknown Complexa reward contract")
        if result.complexa_mcts_initial_default not in {"native_generic", *PROFILE_SOURCES}:
            raise ValueError("Unknown execution.complexa_mcts_initial_default")
        required = PROFILE_SOURCES.get(result.complexa_mcts_initial_default, {}).get("requires_reward_contract")
        if required and result.complexa_reward_contract != required:
            raise ValueError(f"execution.complexa_mcts_initial_default {result.complexa_mcts_initial_default} "
                             f"requires complexa_reward_contract {required} (sign-correct pLDDT reward)")
        for name, lower, upper in [("cleanup_reserve_s", 30, 600),
                                   ("bindcraft_memory_fraction", .1, .95)]:
            n = getattr(result, name)
            if isinstance(n, bool) or not isinstance(n, (float, int)) or not math.isfinite(n) or not lower <= n <= upper:
                raise ValueError(f"execution.{name} must be in [{lower}, {upper}]")
        if result.complexa_max_batch_size is not None and (
                type(result.complexa_max_batch_size) is not int or result.complexa_max_batch_size < 1):
            raise ValueError("execution.complexa_max_batch_size must be a positive integer or null")
        if not isinstance(result.preserve_planner_scientific_params, bool):
            raise ValueError("execution.preserve_planner_scientific_params must be boolean")
        if not isinstance(result.official_binder_defaults, bool):
            raise ValueError("execution.official_binder_defaults must be boolean")
        if result.bindcraft2_settings_mode not in {"inherit", "adaptive", "locked"}:
            raise ValueError("execution.bindcraft2_settings_mode must be inherit, adaptive or locked")
        if not isinstance(result.allow_partial_binder_dispatch, bool):
            raise ValueError("execution.allow_partial_binder_dispatch must be boolean")
        if result.af2_protocol not in {"af2_legacy_refold", "af2_refold"}:
            raise ValueError("execution.af2_protocol must be af2_legacy_refold or af2_refold")
        if result.canonical_observation_profile not in {"native_af2", *CANONICAL_OBSERVATION_PROFILES}:
            raise ValueError("Unknown canonical observation profile")
        if result.canonical_observation_profile in CANONICAL_OBSERVATION_PROFILES and result.af2_protocol != "af2_refold":
            raise ValueError("Canonical observations require af2_refold prediction settings")
        if result.structural_diversity_profile not in {"legacy", "tm_score_0_6", "su_tm08_v1"}:
            raise ValueError("Unknown structural diversity profile")
        if result.evaluation_policy not in {"legacy", "sequence_evaluation_batches"}:
            raise ValueError("Unknown evaluation policy")
        if result.canonical_observation_profile in CANONICAL_OBSERVATION_PROFILES and result.evaluation_policy != "sequence_evaluation_batches":
            # Canonical L primary/alternate status (and so strict/SU) exists only
            # through the tranche ledger; the ``legacy`` evaluation policy would leave rows unannotated.
            raise ValueError(f"{result.canonical_observation_profile} requires evaluation_policy sequence_evaluation_batches "
                             "(canonical primary L annotation)")
        if result.evaluation_policy == "sequence_evaluation_batches":
            if result.canonical_observation_profile not in CANONICAL_OBSERVATION_PROFILES:
                raise ValueError("Sequence tranches require a supported canonical observation profile")
            if not isinstance(result.tranche_config_path, str) or not result.tranche_config_path:
                raise ValueError("Sequence tranches require an explicit frozen config path")
            if result.require_esmfold2 or result.adaptive_timeout.get("enabled"):
                raise ValueError("Sequence tranches cannot enable unreserved ESM (execution.require_esmfold2) or "
                                 "execution.adaptive_timeout")
        if not isinstance(result.require_esmfold2, bool):
            raise ValueError("execution.require_esmfold2 must be boolean")
        if result.diagnostic_credit not in {"legacy", "bounded_progress_v1"}:
            raise ValueError("execution.diagnostic_credit must be legacy or bounded_progress_v1")
        import re
        validate_worker_timeouts(result.worker_timeout_s)
        if result.sequence_only_hotspots is not None and (
                not isinstance(result.sequence_only_hotspots, list) or not result.sequence_only_hotspots
                or any(not isinstance(t, str) or not re.fullmatch(r"[A-Za-z0-9][0-9]+[A-Za-z]?", t)
                       for t in result.sequence_only_hotspots)):
            raise ValueError("execution.sequence_only_hotspots must be a nonempty list of chain+residue hotspot tokens")
        from ..execution.adaptive_progress import AdaptiveTimeoutConfig
        AdaptiveTimeoutConfig.from_mapping(result.adaptive_timeout)
        return result

    def authored(self):
        """Reparseable authoring form; derived fields remain in resolved artifacts."""
        from ..context_profiles import PRESENTATION_FIELDS, preset_record
        preset_record(self)
        value = asdict(self)
        if self.context_preset is not None:
            for name in PRESENTATION_FIELDS:
                value.pop(name)
        else:
            value.pop("context_preset")
        return deepcopy(value)

    def environment(self):
        from ..context_profiles import preset_record
        preset_record(self)
        from ..execution.adaptive_progress import AdaptiveTimeoutConfig
        adaptive = AdaptiveTimeoutConfig.from_mapping(self.adaptive_timeout)
        import json
        env = {"TREX_WORKER_TIMEOUT_S": json.dumps(self.worker_timeout_s, sort_keys=True),
               "TREX_CLEANUP_RESERVE_S": str(self.cleanup_reserve_s),
               "TREX_BINDCRAFT_MEMORY_FRACTION": str(self.bindcraft_memory_fraction),
               "TREX_COMPLEXA_MAX_BATCH_SIZE": "" if self.complexa_max_batch_size is None else str(self.complexa_max_batch_size),
               "TREX_PRESERVE_PLANNER_SCIENTIFIC_PARAMS": str(int(self.preserve_planner_scientific_params)),
               "TREX_OFFICIAL_BINDER_DEFAULTS": str(int(self.official_binder_defaults)),
               "TREX_BINDCRAFT2_SETTINGS_MODE": self.bindcraft2_settings_mode,
               "TREX_ALLOW_PARTIAL_BINDER_DISPATCH": str(int(self.allow_partial_binder_dispatch)),
               "TREX_REQUIRE_ESMFOLD2": str(int(self.require_esmfold2)),
               "TREX_DIAGNOSTIC_CREDIT": self.diagnostic_credit,
               "TREX_AF2_PROTOCOL": self.af2_protocol,
               "TREX_CANONICAL_OBSERVATION_PROFILE": self.canonical_observation_profile,
               "TREX_STRUCTURAL_DIVERSITY_PROFILE": self.structural_diversity_profile,
               "TREX_ASSESSMENT_PROFILE": self.assessment_profile,
               "TREX_EVALUATION_POLICY": self.evaluation_policy,
               "TREX_TRANCHE_CONFIG": self.tranche_config_path or "",
               "TREX_CAMPAIGN_GOAL_PROFILE": self.campaign_goal_profile,
               "TREX_INFORMATION_PROFILE": self.information_profile,
               "TREX_PLANNER_CARD_PROFILE": self.planner_card_profile,
               "TREX_CONTROLLER_POLICY": self.controller_policy,
               "TREX_ADAPTIVE_TIMEOUT": str(int(adaptive.enabled))}
        env.update({f"TREX_ADAPTIVE_{k.upper()}": str(v)
                    for k, v in asdict(adaptive).items() if k != "enabled"})
        env["TREX_BINDER_LENGTH_LIMITS"] = (",".join(map(str, self.binder_length_limits))
                                             if self.binder_length_limits is not None else "")
        env["TREX_BINDER_LENGTH_REQUEST"] = (json.dumps(self.binder_length_request, sort_keys=True)
                                             if self.binder_length_request is not None else "")
        env["TREX_COMPLEXA_REWARD_CONTRACT"] = self.complexa_reward_contract
        env["TREX_COMPLEXA_MCTS_DEFAULT"] = self.complexa_mcts_initial_default
        env['TREX_ARCREFINE_PARAMETERS'] = json.dumps((self.arcrefine or {}).get('native_parameters') or {}, sort_keys=True)
        env["TREX_SEQUENCE_ONLY_HOTSPOTS"] = ",".join(self.sequence_only_hotspots or ())
        return env

"""Observation protocols as role=observation MethodSpecs.

``trex.methods.registry`` re-exports these names. They live in this small module,
together with ``OBSERVATION_EXECUTION_PATHS``, so that ``trex.observations.protocols``
does not import method discovery, the campaign prompts and, through them,
controller/LLM code.
"""
from __future__ import annotations

from .spec import EvaluationContract, FrozenMap, InputContract, MethodCollisionError, MethodSpec, ProviderIdentity

# Execution paths wired from a card to verified receipts. Only these observation
# kinds/input forms are advertised. An exact typed input_ref is executed by
# Supervisor evaluate_more.observation_requests (trex.observations); advisory kinds
# also require a registered protocol whose qualification receipt verifies.
OBSERVATION_EXECUTION_PATHS = {"af2_refold": ("generated_descendants", "input_ref"),
                               "mouse_refold": ("input_ref",), "complex_prediction": ("input_ref",),
                               "energy_decomposition": ("input_ref",)}


# Advisory observation protocols (bundle ``observation_protocols_v2``): the
# family whose evaluator each kind runs. This family is checked against the campaign
# allowlist (mouse: the canonical AF2 verifier on the mouse trimer; R: ESMFold2 full;
# interface linkage: the Proton lane's own arm receipts). Labels only; a new kind
# needs an explicit entry.
_ADVISORY_EVALUATOR_FAMILY = {'mouse_refold': "structure_refilter", "complex_prediction": "esmfold2_full",
                              "energy_decomposition": "proton_pottsmpnn_redesign"}
_ADVISORY_INPUT = {'mouse_refold': (True, "exact_design_pose_on_superposed_mouse_trimer"),
                   "complex_prediction": (True, "exact_design_pose_reference_sequence_only_prediction"),
                   "energy_decomposition": (False, "proton_paired_arm_receipt")}


def _advisory_observation_specs() -> dict[str, MethodSpec]:
    """role=observation specs of the registered advisory protocols (optional lanes).

    The frozen bundle (``trex.observations.protocols``) is the data source; this
    registry is the one metadata view. A specification grants no execution: the
    qualification receipt and runtime checks stay in ``trex.observations``.
    """
    from ..campaign_profiles import rmsd_definition
    from ..observations import protocols
    specs = {}
    for protocol_id, body in protocols.bundle()["protocols"].items():
        kind = body["kind"]
        if kind == "af2_refold" or kind not in _ADVISORY_EVALUATOR_FAMILY:
            raise MethodCollisionError(f"observation protocol {protocol_id!r}: kind {kind!r} has no advisory "
                                       "registration (canonical L profiles are registered separately)")
        evaluator = body.get("evaluator") or {}
        axes = body.get("axes_profile")
        requires_pdb, conditioning = _ADVISORY_INPUT[kind]
        if body.get('target_input') == 'campaign.target.mouse':
            conditioning = 'exact_design_pose_on_superposed_mouse_target'
        specs[protocol_id] = MethodSpec(
            family_id=protocol_id, role="observation", method_group=kind, variant=protocol_id,
            provider=ProviderIdentity(kind="observation_protocol", provider="trex.observations.protocols:bundle",
                                      origin="builtin", module="trex.observations.protocols", package_root="trex"),
            inputs=InputContract(requires_parent_pdb=requires_pdb, conditioning=conditioning),
            evaluation=EvaluationContract(
                kind=kind, observation_profile=protocol_id,
                evaluator_family=body.get("evaluator_family", _ADVISORY_EVALUATOR_FAMILY[kind]),
                af2_protocol_id=evaluator.get("af2_protocol"), seed=evaluator.get("seed"),
                rmsd_definition=rmsd_definition(axes) if axes else None,
                input_forms=tuple(OBSERVATION_EXECUTION_PATHS.get(kind, ())),
                evaluation_key_source="trex.observations.identity (request_key; af2/r evaluation keys)",
                execution_family=body.get("execution_family"),
                campaign_observation_profile=body.get("campaign_observation_profile"),
                protocol_spec_sha256=protocols.spec_sha256(protocol_id)),
        )
    return specs


def _observation_specs() -> dict[str, MethodSpec]:
    from ..campaign_profiles import CANONICAL_OBSERVATION_PROFILES, rmsd_definition
    from ..backends.af2 import SEED_ZERO_RULE, canonical_seed_rule
    specs = {}
    for profile in sorted(CANONICAL_OBSERVATION_PROFILES):
        specs[profile] = MethodSpec(
            family_id=profile, role="observation", method_group="af2_refold", variant=profile,
            provider=ProviderIdentity(kind="observation_protocol",
                                      provider="trex.campaign_profiles:CANONICAL_OBSERVATION_PROFILES",
                                      origin="builtin", module="trex.campaign_profiles", package_root="trex"),
            inputs=InputContract(requires_parent_pdb=True, conditioning="exact_design_pose"),
            evaluation=EvaluationContract(
                kind="af2_refold", observation_profile=profile, evaluator_family="structure_refilter",
                # None: a per-candidate seed (the canonical L hash rule) instead of seed 0.
                af2_protocol_id="af2_refold", seed=0 if canonical_seed_rule(profile) == SEED_ZERO_RULE else None,
                rmsd_definition=rmsd_definition(profile),
                input_forms=tuple(OBSERVATION_EXECUTION_PATHS.get("af2_refold", ())),
                evaluation_key_source="trex.execution.tranche_controller (trex.preparation-request.v1)"),
        )
    advisory = _advisory_observation_specs()
    clash = sorted(set(advisory) & set(specs))
    if clash:
        raise MethodCollisionError(f"advisory observation protocol IDs collide with canonical L profiles: {clash}")
    return {**specs, **advisory}


def observation_specs() -> FrozenMap:
    """Every registered observation protocol (canonical L + advisory), without method discovery.

    Cheap and side-effect free; ``MethodRegistry.discover`` uses the same specs.
    """
    return FrozenMap(_observation_specs())

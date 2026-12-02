"""Content-hashed, direction-specific Proton solver/center profiles.

The pinned upstream engine has no "direction" switch: the pinned center token
is the *target* state and ``dep_map[target]`` is its *comparison* set; the
selective energy ``E(target) - mean E(comparison)`` is minimized (paper Eq.5,
p.14 l.575-576; p.15 l.581-583 "The switch direction is set entirely by the
target and comparison tokens"). target-frame (acidic-ON) pins the protonated states;
the low-pH-OFF (neutral-ON / acidic-OFF) direction pins the neutral-pH states.

Each profile is frozen by its content digest. Importing this module verifies
that neither profile drifted; a drift fails closed instead of silently running
a different scientific protocol. Profiles are model-preference hypotheses, not
pH, pKa or binding predictions.
"""
from __future__ import annotations

from copy import deepcopy

from ..identity import digest
from .contracts import (CHECKPOINT_SHA256, ENGINE_SHA256, LAMBDAS, PROTOCOL_ID, SOLVER_SEEDS,
                        UPSTREAM_COMMIT, VOCAB_SHA256, criteria_values, family_centers)

PAPER_SHA256 = "34a5006213620a76ce9d46814741b4ccd68ca662c7e5a7a8639b33f3b7336dca"
SCHEMA = "trex.proton-solver-profile.v1"
ACIDIC_ON_PROFILE_ID = "proton_acidic_on_target_frame"
LOW_PH_OFF_PROTOCOL_ID = "proton_v6_paired_block_low_pH_OFF_v1"
STRUCTURAL_ON_PROFILE_ID = "proton_v6_low_pH_ON_binder_v1"
STRUCTURAL_OFF_PROFILE_ID = "proton_v6_low_pH_OFF_binder_v1"

_UPSTREAM = {"commit": UPSTREAM_COMMIT, "engine_sha256": ENGINE_SHA256,
             "vocab_sha256": VOCAB_SHA256, "checkpoint_sha256": CHECKPOINT_SHA256,
             "vocab": "v6", "token_semantics": "dep_map key = pinned target token; value = comparison set"}


def _acidic_on():
    return {
        "schema": SCHEMA, "profile_id": ACIDIC_ON_PROFILE_ID, "protocol_id": PROTOCOL_ID,
        "observation_profiles": ["canonical_af2_target_aligned"],
        "desired_direction": "low_pH_ON",
        "mechanism_hypothesis": "protonated_center_preference_in_fixed_complex_context",
        "family_tokens": {"H": {"target": "HIS-P", "comparison": ["HIS-S"]},
                          "D": {"target": "ASP-P", "comparison": ["ASP-D"]},
                          "E": {"target": "GLU-P", "comparison": ["GLU-D"]}},
        # Exactly the frozen target-frame criteria; no new key may enter this dict.
        "criteria": criteria_values(),
        "lambdas": list(LAMBDAS), "solver_seeds": list(SOLVER_SEEDS),
        # Target cations next to a center that should favor the protonated
        # bound state work against acidic-ON (paper p.5 l.188-190; p.10 l.349-352).
        "counterdirection_partner_atoms": {"LYS": ["NZ"], "ARG": ["NE", "NH1", "NH2"]},
        "counterdirection_label": "ca_to_target_KR_charged_atom_distance_A",
        "upstream": dict(_UPSTREAM), "paper_sha256": PAPER_SHA256,
        "experimental_pH_selectivity": "unmeasured"}


def _low_ph_off():
    """The low-pH-OFF solver settings that ``_structural(False)`` binds (its digest is frozen)."""
    criteria = criteria_values()
    criteria["dep_map"] = {"HIS-S": ["HIS-P"], "ASP-D": ["ASP-P"], "GLU-D": ["GLU-P"]}
    # Only used by upstream's non-explicit placement; explicit centers are always
    # supplied, but the frozen template must not advertise the target-frame states.
    criteria["center_protonation_types"] = ["HIS-S", "ASP-D", "GLU-D"]
    return {
        "schema": SCHEMA, "profile_id": None, "protocol_id": LOW_PH_OFF_PROTOCOL_ID,
        "observation_profiles": [],
        "desired_direction": "low_pH_OFF",
        "mechanism_hypothesis": "deprotonated_center_preference_in_fixed_complex_context",
        "family_tokens": {"H": {"target": "HIS-S", "comparison": ["HIS-P"]},
                          "D": {"target": "ASP-D", "comparison": ["ASP-P"]},
                          "E": {"target": "GLU-D", "comparison": ["GLU-P"]}},
        "criteria": criteria,
        "lambdas": list(LAMBDAS), "solver_seeds": list(SOLVER_SEEDS),
        # Target anions next to a center whose acidic (protonated) state would
        # gain a favorable partner work against acidic-OFF: cationic HIS-P is
        # more compatible with anions; neutral ASP-P/GLU-P lose carboxylate
        # repulsion (paper p.2 l.70-75; p.5 l.188-190; p.10 l.349-352).
        "counterdirection_partner_atoms": {"ASP": ["OD1", "OD2"], "GLU": ["OE1", "OE2"]},
        "counterdirection_label": "ca_to_target_DE_carboxylate_atom_distance_A",
        "paper_benchmark_coverage": {
            "H": "HIS-S high-pH target state benchmarked (paper p.7 l.249-250; Fig.3a p.9)",
            "D": "ASP-D target state not benchmarked in the paper; reverse assignment per Eq.5 and p.15 l.581-583",
            "E": "GLU-D target state not benchmarked in the paper; reverse assignment per Eq.5 and p.15 l.581-583"},
        "out_of_distribution_note": ("paper phenotypes are acid-ON PD-L1 transitions 4.0-5.8; a neutral-ON/"
                                     "pH 6.0-OFF switch is an unvalidated hypothesis"),
        "upstream": dict(_UPSTREAM), "paper_sha256": PAPER_SHA256,
        "experimental_pH_selectivity": "unmeasured"}


def _structural(on):
    """Same native solver/direction; assay endpoints belong to campaign target data."""
    value = _acidic_on() if on else _low_ph_off()
    value.update(profile_id=STRUCTURAL_ON_PROFILE_ID if on else STRUCTURAL_OFF_PROFILE_ID,
                 observation_profiles=['canonical_af2_binder_aligned'])
    value.pop('assay_states', None)
    if not on:
        value['out_of_distribution_note'] = (
            'The reverse protonation preference is a hypothesis, not an assay pH or binding prediction.')
    return value


_BUILDERS = {ACIDIC_ON_PROFILE_ID: _acidic_on,
             STRUCTURAL_ON_PROFILE_ID: lambda: _structural(True),
             STRUCTURAL_OFF_PROFILE_ID: lambda: _structural(False)}
# Frozen content digests (trex.identity.digest of the profile dict). Changing a
# profile requires a new profile ID and a reviewed derivation, never an edit.
FROZEN_SHA256 = {
    ACIDIC_ON_PROFILE_ID: "3e67da0c8815b194acfe325865f7823a19b3e8f102e6bfe1c8e584ae25845bb4",
    STRUCTURAL_ON_PROFILE_ID: "52314f9e948cff60ee83a9dbe2279c21a25fdd9076b0fb551c55ba0def5a4e50",
    STRUCTURAL_OFF_PROFILE_ID: "4aaa9ae33ebbfa9d081fdd95c1b9701f405cce9ab7d8bb8dbd3f01b505fc0528",
}
CAMPAIGN_PROFILES = {"canonical_af2_target_aligned": ACIDIC_ON_PROFILE_ID}



def official_profile(direction, native_parameters=None, center_compositions=None):
    """Fully resolved, serializable official-example profile with explicit overrides."""
    from .official import criteria, native_settings, composition, OFFICIAL_ON_PROFILE_ID, OFFICIAL_OFF_PROFILE_ID
    settings = native_settings(native_parameters)
    compositions = [['H', 'D', 'E']] if center_compositions is None else center_compositions
    if not isinstance(compositions, list) or not compositions:
        raise ValueError('Proton center_compositions must be a nonempty list')
    compositions = [list(composition(c)) for c in compositions]
    if len({tuple(c) for c in compositions}) != len(compositions):
        raise ValueError('Repeated Proton center composition')
    value = _structural(direction == 'low_pH_ON')
    value.update(profile_id=OFFICIAL_ON_PROFILE_ID if direction == 'low_pH_ON' else OFFICIAL_OFF_PROFILE_ID,
                 protocol_id='proton_v6_official_independent_v1', desired_direction=direction,
                 criteria=criteria(direction, settings), native_parameters=settings,
                 center_compositions=compositions,
                 native_reference='inference/design_ph.py@' + UPSTREAM_COMMIT,
                 output_semantics='max_outputs exact independent native solves; default samples_per_site; consecutive explicit seeds',
                 canonical_edit_policy='native_designable_set_no_extra_canonical_cap')
    value.pop('lambdas', None)
    value.pop('solver_seeds', None)
    return value


def is_official(value):
    from .official import OFFICIAL_IDS
    return value.get('profile_id') in OFFICIAL_IDS


def validate_payload(value):
    if not isinstance(value, dict) or not is_official(value):
        raise ValueError('Expected a resolved official Proton profile payload')
    expected = official_profile(value.get('desired_direction'), value.get('native_parameters'),
                                value.get('center_compositions'))
    if value != expected:
        raise ValueError('Official Proton profile payload differs from resolved settings')
    return deepcopy(expected)


def profile_digest(value):
    return digest(validate_payload(value) if is_official(value) else value)


def profile_from_config(config):
    config = config or {}
    payload = config.get('solver_profile')
    if isinstance(payload, dict):
        value = validate_payload(payload)
        if config.get('solver_profile_id', value['profile_id']) != value['profile_id']:
            raise ValueError('Proton profile payload/ID mismatch')
        if config.get('solver_profile_sha256', profile_digest(value)) != profile_digest(value):
            raise ValueError('Proton profile payload/digest mismatch')
        return value
    if config.get('solver_profile_sha256'):
        return by_sha256(config['solver_profile_sha256'])
    if config.get('solver_profile_id'):
        return profile(config['solver_profile_id'])
    raise ValueError('Explicit Proton solver profile required')


def configured_families(value):
    if is_official(value):
        return tuple('+'.join(c) for c in value['center_compositions'])
    from .contracts import STAGE_A_FAMILIES, STAGE_B_FAMILIES
    return STAGE_A_FAMILIES + STAGE_B_FAMILIES


def profile_metadata(value):
    return {'profile_id': value['profile_id'], 'profile_sha256': profile_digest(value),
            'native_parameters': deepcopy(value['criteria']),
            'center_compositions': [list(family_centers(f)) for f in configured_families(value)],
            'output_semantics': value.get('output_semantics', 'explicit independent lambda/seed/count')}


def profile(profile_id: str) -> dict:
    from .official import OFFICIAL_ON_PROFILE_ID, OFFICIAL_OFF_PROFILE_ID
    if profile_id in (OFFICIAL_ON_PROFILE_ID, OFFICIAL_OFF_PROFILE_ID):
        return official_profile('low_pH_ON' if profile_id == OFFICIAL_ON_PROFILE_ID else 'low_pH_OFF')
    if profile_id not in _BUILDERS:
        raise ValueError("Unknown Proton solver profile")
    value = _BUILDERS[profile_id]()
    if digest(value) != FROZEN_SHA256[profile_id]:
        raise ValueError(f"Proton solver profile drifted from its frozen digest: {profile_id}")
    return deepcopy(value)


for _profile_id in _BUILDERS:  # import-time drift check: fail closed, never run a changed protocol
    if digest(_BUILDERS[_profile_id]()) != FROZEN_SHA256[_profile_id]:
        raise ImportError(f"Proton solver profile drifted from its frozen digest: {_profile_id}")


def profile_sha256(profile_id: str) -> str:
    return profile_digest(profile(profile_id))


def by_sha256(sha: str, payload=None) -> dict:
    if payload is not None:
        value = validate_payload(payload)
        if profile_digest(value) != sha:
            raise ValueError('Proton profile payload/digest mismatch')
        return value
    from .official import OFFICIAL_IDS
    known = {**FROZEN_SHA256, **{pid: profile_digest(profile(pid)) for pid in OFFICIAL_IDS}}
    matches = [pid for pid, value in known.items() if value == sha]
    if len(matches) != 1:
        raise ValueError("Unknown or ambiguous Proton solver profile digest")
    return profile(matches[0])


def is_default_acidic_on(value: dict) -> bool:
    return value["profile_id"] == ACIDIC_ON_PROFILE_ID


def tokens(value: dict, family: str) -> list[dict]:
    """Per-center (family letter, target token, comparison tokens) in plan order."""
    out = []
    for letter in family_centers(family):
        entry = value["family_tokens"][letter]
        if len(entry["comparison"]) != 1:
            # Placement uses min and scoring uses mean over comparisons; a single
            # comparison makes both identical, as in both frozen profiles.
            raise ValueError("Frozen profiles use exactly one comparison token per family")
        out.append({"family": letter, "target": entry["target"], "comparison": list(entry["comparison"])})
    return out


def campaign_profile(observation_profile: str, proton_config: dict | None) -> dict:
    """Resolve the one Proton profile a campaign may use; fail closed on ambiguity.

    target-frame may leave its profile implicit; the common binder-aligned evaluator
    uses the profile its Proton config names.
    """
    from ..campaign_profiles import STRUCTURAL_BINDER_PROFILE, STRUCTURAL_PROFILES
    if observation_profile in STRUCTURAL_PROFILES:
        value = profile_from_config(proton_config)
        # The structural solver profiles name the structural evaluator by its binder-aligned
        # id; every structural campaign evaluator uses the same frozen solver profiles.
        if STRUCTURAL_BINDER_PROFILE not in value['observation_profiles']:
            raise ValueError('Proton solver profile does not bind the common evaluator')
        return value
    if observation_profile not in CAMPAIGN_PROFILES:
        raise ValueError("No Proton solver profile for this observation profile")
    expected = CAMPAIGN_PROFILES[observation_profile]
    named = (proton_config or {}).get("solver_profile_sha256")
    if named is None:
        if expected != ACIDIC_ON_PROFILE_ID:
            raise ValueError("This observation profile requires an explicit frozen solver profile digest")
        return profile(expected)
    value = by_sha256(named)
    if value["profile_id"] != expected or observation_profile not in value["observation_profiles"]:
        raise ValueError("Proton solver profile belongs to another campaign/direction")
    return value


def require_controller_profile(observation_profile: str, proton_config: dict) -> dict:
    """Controller-init guard: a pH lane config must bind a matching frozen profile."""
    if not isinstance(proton_config, dict):
        raise ValueError("Proton config must be an explicit mapping")
    return campaign_profile(observation_profile, proton_config)


def plan_profile(plan: dict) -> dict:
    """Profile that produced a frozen center plan; a plan without a profile digest is target-frame."""
    sha = plan.get("solver_profile_sha256")
    if sha is not None:
        value = by_sha256(sha, plan.get("solver_profile_payload"))
        if plan.get("solver_profile_id") != value["profile_id"]:
            raise ValueError("Center plan profile ID/digest mismatch")
    else:
        value = profile(ACIDIC_ON_PROFILE_ID)
    expected = tokens(value, plan["family"])
    if len(expected) == 1:
        recorded = plan.get("center_tokens", {})
        if (recorded.get("target") != expected[0]["target"]
                or recorded.get("alternative") != expected[0]["comparison"]):
            raise ValueError("Center plan tokens differ from its solver profile")
    elif [{"family": c["family"], "target": c["target"], "comparison": c["comparison"]}
          for c in plan.get("center_tokens", [])] != expected:
        raise ValueError("Mixed center plan tokens differ from its solver profile")
    if plan.get("desired_direction") != value["desired_direction"]:
        raise ValueError("Center plan direction differs from its solver profile")
    return value


def request_fields(value: dict, target_chains) -> dict:
    """Runner request target/profile fields; a single-chain target-frame request carries only ``target_chain``."""
    chains = list(target_chains)
    if not chains or len(set(chains)) != len(chains) or any(len(c) != 1 or c.isspace() for c in chains):
        raise ValueError("Explicit distinct single-character target chains required")
    if is_default_acidic_on(value) and len(chains) == 1:
        return {"target_chain": chains[0]}
    return {"target_chains": chains, "solver_profile": value["profile_id"],
            "solver_profile_sha256": profile_digest(value),
            **({"solver_profile_payload": value} if is_official(value) else {})}


def request_profile(request: dict) -> tuple[dict, tuple[str, ...]]:
    """Inverse of request_fields with exact schema checks."""
    has_single, has_multi = "target_chain" in request, "target_chains" in request
    if has_single == has_multi:
        raise ValueError("Request needs exactly one of target_chain/target_chains")
    if "solver_profile_sha256" in request or "solver_profile" in request:
        value = by_sha256(request.get("solver_profile_sha256"), request.get("solver_profile_payload"))
        if request.get("solver_profile") != value["profile_id"]:
            raise ValueError("Request solver profile ID/digest mismatch")
    else:
        if has_multi:
            raise ValueError("Multichain request must name its frozen solver profile")
        value = profile(ACIDIC_ON_PROFILE_ID)
    chains = (request["target_chain"],) if has_single else tuple(request["target_chains"])
    if (not chains or len(set(chains)) != len(chains) or request.get("binder_chain") in chains
            or any(not isinstance(c, str) or len(c) != 1 or c.isspace() for c in chains)):
        raise ValueError("Explicit distinct single-character target chains required")
    return value, chains

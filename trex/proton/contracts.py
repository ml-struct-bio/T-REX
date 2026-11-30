"""Native Proton condition and mutation identity, with paired-manifest readers.

Campaign designs select lambda/seed independently. The eight-arm constants and
paired_arms describe paired qualification/evidence, not a campaign mandate.
"""
from __future__ import annotations
from copy import deepcopy
from collections.abc import Sequence
import math

from ..identity import canonical_sequence, digest

UPSTREAM_COMMIT = "09682abfa7d20e0abcdeea0490b7a4b1c190aee3"
ENGINE_SHA256 = "97a84c8486cfedf77f238fff6d20494571bc425f946c105b542fc6318ca10cdf"
VOCAB_SHA256 = "a5441cf6ac6584baf43be630596c6614cbf53ed2c08ea1401b57894df5001bb5"
CHECKPOINT_SHA256 = "a39872250c0b8eb4c0b4cb6472a6edad0d6f6134a50c28b611386e83c592fe7b"
DEP_MAP = {"HIS-P": ["HIS-S"], "ASP-P": ["ASP-D"], "GLU-P": ["GLU-D"]}
LAMBDAS = (0.0, 0.3, 0.4, 0.5)
SOLVER_SEEDS = (0, 1)
MAX_SOLVER_SEED = 2**31 - 1
# Each output uses a distinct consecutive native seed, not a campaign batch quota.
MAX_INDEPENDENT_OUTPUTS = MAX_SOLVER_SEED + 1
PROTOCOL_ID = "proton_v6_paired_block_v1"
EXECUTION_METADATA_FIELDS = ("root_ref", "stage", "family", "solver_profile_id")


def independent_campaign_contract(contract, profile=None):
    """Convert the eight-output wrapper contract into the independent-output contract for a new run.

    This is preparation-only, never a rewrite of a frozen run or a certification
    receipt. Other explicitly declared execution domains remain unchanged.
    """
    params = contract.get('native_parameters', {})
    count = params.get('max_outputs', {})
    bound = contract.get('output_bound_semantics', {})
    from .profiles import is_official
    official = profile is not None and is_official(profile)
    if not official and not (count.get('minimum') in (1, 8) and count.get('maximum') == 8
            and bound.get('kind') == 'qualified_exact_parameter_bound'
            and bound.get('parameter') == 'max_outputs'):
        return deepcopy(contract)
    result = deepcopy(contract)
    result['native_parameters']['max_outputs'] = {
        'type':'integer', 'minimum':1, 'maximum':MAX_INDEPENDENT_OUTPUTS}
    result['native_parameters'].setdefault('combined_lambda', {'minimum':0., 'maximum':1.})
    result['native_parameters'].setdefault('solver_seed', {
        'type':'integer', 'minimum':0, 'maximum':MAX_SOLVER_SEED})
    if official:
        result['output_bound_semantics'] = {
            'kind': 'qualified_exact_parameter_bound', 'parameter': 'max_outputs',
            'default': profile['criteria']['samples_per_site']}
    else:
        result['output_bound_semantics']['default'] = 1
    return result


def criteria_values() -> dict:
    return dict(method="block_descent", backend="potts", selective_source="potts",
                seed_source="native", samples_per_site=1, temperature=0.1,
                block_size=2, block_max_rounds=10, sweep_order="position",
                zscale_mode="block", rank_normalize=False, self_weight=1.0,
                global_weight=0.0, adjacent_repeat_weight=0.0,
                repetitive_window_weight=0.0, neighbour_k=0,
                infill_scope="neighbourhood", placement_by="scan_potts",
                placement_region=["interface"], placement_seq_masked=False,
                dep_map=deepcopy(DEP_MAP),
                forbidden_tokens=["HIS-A", "ASP-A", "GLU-A", "HIS-D"],
                record_trajectory=True, num_designs=1, topk_sites=1,
                candidate_pool=1, n_plan_samples=1, max_plans_per_seed=1)


STAGE_A_FAMILIES = ("H", "D", "E")
# Stage B mixes two *distinct* single-center families; three-center
# mixes are not executable as Stage B families.
STAGE_B_FAMILIES = ("H+D", "H+E", "D+E")
STAGE_A_MAX_PARENTS = 4          # campaign config ph_pilot.stage_A_parent_goal
STAGE_A_MAX_OUTPUTS = 96         # campaign config ph_pilot.stage_A_max_outputs
STAGE_AB_MAX_OUTPUTS = 192       # campaign config ph_pilot.stage_A_B_max_outputs
OUTPUTS_PER_BLOCK = 8            # four lambdas x two solver seeds


def family_centers(family: str) -> tuple[str, ...]:
    """Canonical center letters of a registered plan family (Stage A or B)."""
    if family in STAGE_A_FAMILIES:
        return (family,)
    if family in STAGE_B_FAMILIES:
        return tuple(family.split("+"))
    from .official import composition
    return composition(family)


def family_stage(family: str) -> str:
    return "A" if len(family_centers(family)) == 1 else "B"


def his_first(family) -> tuple:
    """Sort key of center plans: plans with a His center first, then D/E-only plans,
    each in contract order (Stage A before Stage B). Order only: every family stays eligible."""
    order = STAGE_A_FAMILIES + STAGE_B_FAMILIES
    if family not in order:
        try:
            centers = family_centers(family)
        except ValueError:
            # Display ordering tolerates unknown labels. Native input
            # validation separately requires a configured legal composition.
            return (True, len(order) + 1)
        return ("H" not in centers, len(order))
    return ("H" not in family_centers(family), order.index(family))


def canonical_edit_receipt(parent: str, child: str, centers: dict[int, str],
                           designable: list[int], *, cap: int = 20) -> dict:
    """Center-inclusive canonical accounting that never discards an over-cap output.

    Positions are zero-based binder sequence positions; state-only edits cost
    zero. Mask/center violations are solver-contract failures and raise. An
    output inside the mask whose canonical edit count exceeds the cap is a
    valid terminal endpoint that is *inadmissible*: its sequence
    and edits are kept, it never enters L.
    """
    parent, child = canonical_sequence(parent), canonical_sequence(child)
    if len(parent) != len(child) or (cap is not None and (type(cap) is not int or not 0 <= cap <= 20)):
        raise ValueError("Sequence length or canonical mutation cap invalid")
    positions = list(centers) + list(designable)
    if (len(set(positions)) != len(positions) or
            any(type(i) is not int or not 0 <= i < len(parent) for i in positions)):
        raise ValueError("Center/mutation mask overlap or out of range")
    if any(aa not in "HDE" or child[p] != aa for p, aa in centers.items()):
        raise ValueError("Final center is not pinned to the canonical family")
    edits = [{"binder_position": i, "from": a, "to": b}
             for i, (a, b) in enumerate(zip(parent, child)) if a != b]
    if [e for e in edits if e["binder_position"] not in set(positions)]:
        raise ValueError("Canonical output exceeds mask or center-inclusive mutation cap")
    limit = None if cap is None else min(cap, len(parent))
    return {"canonical_edit_count": len(edits), "canonical_edits": edits,
            "canonical_edit_cap": limit,
            "center_introduction_edits": sum(parent[p] != a for p, a in centers.items()),
            "canonical_edit_cap_exceeded": limit is not None and len(edits) > limit}


def paired_arms() -> list[dict]:
    return [{"lambda": lam, "solver_seed": seed} for lam in LAMBDAS for seed in SOLVER_SEEDS]


def arm_key(group_id: str, arm: dict) -> str:
    validate_arms([arm])
    return digest({"schema": "trex.proton-design.v1", "comparison_group_id": group_id, **arm})


def validate_arms(arms):
    """Validate execution identity, without requiring a matched control or seed pair."""
    if isinstance(arms, ConditionRange):
        return arms
    if not isinstance(arms, list) or not arms:
        raise ValueError('Proton needs at least one explicit design condition')
    for arm in arms:
        if not isinstance(arm, dict) or set(arm) != {'lambda', 'solver_seed'}:
            raise ValueError('Proton condition needs lambda and solver_seed')
        weight, seed = arm['lambda'], arm['solver_seed']
        if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(weight) or not 0 <= weight <= 1
                or type(seed) is not int or not 0 <= seed <= MAX_SOLVER_SEED):
            raise ValueError('Invalid Proton lambda or solver seed')
    if len({(a['lambda'], a['solver_seed']) for a in arms}) != len(arms):
        raise ValueError('Repeated Proton design condition')
    return arms


class ConditionRange(Sequence):
    """Constant-space independent conditions; individual endpoint keys are unchanged."""
    def __init__(self, descriptor):
        if (not isinstance(descriptor, dict)
                or set(descriptor) != {'schema', 'lambda', 'solver_seed_start', 'count'}
                or descriptor['schema'] != 'trex.proton-conditions.v1'):
            raise ValueError('Invalid Proton condition descriptor')
        count, seed = descriptor['count'], descriptor['solver_seed_start']
        if type(count) is not int or count < 1 or type(seed) is not int:
            raise ValueError('Proton output count and solver seed must be integers')
        if seed < 0 or seed + count - 1 > MAX_SOLVER_SEED:
            raise ValueError('Proton consecutive solver seeds exceed the native integer range')
        validate_arms([{'lambda':descriptor['lambda'], 'solver_seed':seed}])
        self.descriptor = dict(descriptor)

    def __len__(self):
        return self.descriptor['count']

    def __getitem__(self, index):
        if type(index) is not int:
            raise TypeError('Proton condition index must be an integer')
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return {'lambda':self.descriptor['lambda'],
                'solver_seed':self.descriptor['solver_seed_start'] + index}


def execution_arms(parameters):
    return ConditionRange({'schema':'trex.proton-conditions.v1',
        'lambda':parameters.get('combined_lambda', .3),
        'solver_seed_start':parameters.get('solver_seed', 0), 'count':parameters.get('max_outputs', 1)})


def request_arms(request):
    """Read the current compact execution condition request."""
    if request.get('mode') != 'campaign_design':
        if request.get('solver_profile_payload') is not None:
            from .profiles import by_sha256
            value = by_sha256(request.get('solver_profile_sha256'), request['solver_profile_payload'])
            return execution_arms({'combined_lambda':value['criteria']['combined_lambda'],
                                   'max_outputs':value['criteria']['samples_per_site']})
        return paired_arms()
    if 'conditions' not in request or 'arms' in request:
        raise ValueError('Campaign request requires compact conditions')
    return ConditionRange(request['conditions'])


def validate_endpoint(selection, group_id, receipt):
    ordinal = receipt.get('final_emission_ordinal')
    if type(ordinal) is not int or not 0 <= ordinal < len(selection):
        raise ValueError('Proton endpoint ordinal outside requested conditions')
    arm = selection[ordinal]
    if any(receipt.get(k) != v for k, v in {**arm, 'comparison_group_id':group_id,
                                            'design_key':arm_key(group_id, arm)}.items()):
        raise ValueError('Proton endpoint differs from requested condition/group')
    return ordinal


def select_execution(authority, parameters):
    """Bind the model-selected conditions to the prepared native input identity."""
    from .profiles import by_sha256, is_official
    selected = dict(parameters)
    current = authority['request']
    value = by_sha256(current['solver_profile_sha256'], current.get('solver_profile_payload')) if current.get('solver_profile_sha256') else None
    defaults = {'combined_lambda': .3, 'max_outputs': 1, 'solver_seed': 0}
    if value is not None and is_official(value):
        defaults.update(combined_lambda=value['criteria']['combined_lambda'],
                        max_outputs=value['criteria']['samples_per_site'])
    if current.get('mode') == 'campaign_design':
        previous = request_arms(current)
        defaults.update(combined_lambda=previous[0]['lambda'], solver_seed=previous[0]['solver_seed'],
                        max_outputs=len(previous))
    arms = execution_arms({**defaults, **selected})
    request = {k:v for k,v in authority['request'].items() if k not in {'arms', 'conditions'}}
    return {**{k:v for k,v in authority.items() if k != 'design_keys' and k not in EXECUTION_METADATA_FIELDS},
            'request':{**request, 'mode':'campaign_design', 'conditions':arms.descriptor}}


def execution_metadata(authority):
    """Derive display labels from the same frozen request used for execution."""
    labels = ("stage", "family", "solver_profile_id")
    if not isinstance(authority, dict):
        return dict.fromkeys(labels)
    request = authority.get("request")
    if not isinstance(request, dict):
        return dict.fromkeys(labels)
    family, stage = None, None
    families = request.get("families")
    if isinstance(families, list) and len(families) == 1 and isinstance(families[0], str):
        try:
            stage = family_stage(families[0])
        except (TypeError, ValueError):
            pass
        else:
            family = families[0]
    profile_id = request.get("solver_profile")
    if ("solver_profile" not in request and "solver_profile_sha256" not in request
            and "solver_profile_payload" not in request and "target_chain" in request
            and request.get("mode") == "campaign_design" and family is not None
            and isinstance(request.get("binder_chain"), str) and len(request["binder_chain"]) == 1
            and not request["binder_chain"].isspace()):
        from .profiles import request_profile
        try:
            profile, _ = request_profile(request)
        except (TypeError, ValueError):
            pass
        else:
            profile_id = profile["profile_id"]
    return {"stage": stage, "family": family, "solver_profile_id": profile_id}

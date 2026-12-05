"""Explicit campaign profiles (target-frame; prompt parts shared with structural) of the R/E/X controller.

Method cards are prior knowledge; only current frozen runtime capabilities
authorize execution. Importing this module never qualifies a backend.
"""
from __future__ import annotations
from .observations.protocols import protocol_groups
from .schemas import (CANDIDATE_ID_PREFIX, LAUNCH_ID_PREFIX, hypothesis_proposals, hypothesis_action_families,
                      hypothesis_comparison_refs, hypothesis_record_type)
from .prompt_resources import text as _prompt_text

from copy import deepcopy
import json
import os
from importlib.resources import files
from string import Template

from .identity import RecordRef, digest
from .candidate_hypotheses import hypothesis_ref, intent_fields
from .campaign_profiles import GOAL_PROFILES, goal_profile

GOAL_PROFILE = "target_frame_campaign"
CARD_PROFILE = "hypothesis_cards"
INTENTS = {"structural_improvement", "evidence_acquisition", "mechanism_test"}
OBSERVATIONS = {"af2_refold", "complex_prediction", 'mouse_refold', "energy_decomposition"}


def _ph_state_text(hierarchy, ph_state):
    """Describe the configured Proton parent eligibility (``parent_criteria``)."""
    from .proton.parent_policy import criteria
    hierarchy['parent_criteria'] = criteria(ph_state.get('parent_criteria'))
    hierarchy['PH_P1_separate_entry'] = False
    hierarchy['PH_tier_basis'] = ('PH tiers are descriptive only; current parent eligibility uses '
        'parent_criteria: inclusive pLDDT/iPAE bounds and an exclusive binder C-alpha RMSD bound. '
        'These thresholds do not change canonical strict/SU credit.')
    hierarchy['PH_P1_entry_gate'] = {'status':'not_required', 'requires':[],
        'meaning':'Current campaign parents use configured quality and exact input identity; '
                  'PH-P1 control receipts do not authorize or veto them.'}
    hierarchy["PH_P1_entry_gate"]["receipt_status"] = 'not_required'
    if ph_state.get("lane_executable"):
        hierarchy["pH_lane"] = "executable_in_current_capability_snapshot"
    else:
        hierarchy["pH_lane"] = ("unavailable_now: " + str(ph_state.get("lane_reason") or "not_executable"))[:200]


def specification(ph_state: dict | None = None, *, policy=None, geometry_review_required=True) -> dict:
    """Static catalog, with current parent policy when the campaign supplies it."""
    from .campaign_profiles import STRUCTURAL_GOAL_PROFILE
    if goal_profile() == STRUCTURAL_GOAL_PROFILE:
        from .structural_campaign import specification as structural_specification
        return structural_specification(policy)
    spec = json.loads(files("trex").joinpath("data/config/trex/target_frame_campaign.json").read_text())
    from .methods.cards import context
    shared_context = context("target_frame")
    if spec["method_context"] != shared_context:
        raise ValueError('target-frame compatibility method cards differ from per-method owners; regenerate '
                         'the views with python scripts/sync_method_card_views.py')
    spec["method_context"] = shared_context
    if goal_profile() == "target_frame_campaign":
        from .campaign_objective import target_frame_goal
        spec["campaign_goal"] = target_frame_goal()
    if ph_state is not None and ph_state.get('parent_criteria') is not None:
        _ph_state_text(spec['success_hierarchy'], ph_state)
        spec['campaign_goal']['structural_success_role'] = (
            'default candidate-level milestone; Proton eligibility uses configured parent_criteria '
            'and exact input identity, independently of canonical strict/SU credit')
        if 'qualification_required' in ph_state:
            spec['campaign_goal']['operational_qualification_required'] = ph_state['qualification_required']
    return spec


def method_cards(families) -> list[dict]:
    """Packaged compact cards for ``families`` from the method registry's card catalog
    (packaged order, original bytes, frozen hash checked). No card, no description."""
    from .methods.registry import method_card_catalog
    selected = []
    for card in method_card_catalog():
        if card.family not in families:
            continue
        card.verify()
        selected.append(card.as_dict())
    return selected


def _target_frame_contract(campaign_context=None):
    """Current target-frame instructions use the configured Proton floor, or its default,
    and name the configured SU clustering TM."""
    context = campaign_context or {}
    from .method_view import method_entries
    from .campaign_objective import selected_goal_features
    from .diversity_profile import su_tm_threshold, tm_label
    su_tm = tm_label(su_tm_threshold())
    if 'proton' not in selected_goal_features(context):
        return Template(_prompt_text('campaign_contract.CONTRACT_6_3')).substitute(proton_parent_rule='', su_tm=su_tm)
    cap = method_entries(context).get('proton_pottsmpnn_redesign') or {}
    from .proton.parent_policy import criteria
    limits = criteria(cap.get('parent_criteria', (context.get('success_hierarchy') or {}).get('parent_criteria')))
    parent_text = Template(_prompt_text('campaign_contract.TARGET_FRAME_PROTON_PARENT')).substitute(
        plddt=format(limits['plddt_min'], '.17g'), ipae=format(limits['ipae_max_A'], '.17g'),
        rmsd=format(limits['binder_ca_rmsd_max_A'], '.17g')).rstrip('\n')
    return (Template(_prompt_text('campaign_contract.CONTRACT_6_3')).substitute(proton_parent_rule=" " + parent_text, su_tm=su_tm)
            + _prompt_text('campaign_contract.TARGET_FRAME_PROTON_ACTIONS'))


# Decision addendum shared by the target-frame Planner and Supervisor prompts.
ADDENDUM_6_4 = _prompt_text('campaign_contract.ADDENDUM_6_4')


TARGET_FRAME_DETAILS = _prompt_text('campaign_contract.TARGET_FRAME_DETAILS')

# The citation paragraph is its own block, so a prompt that already has a citation
# section (the structural refs block) does not repeat it; target-frame keeps all three parts.
EVIDENCE_RULES_HEAD = _prompt_text('campaign_contract.EVIDENCE_RULES')
EVIDENCE_CITATIONS = _prompt_text('campaign_contract.EVIDENCE_CITATIONS')
DIAGNOSTIC_GUIDANCE = _prompt_text('evidence.diagnostic_guidance')
EVIDENCE_RULES_TAIL = _prompt_text('campaign_contract.EVIDENCE_RULES_TAIL')
EVIDENCE_RULES = EVIDENCE_RULES_HEAD + EVIDENCE_CITATIONS + EVIDENCE_RULES_TAIL

TARGET_FRAME_SCOPE = _prompt_text('campaign_contract.TARGET_FRAME_SCOPE')

OPERATIONS = _prompt_text('campaign_contract.OPERATIONS')

def diagnostic_guidance(campaign_context=None):
    """One shared generic guide plus only explicitly selected goal context."""
    from .campaign_objective import selected_goal_features
    selected = selected_goal_features(campaign_context)
    parts = [DIAGNOSTIC_GUIDANCE]
    if 'target_diagnostics' in selected:
        parts.append(_prompt_text('evidence.target_diagnostic_guidance'))
    if 'ph' in selected:
        parts.append(_prompt_text('evidence.ph_diagnostics'))
    if 'mouse' in selected:
        parts.append(_prompt_text('evidence.mouse_diagnostics'))
    return ''.join(parts)


def campaign_addendum():
    """The decision addendum with its goal phrase naming the campaign goal."""
    old = "justified by the campaign goal"
    if old not in ADDENDUM_6_4:
        raise ValueError(f"Prompt resource no longer contains {old!r}")
    return ADDENDUM_6_4.replace(old, "justified by the campaign goal", 1)


def planner_addendum(addendum):
    """The allocation sentence of the decision addendum is the Supervisor's (it issues
    resource increments and review times); the Planner returns cards, so its addendum omits it."""
    old = "Propose an allocation increment within the fixed campaign ceiling and a next review point;\ncite"
    if old not in addendum:
        raise ValueError(f"Prompt resource no longer contains {old!r}")
    return addendum.replace(old, "Cite", 1)


def full_launch_addendum(addendum):
    """Full-launch evaluation: the controller admits every remaining unique final, so the
    retained tail is not an evaluation-versus-generation choice."""
    old = "Compare evaluating the retained tail with\nstarting new generation;"
    if old not in addendum:
        raise ValueError(f"Prompt resource no longer contains {old!r}")
    return addendum.replace(old, "The controller evaluates every remaining\nunique final;", 1)


def _common(profile, role="supervisor", campaign_context=None):
    """The contract and addendum text shared by the target-frame roles."""
    addendum = planner_addendum(ADDENDUM_6_4) if role == "planner" else ADDENDUM_6_4
    return ("You plan protein-binder computations using the T-REX campaign controller.\n"
            + _target_frame_contract(campaign_context) + addendum + TARGET_FRAME_DETAILS + EVIDENCE_RULES + diagnostic_guidance(campaign_context) + TARGET_FRAME_SCOPE + OPERATIONS)


PLANNER_RULES = _prompt_text('campaign_contract.PLANNER_RULES')

#: One citation block for every Planner prompt (target-frame, structural) and its repair.
PLANNER_CITATION_RULES = _prompt_text('campaign_contract.PLANNER_CITATION_RULES')

SUPERVISOR_RULES = _prompt_text('campaign_contract.SUPERVISOR_RULES')

PROTOCOL_BY_GOAL = {"target_frame_campaign": "canonical_af2_target_aligned"}


# --------------------------------------------------------------------------- structural role prompt parts
# The citations block and both output sections of the structural role prompts
# (``trex.structural_campaign.role_prompt``).
REFS = _prompt_text('campaign_contract.REFS')

PLANNER_OUTPUT_TEMPLATE = Template(_prompt_text('campaign_contract.PLANNER_OUTPUT_TEMPLATE'))

SUPERVISOR_OUTPUT = _prompt_text('campaign_contract.SUPERVISOR_OUTPUT')


def decision_guidance(*, campaign_goal=False):
    return Template(_prompt_text('campaign_contract.decision_guidance')).substitute(
        goal_phrase='campaign goal' if campaign_goal else 'campaign goal')


PROTON_FAMILY = "proton_pottsmpnn_redesign"


def planner_output_section(protocol) -> str:
    """The structural Planner output section with the shared citation block."""
    import textwrap
    return PLANNER_OUTPUT_TEMPLATE.substitute(
        protocol=(protocol), citation_rules=textwrap.indent(PLANNER_CITATION_RULES.rstrip("\n"), "  "))


def _role_prompt(role, profile, campaign_context=None):
    tail = (PLANNER_RULES.replace("{protocol}", (PROTOCOL_BY_GOAL[profile]))
            .replace("{citation_rules}", PLANNER_CITATION_RULES.rstrip("\n")) if role == "planner"
            else SUPERVISOR_RULES)
    return _common(profile, role, campaign_context) + tail


def _target_frame_tranche_text(prompt, size):
    """Substitute the configured tranche size into the target-frame operational phrases.

    Only these exact phrases of the target-frame templates change. Numeric
    scientific criteria and paired comparison contracts are untouched."""
    from .execution.tranches import TRANCHE_SIZE
    if size == TRANCHE_SIZE:
        return prompt
    return (prompt
            .replace("min(16, that launch's unique finals)", f"min({size}, that launch's unique finals)")
            .replace("admits up to 16 unique sequences", f"admits up to {size} unique sequences")
            .replace("normally +16.", f"normally +{size}."))


def system_prompt(role, *, campaign_context=None):
    if role not in {"planner", "supervisor"}:
        raise KeyError(role)
    profile = goal_profile()
    from .execution.tranches import evaluation_tranche_size, TRANCHE_SIZE
    size = evaluation_tranche_size((campaign_context or {}).get("evaluation_state"))
    from .evaluation_policy import from_document, is_default
    declared = (campaign_context or {}).get('resolved_evaluation_policy') or (
        (campaign_context or {}).get('evaluation_state') or {}).get('resolved_evaluation_policy')
    policy = from_document(declared) if declared else None
    from .campaign_profiles import STRUCTURAL_GOAL_PROFILE
    if profile == STRUCTURAL_GOAL_PROFILE:
        from .structural_campaign import role_prompt
        return role_prompt(role, size, policy, campaign_context=campaign_context)
    if policy is not None and not is_default(policy):
        from .evaluation_policy import prompt_thresholds
        # A custom strict policy does not skip the tranche-size wording below.
        return _target_frame_tranche_text(prompt_thresholds(_role_prompt(role, profile, campaign_context), policy), size)
    if size != TRANCHE_SIZE:
        return _target_frame_tranche_text(_role_prompt(role, profile, campaign_context), size)
    if profile == GOAL_PROFILE:
        return _role_prompt(role, profile, campaign_context)
    return _role_prompt(role, profile)


# OBSERVATION_EXECUTION_PATHS lives in trex.methods.observation_specs (the method
# registry's observation view, imported by trex.observations); re-exported here, same object.
from .methods.observation_specs import OBSERVATION_EXECUTION_PATHS  # noqa: E402


def observation_protocol_view(context) -> dict:
    """One validated table; frozen keys retain execution and request identity."""
    from copy import deepcopy
    from .method_view import method_entries
    executable_generation = any(isinstance(c, dict) and c.get("executable")
                                for c in method_entries(context).values())
    entries = {}
    groups = protocol_groups(context.get("observation_protocols", {}), strict=True)
    for protocol_id, rows in sorted(groups.items()):
        protocol = deepcopy(rows[0][1])
        kind = (protocol.get("kind"))
        forms = [form for form in OBSERVATION_EXECUTION_PATHS.get(kind, ())
                 if form != "generated_descendants" or executable_generation]
        reason = ("unregistered_protocol" if kind != "af2_refold" and protocol.get("registered") is not True
                  else "unqualified_protocol" if (protocol.get("qualified") is not True
                      and protocol.get("qualification_status") != "not_requested")
                  else "unknown_observation_kind" if kind not in OBSERVATIONS
                  else "explicitly_not_executable" if protocol.get("executable") is False
                  else "no_dispatch_path_for_kind" if kind not in OBSERVATION_EXECUTION_PATHS
                  else "no_executable_generation_method" if not forms else None)
        entry = {**protocol, "kind": kind, "input_forms": forms, "executable": reason is None}
        if reason is None:
            entry.pop("unavailable_reason", None)
        else:
            detail = protocol.get("unavailable_reason")
            entry["unavailable_reason"] = (str(detail) if str(detail).startswith(reason + ": ") else f"{reason}: {detail}") if detail and detail != reason else reason
        entries[protocol_id] = entry
    return entries


def shared_context(evidence) -> dict:
    context = evidence.task_context
    if not context or context.get("profile") != goal_profile():
        raise ValueError("Campaign planning needs a current task/capability snapshot")
    if digest({k: v for k, v in context.items() if k != "context_sha256"}) != context.get("context_sha256"):
        raise ValueError("Campaign context hash mismatch")
    return context


def historical_memory_context() -> dict:
    from .cross_campaign_memory import cross_campaign_memory_for_prompt
    memory = cross_campaign_memory_for_prompt()
    return {"cross_campaign_memory": memory} if memory is not None else {}


def prompt_context(evidence) -> dict:
    from .decision_context import prompt_view
    return prompt_view(shared_context(evidence))


def primary_comparison_ref(card: dict):
    """Validate comparison bindings; select only an explicit or unambiguous baseline."""
    refs = card.get('comparison_refs')
    if not isinstance(refs, list):
        raise ValueError('comparison_refs must be a list')
    if 'primary_comparison_ref' in card:
        raise ValueError('Description cards mark primary inside comparison_refs')
    selected = []
    bare_refs = hypothesis_comparison_refs(card)
    for (index, (item, ref)) in enumerate(zip(refs, bare_refs)):
        path = f'comparison_refs[{index}]'
        RecordRef.from_json(ref, path + '.ref')
        if item.get('primary', False):
            if RecordRef.from_json(ref, path + '.ref').kind != 'result':
                raise ValueError('Primary comparison must be a result ref')
            selected.append(ref)
    if len({digest(ref) for ref in bare_refs}) != len(bare_refs):
        raise ValueError('Duplicate comparison reference')
    if len(selected) > 1:
        raise ValueError('At most one primary comparison may be marked')
    return selected[0] if selected else bare_refs[0] if len(bare_refs) == 1 else None


def _has_explicit_primary(card) -> bool:
    raw = card.get('comparison_refs', []) if isinstance(card, dict) else card.comparison_refs
    return any((item.get('primary', False) for item in raw))


def validate_proposal(proposal: dict, path: str = "proposal") -> None:
    """Validate the method/config/input binding, without inventing scientific choices."""
    if not isinstance(proposal, dict):
        raise ValueError(f"{path} must be an object")
    if set(proposal) - {"method_family", "config_delta", "execution_parent_ref"}:
        raise ValueError(f"{path} contains unknown proposal fields")
    if not isinstance(proposal.get("method_family"), str) or not proposal["method_family"]:
        raise ValueError(f"{path} needs method_family")
    if not isinstance(proposal.get("config_delta", {}), dict):
        raise ValueError(f"{path}.config_delta must be native parameter object")
    if proposal.get("execution_parent_ref") is not None:
        if RecordRef.from_json(proposal["execution_parent_ref"],
                               f"{path}.execution_parent_ref").kind != "result":
            raise ValueError("Execution parent must be a typed result ref")


def validate_intent(card: dict) -> None:
    hypothesis_record_type(card)
    if card.get("intent") not in INTENTS:
        raise ValueError("Invalid campaign card intent")
    if not isinstance(card.get("description"), str) or not card["description"].strip():
        raise ValueError("Missing description")
    proposals = card.get("proposals")
    if not isinstance(proposals, list):
        raise ValueError("proposals must be a list")
    for index, proposal in enumerate(proposals):
        validate_proposal(proposal, f"proposals[{index}]")
    primary_comparison_ref(card)
    needs_observations = card["intent"] != "structural_improvement"
    observations = card.get('requested_observations', [])
    if not isinstance(observations, list) or (needs_observations and (not observations)):
        raise ValueError('Explicit requested observations required')
    from .observations.requests import normalize_item
    seen = set()
    for (obs_index, raw_observation) in enumerate(observations):
        obs = normalize_item(raw_observation)
        if not isinstance(obs, dict) or obs.get('kind') not in OBSERVATIONS:
            raise ValueError('Unknown observation kind')
        for key in ('request_id', 'protocol_id'):
            if not isinstance(obs.get(key), str) or not obs[key].strip():
                raise ValueError(f'Observation needs {key}')
        if obs['request_id'] in seen:
            raise ValueError('Duplicate observation request ID')
        seen.add(obs['request_id'])
        if obs.get('input_role') == 'generated_descendants':
            if 'input_ref' in obs:
                raise ValueError('Ambiguous observation input')
        else:
            input_ref = obs.get('input_ref')
            if isinstance(input_ref, dict) and input_ref.get('kind') == 'batch':
                raise ValueError(f'obs[{obs_index}]: batch is not a result. '
                                 'Copy the shown result ref for an existing output.')
            RecordRef.from_json(input_ref, f'requested_observations[{obs_index}].input_ref')
        if 'sample_models' in obs or 'sample_seeds' in obs:
            from .observations.requests import validate_items, ITEM_FIELDS, OPTIONAL_FIELDS
            if 'input_ref' not in obs:
                raise ValueError('Sample selection requires an explicit observation input_ref')
            validate_items([{k: v for (k, v) in obs.items() if k in ITEM_FIELDS | OPTIONAL_FIELDS}])


# A proposal is not a complete action; it lacks the request_id, snapshot_id,
# reason_refs and reason of an action. This is stated on the object the model reads,
# not only in the system prompt, because the typical omission is reason_refs on an
# evaluate_more built from a proposal.
OBSERVATION_PROPOSAL_COMPLETION = (
    "Not a complete action: supply every action_schema.required field, reason_refs included.")


def observation_only(card: dict) -> bool:
    """Every requested observation names an exact input_ref (no new generation asked)."""
    observations = card.get("requested_observations")
    return (card.get("intent") in {"evidence_acquisition", "mechanism_test"} and isinstance(observations, list)
            and bool(observations) and all(isinstance(o, dict) and "input_ref" in o and "input_role" not in o
                                           for o in observations))


def observation_proposals(hypotheses, context) -> list[dict]:
    """Exact evaluate_more forms for this tick's cards' input_ref observations.

    Each input ref is mapped to its subject batch through the snapshot rows'
    ``batch_id``. A proposal is presentation for the Supervisor, never authority:
    only a validated ``evaluate_more`` action admits observations.

    A proposal carries ``action`` and ``subject_ref``, so it is action-shaped
    while missing required context/evidence/explanation fields; an
    ``evaluate_more`` copied from it without ``reason_refs`` is rejected with
    ``Missing scientific action fields``. ``completion`` states on the object itself
    that it is not a complete action. It deliberately does **not** supply the
    missing fields: ``reason_refs`` is the recorded justification for spending GPU
    time, so the model must choose it, not the controller.
    """
    rows = {digest(r['ref']): r for r in context.get('input_rows', [])}
    out = []
    for hypothesis in hypotheses:
        (by_batch, unmapped) = ({}, [])
        for observation in hypothesis.requested_observations or []:
            if not isinstance(observation, dict) or 'input_ref' not in observation:
                continue
            item = {'request_id': observation.get('request_id'), 'kind': observation.get('kind'), 'protocol_id': observation.get('protocol_id'), 'input_ref': observation['input_ref'], 'hypothesis_id': hypothesis.hypothesis_id}
            item.update({key: observation[key] for key in ('sample_models', 'sample_seeds') if key in observation})
            try:
                row = rows.get(digest(observation['input_ref']))
            except (TypeError, ValueError):
                row = None
            if row is None or row.get('batch_id') is None:
                unmapped.append({'request_id': item['request_id'], 'reason': 'input ref absent from this snapshot' if row is None else 'input is not a native final or canonical L row of any batch'})
            else:
                by_batch.setdefault(row['batch_id'], []).append(item)
        for (batch_id, items) in by_batch.items():
            out.append({'hypothesis_id': hypothesis.hypothesis_id, 'action': 'evaluate_more', 'subject_ref': {'archive_id': context['archive_id'], 'kind': 'batch', 'local_id': batch_id}, 'observation_requests': items[:16], 'request_count': len(items), 'completion': OBSERVATION_PROPOSAL_COMPLETION})
        if unmapped:
            out.append({'hypothesis_id': hypothesis.hypothesis_id, 'unmapped_inputs': unmapped[:4], 'unmapped_count': len(unmapped), 'executable': False})
    return out


def _check_native_value(name: str, rule: dict, value):
    import math
    if "enum" in rule:
        from .methods.capability import normalize_category
        try:
            return normalize_category(value, rule["enum"])
        except ValueError:
            raise ValueError(f"Unsupported native value: {name}") from None
    else:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Nonfinite native parameter: {name}")
        if rule.get("type") == "integer" and type(value) is not int:
            raise ValueError(f"Integral native parameter required: {name}")
        if value < rule.get("minimum", -math.inf) or value > rule.get("maximum", math.inf):
            raise ValueError(f"Outside qualified native domain: {name}")
        if "exclusiveMinimum" in rule and value <= rule["exclusiveMinimum"]:
            raise ValueError(f"Outside qualified native domain: {name}")
    return value


def omitted_parameter_values(family: str, values: dict, defaults: dict | None = None) -> dict:
    """The value each omitted tabled parameter actually runs with.

    That is its recorded initial default (``omitted_parameter_defaults``, the view the Planner
    is shown), except a recipe refinement member of an explicitly disabled refinement unit
    (refinement_algorithm "" and no greedy knob): it inherits the pinned native (official)
    value. The rule is ``official_defaults.omitted_refinement_value``, the
    same rule as ``fill_initial`` (what the executor runs)."""
    from .methods.official_defaults import omitted_refinement_value, view
    defaults = defaults if defaults is not None else (view(family) or {})
    return {name: omitted_refinement_value(family, name, values, row)
            for name, row in defaults.items() if name not in values}


def fixed_native_value(rule, *, otherwise):
    """Return the sole permitted value, if the operator's domain determines one."""
    choices = rule.get("enum", ())
    if len(choices) == 1:
        return choices[0]
    if "minimum" in rule and rule["minimum"] == rule.get("maximum"):
        return rule["minimum"]
    return otherwise


def native_parameters(capability: dict, values: dict, family: str | None = None, *, build_candidate=False) -> dict:
    """Validate explicit settings and the effective defaults of omitted optional settings.

    Only candidate construction can record a value fixed by the operator. At admission
    the saved candidate is immutable and its settings must already be executable.
    """
    domains = capability["native_parameters"]
    if not isinstance(values, dict) or set(values) - set(domains):
        raise ValueError("Unknown native parameter")
    if build_candidate:
        values = {**{name: rule["const"] for name, rule in domains.items() if "const" in rule}, **values}
    missing = sorted(name for name, rule in domains.items() if rule.get("required") is True and name not in values)
    if missing:
        raise ValueError("Missing qualified native parameter: " + ", ".join(missing))
    normalized = {name: _check_native_value(name, domains[name], value)
                  for name, value in values.items()}
    if family is not None:
        defaults = capability.get("omitted_parameter_defaults")
        if build_candidate:
            # Record an operator-fixed override in the candidate before hashing or ranking it.
            for name, initial in omitted_parameter_values(family, normalized, defaults).items():
                rule = domains.get(name, {})
                fixed = fixed_native_value(rule, otherwise=initial)
                if fixed != initial:
                    normalized[name] = _check_native_value(name, rule, fixed)
        if family.startswith("complexa_"):
            from .methods.official_defaults import refinement_algorithm
            refinement_algorithm(normalized)
        elif family == "bindcraft2":
            from .length_policy import candidate_length_range
            candidate_length_range(normalized)
        omitted = omitted_parameter_values(family, normalized, defaults)
        for name, value in sorted(omitted.items()):
            if name not in domains:
                continue  # not LLM-selectable here; the receipt's initial-default containment covers it
            try:
                _check_native_value(name, domains[name], value)
            except ValueError:
                raise ValueError(f"Omitted native parameter {name} would run its default {value!r}, which is "
                                 f"outside the qualified domain {domains[name]}; state it explicitly") from None
    return normalized


def isolate_cards(obj, validate):
    """Schema stage: drop only invalid cards, keeping each card's exact reason.

    Returns (obj_with_valid_cards, rejections) or None when the failure is not
    card-local (top-level fields), in which case the whole output stays rejected.
    """
    cards = obj.get("cards") if isinstance(obj, dict) else None
    if not isinstance(cards, list) or not cards:
        return None
    ok, why = validate(obj)
    if ok or not str(why).startswith("card["):
        return None
    # Top-level fields must be valid on their own; an empty card list fails only the card-count rule.
    top_ok, top_why = validate({**obj, "cards": []})
    if not top_ok and not str(top_why).startswith("no_cards"):
        return None
    kept, rejected = [], []
    for index, card in enumerate(cards):
        ok, why = validate({**obj, "cards": [card]})
        if ok:
            kept.append(card)
        else:
            reason = str(why).replace("card[0]", f"card[{index}]", 1)
            rejected.append({"index": index, "reason": reason,
                             "card_sha256": digest(card) if _jsonable(card) else None})
    if not rejected or not kept:
        return None
    return {**obj, "cards": kept}, rejected


def _jsonable(value):
    try:
        digest(value)
        return True
    except (TypeError, ValueError):
        return False


def _card_rejection(code, reason, hypothesis, context, family=None):
    from .execution.control_actions import ActionRejected
    return ActionRejected(code, reason, subject_ref={"archive_id": context["archive_id"], "kind": "hypothesis",
                                                     "local_id": hypothesis.hypothesis_id},
                          details={"method_family": family, "card_sha256": digest(_card_body(hypothesis))})


def _card_body(hypothesis):
    from .schemas import to_jsonable
    return to_jsonable(hypothesis)


def build_candidates(hypotheses, evidence):
    """Build phase with campaign guards and no yield vetoes."""
    return build_with_rejections(hypotheses, evidence)[0]


def unexecutable_observation(hypothesis, context):
    """Validation side: the first requested observation that cannot execute now.

    Uses the same split as the prompt (observation_protocol_view): a protocol must
    be qualified, have a wired dispatch path for its kind, and accept the
    requested input form. Returns ``(protocol_id, reason)`` or None.
    """
    from .observations.requests import normalize_item
    protocols = observation_protocol_view(context)
    for raw_observation in hypothesis.requested_observations:
        observation = normalize_item(raw_observation)
        protocol_id = observation.get("protocol_id")
        protocol = protocols.get(protocol_id)
        form = "generated_descendants" if observation.get("input_role") == "generated_descendants" else "input_ref"
        if protocol is None or not protocol.get("executable"):
            return raw_observation.get("protocol_id"), (protocol or {}).get(
                "unavailable_reason", "protocol_not_configured")
        if protocol.get("kind") != observation.get("kind"):
            return raw_observation.get("protocol_id"), "observation_kind_differs_from_protocol"
        if form not in protocol.get("input_forms", ()):
            return raw_observation.get("protocol_id"), f"input_form_not_executable:{form}"
    return None


def _comparison_absent(index, ref, rows):
    """Which comparison failed the exact-snapshot check, and why.

    Two common causes are named separately: a summary_ref (kind evidence) cited as a
    comparison, and a result ref whose row_sha256 was miscopied."""
    field = f"comparison_refs[{index}]"
    if ref.get("kind") != "result":
        return (f"Comparison is not a measured result row: {field} has kind {ref.get('kind')!r} "
                f"({ref.get('local_id')}); compare result rows of task_context.input_rows, or use "
                "comparison_refs=[] with any useful explanation in description")
    same = any(all(row["ref"].get(k) == ref.get(k) for k in ("archive_id", "kind", "local_id")) for row in rows)
    return (f"Comparison absent from exact current snapshot: {field} (result {ref.get('local_id')}): "
            + ("its row_sha256 differs from that row's current hash; copy the ref exactly" if same
               else "no such result row in this snapshot"))


def build_with_rejections(hypotheses, evidence):
    """Build per card and family; one invalid card never discards another."""
    from .schemas import ActionCandidate, to_jsonable
    context = shared_context(evidence)
    rows = context['input_rows']
    allowed_refs = {digest(row['ref']): row for row in rows}
    (out, rejections) = ([], [])
    for hypothesis in hypotheses:
        try:
            validate_intent(to_jsonable(hypothesis))
            primary_ref = primary_comparison_ref(to_jsonable(hypothesis))
            primary = allowed_refs.get(digest(primary_ref)) if primary_ref else None
            for (index, ref) in enumerate(hypothesis_comparison_refs(hypothesis)):
                if allowed_refs.get(digest(ref)) is None:
                    raise ValueError(_comparison_absent(index, ref, rows))
        except (ValueError, TypeError, KeyError) as exc:
            rejections.append(_card_rejection('card_contract_invalid', str(exc), hypothesis, context))
            continue
        if not hypothesis_action_families(hypothesis) and observation_only(to_jsonable(hypothesis)):
            unmapped = [p for p in observation_proposals([hypothesis], context) if p.get('unmapped_inputs')]
            if unmapped:
                rejection = _card_rejection('observation_input_invalid', 'Observation input is not a batch final/L row of this snapshot: ' + unmapped[0]['unmapped_inputs'][0]['reason'], hypothesis, context)
                rejection.details.update(unmapped_inputs=unmapped[0]['unmapped_inputs'])
                rejections.append(rejection)
                continue
        blocked = unexecutable_observation(hypothesis, context)
        if blocked is not None:
            rejection = _card_rejection('observation_unavailable', f'Requested observation {blocked[0]!r} is not executable now: {blocked[1]}', hypothesis, context)
            rejection.details.update(protocol_id=blocked[0], observation_reason=blocked[1])
            rejections.append(rejection)
            continue
        seen_candidates = set()
        proposals = hypothesis_proposals(hypothesis)
        for proposal in proposals:
            family = proposal['method_family']
            try:
                candidate = _build_family(hypothesis, family, context, evidence, allowed_refs, primary, primary_ref, ActionCandidate, proposal=proposal)
                if candidate.candidate_id not in seen_candidates:
                    seen_candidates.add(candidate.candidate_id)
                    out.append(candidate)
            except _Rejected as exc:
                rejection = _card_rejection(exc.code, str(exc), hypothesis, context, family)
                rejection.details['proposal'] = deepcopy(proposal)
                rejections.append(rejection)
            except (ValueError, TypeError, KeyError) as exc:
                rejection = _card_rejection('card_build_invalid', str(exc), hypothesis, context, family)
                rejection.details['proposal'] = deepcopy(proposal)
                rejections.append(rejection)
    return (out, rejections)


class _Rejected(ValueError):
    def __init__(self, code, reason):
        super().__init__(reason)
        self.code = code


def _build_family(hypothesis, family, context, evidence, allowed_refs, primary, primary_ref, ActionCandidate, *, proposal):
    capability = context['capabilities'].get(family)
    if capability is None or not capability['executable']:
        raise _Rejected('method_unavailable', f'{family} is not a currently executable capability')
    if not capability.get('runtime_bucket_id'):
        raise _Rejected('runtime_binding_missing', f'{family} has no resolved runtime binding')
    parent = None
    execution_parent_ref = proposal.get('execution_parent_ref')
    comparison_refs = hypothesis_comparison_refs(hypothesis)
    explicit_primary = _has_explicit_primary(hypothesis)
    if capability['requires_parent_pdb']:
        if execution_parent_ref is not None:
            parent = allowed_refs.get(digest(execution_parent_ref))
            if parent is None:
                raise _Rejected('execution_parent_invalid', 'Execution parent absent from exact current snapshot')
        elif not explicit_primary and len(comparison_refs) > 1:
            raise _Rejected('execution_parent_ambiguous', f'{family} needs an execution parent or an explicitly selected primary when comparison_refs has more than one entry')
        elif primary is not None:
            parent = primary
        else:
            raise _Rejected('execution_parent_missing', f'{family} requires an execution parent or measured comparison')
        if parent['ref']['kind'] != 'result' or parent['ref']['archive_id'] != context['archive_id']:
            raise _Rejected('execution_parent_invalid', 'Execution parent needs registered local import')
    elif execution_parent_ref is not None:
        raise _Rejected('execution_parent_invalid', 'Method does not accept an execution parent')
    try:
        proposed_params = proposal.get('config_delta', {})
        rule = capability["native_parameters"].get("binder_length", {})
        if "proposal_sampling_range" in rule:
            from .controller import RUN_SEED
            from .length_policy import materialize_exact_length
            proposed_params = materialize_exact_length(
                proposed_params, rule, seed=RUN_SEED,
                proposal_key=[evidence.tick_id, hypothesis.hypothesis_id, proposal])
        params = native_parameters(capability, proposed_params, family, build_candidate=True)
    except ValueError as exc:
        raise _Rejected('native_parameter_invalid', str(exc)) from exc
    contract = intent_fields(hypothesis)
    for key in ('description', 'intent', 'comparison_refs', 'requested_observations'):
        contract.pop(key, None)
    contract['snapshot_id'] = context['snapshot_id']
    contract['primary_comparison_ref'] = primary_ref
    contract['execution_parent_ref'] = parent['ref'] if parent else None
    contract['frozen_parent'] = parent.get('frozen_parent') if parent else None
    contract['frozen_metric_reference'] = parent.get('frozen_metric_reference') if parent else None
    if family == 'proton_pottsmpnn_redesign':
        plans = [p for p in context.get('proton_plans', []) if p['center_plan_id'] == params.get('center_plan_id')]
        if len(plans) != 1 or parent is None or plans[0]['parent_ref'] != parent['ref']:
            raise _Rejected('paired_contract', 'Proton requires its exact registered parent and frozen center plan')
        from .proton.contracts import select_execution
        contract['proton_execution'] = select_execution(plans[0]['proton_execution'], params)
    from .observations.requests import normalize_item
    observation_entries = observation_protocol_view(context)
    for raw_observation in hypothesis.requested_observations:
        observation = normalize_item(raw_observation)
        protocol = observation_entries.get(observation['protocol_id'])
        if protocol is None or protocol['kind'] != observation['kind']:
            raise _Rejected('observation_unavailable', 'Requested observation protocol is unavailable')
        if not protocol.get('executable'):
            raise _Rejected('observation_unavailable', 'Requested observation protocol is not executable now')
        if 'input_ref' in observation and digest(observation['input_ref']) not in allowed_refs:
            raise _Rejected('observation_unavailable', 'Observation input is outside snapshot')
    return ActionCandidate(candidate_id=CANDIDATE_ID_PREFIX + digest([evidence.tick_id, hypothesis.hypothesis_id, family, params, contract['execution_parent_ref'], comparison_refs, primary_ref, (contract['frozen_parent'] or {}).get('sha256'), (contract['frozen_metric_reference'] or {}).get('sha256')])[:24], hypothesis_refs=[hypothesis_ref(hypothesis, archive_id=context['archive_id'])], parent_result_id=parent['ref']['local_id'] if parent else None, method_family=family, config_delta=params, intent_contract=contract)


def select_launches(evidence, candidates, supervisor, *, slots, tick_id, fallback_reason):
    """Honor validated global priority; failed reasoning cannot authorize work."""
    from .schemas import LaunchDecision
    context = shared_context(evidence)
    debug = {"policy": "llm_adaptive", "source": "supervisor", "quotas_final": {},
             "clamp_log": [], "snapshot_id": context["snapshot_id"]}
    if supervisor.usage.get("skip_reason") == "no_decision_required" and not candidates:
        return [], {**debug, "source": "system", "stop_reason": "no_decision_required"}
    if fallback_reason or not supervisor.valid or supervisor.abstain:
        return [], {**debug, "stop_reason": "no_new_authority_on_llm_failure_or_abstention"}
    if supervisor.usage.get("resolved_model_status") != "verified":
        return [], {**debug, "stop_reason": "unverified_provider_identity"}
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    # Immediate selection requires an explicit continue. Adaptive ready-pool starts
    # have their own admission path after this wave.
    continued = {a["subject_ref"].get("local_id") for a in (supervisor.actions or [])
                 if isinstance(a, dict) and a.get("action") == "continue"
                 and isinstance(a.get("subject_ref"), dict) and a["subject_ref"].get("kind") == "candidate"}
    chosen, ranked_only = [], []
    for decision in sorted(supervisor.candidate_decisions, key=lambda d: (d.global_rank or 100000, d.candidate_id)):
        if decision.candidate_id not in by_id:
            continue
        if decision.candidate_id not in continued:
            ranked_only.append(decision.candidate_id)
            continue
        if slots is not None and len(chosen) >= slots:
            break
        chosen.append(LaunchDecision(launch_id=f"{LAUNCH_ID_PREFIX}{tick_id}:{decision.candidate_id}", tick_id=tick_id,
            candidate_id=decision.candidate_id, status="selected",
            mode=decision.mode,
            system_reason=None))
    # The controller must reserve all selected leases atomically BEFORE these
    # decisions reach its dispatch queue. Selection itself grants no resources.
    debug["ranked_without_continue"] = ranked_only
    debug["launch_rule"] = "ranked candidates with a continue action, global_rank order, at most dispatch_slots"
    return chosen, debug

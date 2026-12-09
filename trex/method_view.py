"""Private method descriptions joined to their current runtime contracts.

The registry owns execution authority. Raw cards, snapshots and hashes remain
unchanged; this module constructs only a presentation copy.
"""
from __future__ import annotations

from copy import deepcopy

METHOD_DESCRIPTION_KEYS = (
    "role", "knowledge_kind", "inputs", "outputs", "mechanism", "source_refs",
    "card_revision", "source_card_sha256",
)

# A card supplies descriptive facts, never execution authority or native defaults.
_CARD_EXECUTION_FIELDS = frozenset({
    "qualification_status", "executable", "availability", "unavailable_reason",
    "unavailable_class", "scope", "native_parameters", "output_bound_semantics",
    "control_support", "requires_parent_pdb", "resource_class", "solver_profile_id",
    "desired_direction", "omitted_parameter_defaults", "runtime_evidence",
    "limitations", "refinement_cost_model", "parent_criteria", "native_setup",
    "operator_id", "lane_id", "runtime_bucket_id", "qualification_sha256", "receipt_notes",
})


# Only these exact authored clauses are reduced. Unknown/custom facts are kept.
_CX_EXTRA = " sc_scale_noise changes backbone noise only; latent_noise_scale changes local-latent noise independently (native default 0.1). Search-work proxies exclude some refinement costs; use measured GPU-h."
_CX_NOISE = {
    "sc_scale_noise": "Changes backbone noise only.",
    "latent_noise_scale": "Changes local-latent noise independently (native default 0.1)."
}
_CX_COST = "Search-work proxies exclude some refinement costs; use measured GPU-h."
_CX_METRIC_OUTPUT = (
    "complexa_native_ipTM: Complexa af2folding interface confidence, range 0-1, higher is preferred; "
    "its native predictor/interface scope is distinct from canonical AF2 measurements. "
    "complexa_native_pLDDT: 0-100, higher is preferred; complexa_native_iPAE: normalized PAE/(31 angstrom), "
    "lower is preferred; complexa_native_binder_scRMSD: angstrom, lower is preferred. "
    "Compare values under the recorded native protocol and target/interface scope.")
_LIMIT_FACTS = {
    "rfd4_proteina": {
        "Preserve target identity; native geometry is not confidence or affinity and requires canonical L.": ""
    },
    "rfdiffusion3": {
        "Preserve target identity; native geometry is not confidence or affinity and requires canonical L.": ""
    },
    "proteinmpnn_redesign": {
        "Likelihood is not affinity or pH selectivity; descendants require L against the fixed reference.": ""
    },
    "solublempnn_redesign": {
        "Likelihood is not affinity or pH selectivity; descendants require L against the fixed reference.": ""
    },
    "bindcraft2": {
        "Accepted-count goals are not output bounds; intermediate trajectories are not final candidates.": "Accepted-count goals are not output bounds; intermediate trajectories are not final candidates."
    },
    "complexa_beam": {
        "Native reward needs protocol-compatible canonical L evidence before SU credit.": ""
    },
    "complexa_best_of_n": {
        "Replicas are attempts, not independent structural roots or confirmed hits.": "Replica count measures attempts; duplicate outputs can share a structural root."
    },
    "complexa_fk_steering": {
        "This is not reward-gradient steering; resampled copies are not unique proteins.": "Resampling can copy the same trajectory, so copied branches may produce duplicate proteins."
    },
    "complexa_mcts": {
        "Simulation counts are work units; use measured cost and final L, not search reward as experimental binding.": "Simulation count measures search work; measured runtime determines cost."
    },
    "esmfold2_design": {
        "Internal critic scores are native diagnostics, not canonical L; every final requires the selected canonical evaluator.": ""
    },
    "esmfold2_full": {
        "Both L and R use full target. R adds a separate predictor/template profile, not merely more residues; qualified pose rules or review are required for support.": "Both L and R use the full target; R uses a separate predictor/template profile. Pose support follows its configured assessment rules.",
        "Compare the qualified predictor and target scope explicitly; advisory confidence and pose are not canonical SU or experimental binding.": ""
    },
    "proton_pottsmpnn_redesign": {
        "Potts preferences are not pH, pKa or KD predictions; compare within parent and retain L evidence.": "Compare Potts preferences within the same parent."
    },
    "pxdesign": {
        "Raw samples differ from returned binders; verify full-target WT/chain/reference identity and canonical L_full; native scores are separate.": "Raw diffusion samples differ from returned binders.",
        "Raw diffusion samples differ from returned binders. Whole-complex ptx_iptm includes target-target interfaces; ptx_iptm_binder is the pinned Protenix mean of binder-chain pair ipTMs. Consult pairs for multichain targets; these values are not interchangeable or experimental affinity. Native selection and canonical AF2 credit remain separate.": "Raw diffusion samples differ from returned binders. Whole-complex ptx_iptm includes target-target interfaces; ptx_iptm_binder is the pinned Protenix mean of binder-chain pair ipTMs. Consult pair values for multichain targets; these two metrics have different scopes."
    },
    "structure_refilter": {
        "Only the qualified canonical role contributes L/SU; evaluation does not create an independent design root.": "Evaluation does not create an independent design root."
    },
    "arcrefine": {
        "Parent structure and better binding are not guaranteed. Native ipTM is diagnostic, not strict/SU, affinity, pH selectivity or mouse binding. Compare changed children using canonical evaluation and count optimization plus evaluation cost. A matching runtime receipt is required.": "Children can change the parent structure. Report optimization plus evaluation cost."
    }
}


def _append(entry, key, text):
    if not text:
        return
    previous = entry.get(key)
    if previous is None or previous == "":
        entry[key] = text
    elif isinstance(previous, str) and text not in previous:
        entry[key] = previous.rstrip() + " " + text
    elif isinstance(previous, dict):
        _append(previous, "description", text)
    elif not isinstance(previous, str) and key != "mechanism":
        _append(entry, "mechanism", text)


def _migrate_limit(family, entry, text):
    if not isinstance(text, str) or not text.strip():
        return
    known = _LIMIT_FACTS.get(family, {})
    source, has_noise = text, False
    if family.startswith("complexa_") and text.endswith(_CX_EXTRA):
        candidate = text[:-len(_CX_EXTRA)]
        if candidate in known:
            source, has_noise = candidate, True
    match = source if source in known else None
    if match is None:
        _append(entry, "outputs", text)
        return
    _append(entry, "outputs", known[match])
    if has_noise:
        parameters = entry.get("native_parameters")
        for name, meaning in _CX_NOISE.items():
            rule = parameters.get(name) if isinstance(parameters, dict) else None
            if isinstance(rule, dict):
                _append(rule, "description", meaning)
            else:
                _append(entry, "outputs", name + ": " + meaning)
        _append(entry, "outputs", _CX_COST)


def _clean_entry(family, entry):
    if not isinstance(entry, dict):
        return
    original_hash = entry.pop("card_sha256", None)
    if original_hash is not None:
        entry.setdefault("source_card_sha256", original_hash)
    _migrate_limit(family, entry, entry.pop("interpretation_limit", None))
    entry.pop("method_family", None)
    entry.pop("card_revision", None)
    from .output_parsers.native_metrics import COMPLEXA_FAMILIES
    if family in COMPLEXA_FAMILIES:
        _append(entry, "outputs", _CX_METRIC_OUTPUT)


def description_fields(entry):
    """Copy descriptive facts, including custom fields, without runtime authority."""
    if not isinstance(entry, dict):
        return {}
    return {key: deepcopy(value) for key, value in entry.items()
            if key not in _CARD_EXECUTION_FIELDS and key not in {
                "method_family", "interpretation_limit", "card_sha256"}}

def method_entries(context):
    """Read old or merged input as private family entries without granting permission."""
    if not isinstance(context, dict):
        return {}
    previous = context.get("methods")
    result = deepcopy(previous) if isinstance(previous, dict) else {}
    cards = context.get("method_cards")
    card_rows = cards if isinstance(cards, list) else []
    caps = context.get("capabilities")
    cap_rows = caps if isinstance(caps, dict) else {}
    for family in cap_rows:
        result.setdefault(family, {})
    for card in card_rows:
        if not isinstance(card, dict) or not isinstance(card.get("method_family"), str):
            continue
        entry = result.setdefault(card["method_family"], {})
        if not isinstance(entry, dict):
            continue
        for key, value in card.items():
            if key not in _CARD_EXECUTION_FIELDS and key not in {
                    "method_family", "interpretation_limit", "card_sha256"}:
                entry.setdefault(key, deepcopy(value))
        source_hash = card.get("source_card_sha256", card.get("card_sha256"))
        if source_hash is not None:
            entry.setdefault("source_card_sha256", deepcopy(source_hash))
        if "interpretation_limit" in card:
            entry.setdefault("interpretation_limit", deepcopy(card["interpretation_limit"]))
    for family, cap in cap_rows.items():
        if isinstance(cap, dict):
            if not isinstance(result.get(family), dict):
                result[family] = {}
            result[family].update(deepcopy(cap))
        else:
            result[family] = deepcopy(cap)
    for family, entry in result.items():
        _clean_entry(family, entry)
    return result


def merge_method_view(context):
    """Copy a context and replace descriptions/capabilities with methods."""
    result = deepcopy(context)
    if not isinstance(result, dict):
        return result
    if any(key in result for key in ("method_cards", "capabilities", "methods")):
        result["methods"] = method_entries(result)
        result.pop("method_cards", None)
        result.pop("capabilities", None)
    return result

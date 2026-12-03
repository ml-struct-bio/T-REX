"""Full-target geometry flags and ``trex.full-target-geometry-review.v1`` receipts.

For a homotrimer target (physical A,B,C + binder D) under the symmetry-image definition:
per-protomer contacts, placement relative to the configured hotspot cleft (and
its two C3 rotation images), descriptive binder<->trimer heavy-atom distance
counts and proximity to the absent N-terminal region
(mature 1-5) of every protomer. Computed on the frozen design input and on the
complete canonical L prediction of the same molecule.

Chain labels: the design's target chains are assigned to the
campaign chains by the best all-target C-alpha superposition over every chain
permutation (as ``mouse.py``/``r_pose.py``), never by file position, so a
rotated or relabelled design still names the physical configured cleft. The
prediction is labelled through the AF2 report's verified prediction chain map:
the runner exports target segments in its input (= frozen design) chain order
(``metric_scope.physical_export_lengths``), so prediction segment *i* is design
target chain *i*, and the design assignment carries over unchanged.

Status policy (``STATUS_POLICY``): only a mapping error of the frozen design
itself is ``blocked`` (a confirmed wrong mapping); a prediction-label
or configuration (target/hotspot) error is ``review_required`` with the design
flags kept; otherwise ``review_required``. Nothing is ``clear`` unless the
campaign config explicitly selects a versioned automated rule profile (opt-in)
or a human review is bound separately. Every receipt carries
``definition_sha256`` (algorithm version + flags definition + rule profile) and
the receipt path includes it, so a corrected definition recomputes;
``proton.registry.geometry_status`` ignores automated receipts whose definition is not current.
Automated receipts are written under ``<archive>/observations/geometry_reviews``
and every one (including ``review_required``) is published to
``proton_registry/geometry_reviews``. A human/operator review bound to the same
``subject_sha256`` supersedes an automated ``review_required`` (recorded as
``superseded_by``), never a ``blocked``.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..af2_chain_identity import ChainIdentityError, validate_prediction_chains
from ..af2_observation import file_sha256
from ..identity import atomic_json, digest
from . import protocols
from ..native.symmetry import cleft_images  # noqa: F401 - re-exported for existing callers
from .structure import (StructureMappingError, chain_permutations, heavy, kabsch, min_distances, pair_count_below,
                        read_chains, residue_contacts, sequence)

SCHEMA = "trex.full-target-geometry-review.v1"
REVIEWS_DIR = ("observations", "geometry_reviews")
# Bump whenever the computation changes: it enters ``definition_sha256`` and the
# receipt path, so every subject is recomputed and older automated receipts stop counting.
ALGORITHM = "full_target_geometry_flags_v3_no_interface_overlap_alert"
STATUS_POLICY = ("frozen design mapping error -> blocked; prediction-label or configuration error -> "
                 "review_required (design flags kept); otherwise review_required unless an opt-in rule profile decides")
ASSIGNMENT_RULE = "best_all_target_CA_superposition_over_chain_permutations_v1"


class PredictionMappingError(ValueError):
    """The canonical L prediction cannot be labelled (never a design verdict)."""


def definition_sha256(rules: dict | None, target_geometry=None) -> str:
    """Everything that decides an automated receipt: algorithm version, flags definition, rule profile."""
    common = rules is not None and rules['id'] == 'structural_geometry_rules_v1'
    return digest({"algorithm": ALGORITHM, "flags_definition": protocols.geometry_definition(rules['id'] if common else None),
                   "rule_profile": rules, **({'target_geometry': target_geometry} if common else {})})


@lru_cache(maxsize=16)
def _current_definition(profile_id: str | None) -> str:
    return definition_sha256(None if profile_id is None else protocols.geometry_rule_profile(profile_id))


def receipt_definition_current(body: dict) -> bool:
    """Is an automated receipt computed under the current definition of its declared rule profile?"""
    declared = body.get("definition_sha256")
    if not isinstance(declared, str):
        return False  # no definition hash: recompute, never trust
    profile = body.get("rule_profile")
    try:
        if profile and profile.get('id') == 'structural_geometry_rules_v1':
            binding = body.get('target_geometry')
            if binding:
                _verify_geometry_files(binding)
            return declared == definition_sha256(protocols.geometry_rule_profile(profile['id']), binding)
        return declared == _current_definition(None if profile is None else str(profile["id"]))
    except (OSError, KeyError, TypeError, ValueError):
        return False


def hotspot_ordinals(target_pdb: Path, hotspots, chains) -> list[tuple[str, int]]:
    structure = read_chains(target_pdb)
    out = []
    for token in hotspots:
        match = re.fullmatch(r"([A-Za-z0-9])(-?\d+)([A-Za-z]?)", str(token))
        if not match or match[1] not in chains or match[1] not in structure:
            raise StructureMappingError(f"Unmapped hotspot {token}")
        numbers = [(r.number, r.icode) for r in structure[match[1]]]
        key = (int(match[2]), match[3])
        if key not in numbers:
            raise StructureMappingError(f"Hotspot {token} absent from the target structure")
        out.append((match[1], numbers.index(key)))
    if not out:
        raise StructureMappingError("No configured hotspot cleft")
    return out


def structure_flags(path: Path, *, chain_map: dict, binder_chain: str, campaign_chains, target_sequences: dict,
                    hotspots, definition: dict) -> dict:
    """Raw flags of one complex; residue correspondence by checked sequence ordinal."""
    chains = read_chains(path)
    targets = {}
    for chain in campaign_chains:
        source = chain_map[chain]
        if source not in chains or sequence(chains[source]) != target_sequences[chain]:
            raise StructureMappingError(f"Target chain {chain} (structure chain {source}) is missing or changed")
        targets[chain] = chains[source]
    if binder_chain not in chains:
        raise StructureMappingError("Binder chain missing")
    binder = chains[binder_chain]
    b_xyz, _ = heavy(binder)
    contact, severe = definition["contact_A"], definition["overlap_severe_proxy_A"]
    per = {}
    for chain, residues in targets.items():
        t_xyz, _ = heavy(residues)
        pairs = residue_contacts(binder, residues, contact)
        per[chain] = {"contact_target_residues": len({j for _, j in pairs}),
                      "contact_binder_residues": len({i for i, _ in pairs}),
                      "min_heavy_atom_distance_A": float(min_distances(b_xyz, t_xyz).min()),
                      f"heavy_atom_pairs_below_{severe}A": pair_count_below(b_xyz, t_xyz, severe)}
    clefts = []
    images = cleft_images(hotspots, campaign_chains) if definition.get('symmetry_images', True) else [hotspots]
    for index, cleft in enumerate(images):
        distances = []
        for chain, ordinal in cleft:
            if ordinal >= len(targets[chain]):
                raise StructureMappingError("Hotspot ordinal outside target chain")
            h_xyz = np.asarray(list(targets[chain][ordinal].atoms.values()))
            distances.append(float(min_distances(h_xyz, b_xyz).min()))
        clefts.append({"cleft_index": index, "configured": index == 0,
                       "residues": [f"{c}{targets[c][k].number}{targets[c][k].icode}" for c, k in cleft],
                       "binder_min_distance_A": distances, "engaged": all(d <= contact for d in distances),
                       "max_of_min_distances_A": max(distances)})
    occupied = min(clefts, key=lambda c: (c["max_of_min_distances_A"], c["cleft_index"]))
    reach = definition['missing_region']['reach_A'] if definition.get('missing_region') else None
    missing = {}
    for chain, residues in (targets.items() if reach is not None else []):
        anchor = residues[0].atoms.get("N")
        if anchor is None:
            raise StructureMappingError(f"N-terminal anchor N atom missing on chain {chain}")
        distance = float(min_distances(anchor[None, :], b_xyz).min())
        missing[chain] = {"anchor_residue": f"{chain}{residues[0].number}", "binder_min_distance_A": distance,
                          "within_reach": distance <= reach}
    severe_key = f"heavy_atom_pairs_below_{severe}A"
    totals = {severe_key: sum(p[severe_key] for p in per.values())}
    return {"per_protomer": per, "protomers_contacted": sorted(c for c, p in per.items() if p["contact_target_residues"]),
            "clefts": clefts, "configured_cleft_engaged": clefts[0]["engaged"],
            "occupied_cleft_index": occupied["cleft_index"], "occupied_cleft_is_configured": occupied["cleft_index"] == 0,
            "missing_N_terminal_region": missing,
            "missing_region_min_distance_A": min((m["binder_min_distance_A"] for m in missing.values()), default=None),
            "trimer_overlap_totals": totals, "binder_residues": len(binder)}


def _verify_geometry_files(binding):
    for ref in binding['files'].values():
        if file_sha256(Path(ref['path'])) != ref['sha256']:
            raise StructureMappingError('Full-target geometry input changed')


def context_flags(path, *, chain_map, binder_chain, binding, definition):
    """Use the existing overlap cutoffs for atoms omitted from the design crop."""
    if binding is None:
        return {'status': 'unknown', 'reason': 'full_target_context_not_supplied'}
    _verify_geometry_files(binding)
    complex_chains = read_chains(Path(path))
    full = read_chains(Path(binding['files']['full_pdb']['path']))
    for c in binding['target_chains']:
        if sequence(complex_chains[chain_map[c]]) != binding['target_sequences'][c]:
            raise StructureMappingError('Complex target differs from the bound crop')
    fixed = np.asarray([complex_chains[chain_map[c]][i].ca for c, i, _, _ in binding['pairs']])
    mobile = np.asarray([full[c][j].ca for _, _, c, j in binding['pairs']])
    rotation, translation, fit = kabsch(mobile, fixed)
    covered = {(c, j) for _, _, c, j in binding['pairs']}
    omitted = [r for c in full for j, r in enumerate(full[c]) if (c, j) not in covered]
    bx, _ = heavy(complex_chains[binder_chain])
    ox = np.asarray([a for r in omitted for a in r.atoms.values()]).reshape(-1, 3)
    ox = ox @ rotation + translation
    totals = {f'heavy_atom_pairs_below_{definition[k]}A': pair_count_below(bx, ox, definition[k]) if len(ox) else 0
              for k in ('overlap_severe_proxy_A',)}
    return {'status': 'unknown' if binding['unresolved_regions'] else 'complete',
            'unresolved_regions': binding['unresolved_regions'], 'target_fit_rmsd_A': fit,
            'omitted_observed_residues': len(omitted), 'overlap_totals': totals,
            'basis': 'Supplied observed full structure; no inference of absent coordinates or symmetry'}


def _with_context(flags, path, *, chain_map, binder_chain, binding, definition):
    if definition.get('symmetry_images', True):
        return flags  # Symmetry-image definitions add no full-context flags.
    try:
        context = context_flags(path, chain_map=chain_map, binder_chain=binder_chain, binding=binding, definition=definition)
    except StructureMappingError as exc:
        # An unresolved full-context fit is not proof that the design is wrong.
        context = {'status': 'unknown', 'reason': f'full_target_mapping_unresolved: {exc}'}
    flags['full_context'] = context
    for key, value in context.get('overlap_totals', {}).items():
        flags['trimer_overlap_totals'][key] += value
    return flags


def _selected(flags, structure):
    """Structures a rule refers to that were actually computed (an unresolved prediction is absent)."""
    if structure == "both":
        return list(flags.values())
    return [flags[structure]] if structure in flags else []


def _blocked_by_rules(flags: dict, rules: dict) -> str | None:
    for rule in rules["blocked_if_any"]:
        for value in _selected(flags, rule["structure"]):
            if value["trimer_overlap_totals"][f"heavy_atom_pairs_below_{rule['pairs_below_A']}A"] >= rule["min_pairs"]:
                return f"rule {rules['id']}: >= {rule['min_pairs']} binder-trimer heavy-atom pairs < {rule['pairs_below_A']} A"
    return None


def _rule_status(flags: dict, rules: dict) -> tuple[str, str]:
    blocked = _blocked_by_rules(flags, rules)
    if blocked:
        return "blocked", blocked
    for rule in rules["clear_if_all"]:
        for value in _selected(flags, rule["structure"]):
            if rule.get('full_context_complete') and value.get('full_context', {}).get('status') != 'complete':
                return 'review_required', 'configured full-target context is unknown or has unresolved regions'
            if "configured_cleft_engaged" in rule and value["configured_cleft_engaged"] is not rule["configured_cleft_engaged"]:
                return "review_required", f"rule {rules['id']}: configured cleft not engaged"
            if "missing_region_min_distance_gt_A" in rule and not value["missing_region_min_distance_A"] > rule["missing_region_min_distance_gt_A"]:
                return "review_required", f"rule {rules['id']}: binder within reach of the absent N-terminal region"
    return "clear", f"rule {rules['id']}: all clear conditions met"


def design_chain_assignment(design: dict, design_targets, campaign_chains, reference: dict) -> dict:
    """Campaign chain -> design chain by the best all-target CA fit over every permutation.

    ``design``/``reference`` are ``read_chains`` results (reference = the frozen
    campaign target). Only permutations whose chains carry the campaign chain's
    exact sequence are fitted; the minimum RMSD wins, ties broken by the
    lexicographic design-chain order. All fits and the margin to the runner-up
    are recorded (a small margin means a near-symmetric relabelling).
    """
    design_targets, campaign_chains = list(design_targets), list(campaign_chains)
    if len(design_targets) != len(campaign_chains) or len(set(design_targets)) != len(design_targets):
        raise StructureMappingError("Design chain map does not cover the campaign target chains")
    for chain in design_targets:
        if chain not in design:
            raise StructureMappingError(f"Design target chain {chain} is missing")
    fits = []
    for perm in chain_permutations(design_targets):
        mapping = {c: perm[d] for c, d in zip(campaign_chains, design_targets)}
        if any(sequence(design[mapping[c]]) != sequence(reference[c]) for c in campaign_chains):
            continue
        mobile = np.asarray([r.ca for c in campaign_chains for r in design[mapping[c]]])
        fixed = np.asarray([r.ca for c in campaign_chains for r in reference[c]])
        _, _, value = kabsch(mobile, fixed)
        fits.append({"campaign_to_design": mapping, "target_ca_rmsd_A": value})
    if not fits:
        raise StructureMappingError("No design chain assignment carries the campaign target sequences")
    ranked = sorted(fits, key=lambda f: (f["target_ca_rmsd_A"], [f["campaign_to_design"][c] for c in campaign_chains]))
    best = ranked[0]
    return {"rule": ASSIGNMENT_RULE, "selected": dict(best["campaign_to_design"]),
            "target_ca_rmsd_A": best["target_ca_rmsd_A"],
            "margin_to_next_A": (ranked[1]["target_ca_rmsd_A"] - best["target_ca_rmsd_A"]) if len(ranked) > 1 else None,
            "file_order_identity": all(best["campaign_to_design"][c] == d for c, d in zip(campaign_chains, design_targets)),
            "fits": fits}


def prediction_chain_map(report: dict, prediction: Path, predicted: dict, *, design_targets, design_binder: str,
                         assignment: dict) -> tuple[dict, str, dict]:
    """Campaign chain -> prediction chain through the AF2 report's verified chain map.

    Raises :class:`PredictionMappingError` (or ``ChainIdentityError``) when the
    report cannot prove the labels; never a design verdict.
    """
    design_targets = list(design_targets)
    inputs = [c.strip() for c in str(report.get("target_chain") or "").split(",") if c.strip()]
    if inputs != design_targets or str(report.get("binder_chain") or "") != design_binder:
        raise PredictionMappingError("AF2 input chains differ from the frozen design chain map")
    if report.get("prediction_chain_error"):
        raise PredictionMappingError(f"AF2 report has no prediction chain map: {report['prediction_chain_error']}")
    mapping = validate_prediction_chains(report.get("prediction_chains"), prediction)
    targets, binder = list(mapping["target_chains"]), mapping["binder_chain"]
    if len(targets) != len(inputs) or [c for c in predicted if c != binder] != targets:
        raise PredictionMappingError("Prediction target chains are not in exported segment order")
    segment_proof = None
    if len(inputs) > 1:
        # Identical subunits: segment order is proven by the runner's physical
        # export (restore_output_chain_boundaries), never by sequence matching.
        segment_proof = (report.get("metric_scope") or {}).get("physical_export_lengths")
        if segment_proof != [len(predicted[c]) for c in targets] + [len(predicted[binder])]:
            raise PredictionMappingError("Prediction segment order is not proven by physical_export_lengths")
    position = {chain: index for index, chain in enumerate(inputs)}
    chain_map = {c: targets[position[d]] for c, d in assignment.items()}
    return chain_map, binder, {"rule": "af2_report_prediction_chains_by_input_segment_order_v1",
                               "input_target_chains": inputs, "prediction_target_chains": targets,
                               "prediction_binder_chain": binder, "physical_export_lengths": segment_proof,
                               "campaign_to_prediction": chain_map}


def rule_profile(adapter):
    config = (adapter.config.get("campaign", {}) or {}).get("geometry_review", {}) or {}
    profile_id = config.get("rule_profile")
    return None if profile_id is None else protocols.geometry_rule_profile(profile_id)


def review_required(config) -> bool:
    """Honor the frozen review contract; new preparations explicitly disable it.

    Absence keeps manual/automatic review enabled. Disabled means
    neither generating reviews nor requiring their status downstream; it never
    means that an unmeasured structure passed a geometry check.
    """
    review = (config.get("campaign") or {}).get("geometry_review") or {}
    value = review.get("enabled", True)
    if type(value) is not bool:
        raise ValueError("geometry_review.enabled must be boolean")
    return value


def enabled(adapter) -> bool:
    if not review_required(adapter.config):
        return False
    config = (adapter.config.get("campaign", {}) or {}).get("geometry_review", {}) or {}
    from ..campaign_profiles import STRUCTURAL_PROFILES
    if getattr(adapter, 'observation_profile', None) in STRUCTURAL_PROFILES:
        return config.get('enabled') is True and config.get('rule_profile') == 'structural_geometry_rules_v1'
    return False


def review(adapter, obligation: dict, l_report_path: Path) -> dict:
    """Compute flags for one complete canonical primary L and return the receipt body."""
    rules = rule_profile(adapter)
    definition = protocols.geometry_definition(rules['id'] if rules else None)
    binding = ((adapter.config.get('campaign') or {}).get('geometry_review') or {}).get('target_binding')
    frozen = obligation["frozen_input"]
    report = json.loads(Path(l_report_path).read_text())
    prediction = Path(report["metrics"]["predicted_pdb"])
    if not prediction.is_absolute():
        prediction = Path(l_report_path).parent / prediction
    campaign = list(adapter.target.chain_ids)
    design_targets = list(frozen["chain_map"]["target_chains"])
    binder = frozen["chain_map"]["binder_chain"]
    files = {str(Path(frozen["path"])): frozen["file_sha256"], str(Path(l_report_path)): file_sha256(Path(l_report_path)),
             str(prediction): file_sha256(prediction)}
    if binding:
        _verify_geometry_files(binding)
        files.update({ref['path']: ref['sha256'] for ref in binding['files'].values()})
    if report.get("prediction_sha256") != files[str(prediction)]:
        raise ValueError("Canonical L prediction changed since its receipt")
    flags, mapping, status, basis, prediction_error = {}, {}, None, None, None
    try:  # configuration: the frozen campaign target and its configured cleft
        target = read_chains(adapter.target_pdb)
        sequences = {c: sequence(target[c]) for c in campaign}
        spots = hotspot_ordinals(adapter.target_pdb, adapter.target.hotspots, campaign)
    except (StructureMappingError, KeyError, OSError) as exc:
        status, basis = "review_required", f"configuration_error: {type(exc).__name__}: {exc}"
    if status is None:
        common = dict(campaign_chains=campaign, target_sequences=sequences, hotspots=spots, definition=definition)
        try:  # the frozen design itself: a confirmed wrong mapping is blocked
            design = read_chains(Path(frozen["path"]))
            assignment = design_chain_assignment(design, design_targets, campaign, target)
            mapping["frozen_design_input"] = assignment
            flags["frozen_design_input"] = structure_flags(Path(frozen["path"]), chain_map=assignment["selected"],
                                                           binder_chain=binder, **common)
            flags['frozen_design_input'] = _with_context(flags['frozen_design_input'], Path(frozen['path']),
                chain_map=assignment['selected'], binder_chain=binder, binding=binding, definition=definition)
        except StructureMappingError as exc:
            status, basis = "blocked", f"design_mapping_error: {exc}"
    if status is None:
        try:  # prediction labels: unresolved -> review_required, never blocked
            predicted = read_chains(prediction)
            chain_map, predicted_binder, provenance = prediction_chain_map(
                report, prediction, predicted, design_targets=design_targets, design_binder=binder,
                assignment=assignment["selected"])
            mapping["canonical_L_prediction"] = provenance
            flags["canonical_L_prediction"] = structure_flags(prediction, chain_map=chain_map,
                                                              binder_chain=predicted_binder, **common)
            flags['canonical_L_prediction'] = _with_context(flags['canonical_L_prediction'], prediction,
                chain_map=chain_map, binder_chain=predicted_binder, binding=binding, definition=definition)
        except (StructureMappingError, PredictionMappingError, ChainIdentityError, KeyError, TypeError) as exc:
            prediction_error = f"prediction_mapping_unresolved: {type(exc).__name__}: {exc}"
    if status is None:
        if prediction_error is not None:
            blocked = _blocked_by_rules(flags, rules) if rules is not None else None
            status, basis = ("blocked", blocked) if blocked else ("review_required", prediction_error)
        elif rules is None:
            status, basis = "review_required", "no automated rule profile selected; flags await review"
        else:
            status, basis = _rule_status(flags, rules)
    reviewer = "automated:" + definition["id"] + (f"+{rules['id']}" if rules else "")
    body = {"schema": SCHEMA, "subject_sha256": frozen["file_sha256"], "subject": "frozen_design_input",
            "target_profile_sha256": digest(adapter.target_profile), "evaluator_profile_sha256": digest(adapter.evaluator),
            "evaluation_key": obligation["evaluation_key"], "molecule_key": obligation["molecule_key"],
            "obligation_id": obligation["obligation_id"], "canonical_evaluation_result_ref": obligation["receipt_ref"],
            "status": status, "status_basis": basis, "status_policy": STATUS_POLICY, "algorithm": ALGORITHM,
            "definition_sha256": definition_sha256(rules, binding), "flags_definition": definition,
            **({'target_geometry': binding} if rules and rules['id'] == 'structural_geometry_rules_v1' else {}),
            "rule_profile": None if rules is None else {"id": rules["id"], "sha256": digest(rules)},
            "chain_assignment": mapping, "flags": flags, "automated": True, "never_auto_clear_without_rule_profile": True,
            "review": {"reviewer": reviewer, "rationale": basis, "files": files},
            "experimental_endpoints": "unmeasured",
            "interpretation": "Geometry proxies for review; not binding, accessibility or pH evidence."}
    if prediction_error is not None:
        body["prediction_mapping_error"] = prediction_error[:500]
    return body


def receipt_path(adapter, obligation, rules) -> Path:
    binding = ((adapter.config.get('campaign') or {}).get('geometry_review') or {}).get('target_binding')
    name = (f"{obligation['frozen_input']['file_sha256']}__{obligation['evaluation_key']}__"
            f"{rules['id'] if rules else 'flags_only'}__{definition_sha256(rules, binding)[:16]}.json")
    return adapter.archive.root.joinpath(*REVIEWS_DIR) / name


def write(adapter, body: dict, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != body:
            raise ValueError("Immutable geometry review changed")
    else:
        atomic_json(path, body)
    published = None
    if body["status"] in {"blocked", "clear", "review_required"}:  # precedence in proton.registry.geometry_status
        registry = adapter.archive.root / "proton_registry" / "geometry_reviews" / path.name
        registry.parent.mkdir(parents=True, exist_ok=True)
        if registry.exists() and json.loads(registry.read_text()) != body:
            raise ValueError("Published geometry review changed")
        if not registry.exists():
            atomic_json(registry, body)
        published = str(registry)
    return {"path": str(path), "sha256": file_sha256(path), "status": body["status"], "published": published}


def ensure_reviews(adapter, state) -> dict:
    """Idempotently review every complete canonical primary L (cheap existence check first)."""
    if not enabled(adapter):
        return {"status": "disabled", "reason": "geometry flags run only for the binder-aligned evaluator with an enabled geometry_review rule profile"}
    from ..schemas import ResultRecord
    try:
        rules = rule_profile(adapter)
    except ValueError as exc:
        return {"status": "unavailable", "reason": str(exc)}
    computed, existing, failed = [], 0, []
    records = None
    from ..campaign_profiles import COMPLEXA_INLINE_SOURCE
    for oid, obligation in sorted(state["obligations"].items()):
        if obligation["status"] != "complete" or not obligation.get("canonical_primary", True):
            continue
        if obligation.get("evaluation_source") == COMPLEXA_INLINE_SOURCE:
            continue  # no canonical L report to review, and never a Proton parent
        path = receipt_path(adapter, obligation, rules)
        if path.exists():
            existing += 1
            if not (adapter.archive.root / "proton_registry" / "geometry_reviews" / path.name).exists():
                try:  # an existing receipt not yet published to the registry
                    write(adapter, json.loads(path.read_text()), path)
                except (OSError, ValueError) as exc:
                    failed.append({"obligation_id": oid, "reason": f"publish: {type(exc).__name__}: {exc}"[:300]})
            continue
        if records is None:
            records = {r.result_id: r for r in adapter.archive.iter_records(ResultRecord)}
        try:
            row = records[obligation["receipt_ref"]["local_id"]]
            report = Path(row.artifacts["af2_report_path"])
            if file_sha256(report) != row.artifacts.get("af2_report_sha256", file_sha256(report)):
                raise ValueError("AF2 report changed")
            computed.append(write(adapter, review(adapter, obligation, report), path))
        except (OSError, KeyError, ValueError, TypeError) as exc:
            failed.append({"obligation_id": oid, "reason": f"{type(exc).__name__}: {exc}"[:300]})
    return {"status": "measured", "rule_profile": rules["id"] if rules else None, "computed": len(computed),
            "existing": existing, "failed": failed[:16], "failed_count": len(failed)}


def load_receipts(archive_root) -> list[dict]:
    directory = Path(archive_root).joinpath(*REVIEWS_DIR)
    out = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        value = json.loads(path.read_text())
        if value.get("schema") == SCHEMA:
            out.append({"path": str(path), "sha256": file_sha256(path), "body": value})
    return out

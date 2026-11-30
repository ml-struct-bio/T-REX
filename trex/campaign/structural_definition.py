"""Resolve three existing inputs into the existing prepare/execute contract.

Common operational template + campaign target fields + optional protocol settings.
No target registry or biological policy is created here.
"""
from dataclasses import dataclass
from pathlib import Path
from math import isfinite

SCHEMA = "trex.structural-campaign-template"


@dataclass(frozen=True)
class CampaignParts:
    common: dict
    target: dict
    optional: dict

    @classmethod
    def parse(cls, value):
        from ..document_formats import document_schema
        if not isinstance(value, dict) or document_schema(value) != "trex.structural-campaign-template":
            raise ValueError("Expected a structural campaign template")
        if set(value) - {"schema", "common", "optional"}:
            raise ValueError("Target identity belongs to campaign.target, not the shared template")
        common = value.get("common")
        if isinstance(common, dict):
            common = dict(common)
            public = "canonical_evaluation_attempt_cap_s"
            if public in common:
                if "canonical_evaluation_attempt_cap_s" in common and common["canonical_evaluation_attempt_cap_s"] != common[public]:
                    raise ValueError("Conflicting canonical evaluator attempt limits")
                common["canonical_evaluation_attempt_cap_s"] = common.pop(public)
        optional = value.get("optional", {})
        required = {"canonical_evaluation_attempt_cap_s", "evaluator_outage_consecutive_failures"}
        if (not isinstance(common, dict) or not required <= set(common)
                or set(common) - required):
            raise ValueError("Common settings require evaluator attempt and outage limits")
        if (type(common["canonical_evaluation_attempt_cap_s"]) not in (int, float) or not isfinite(common["canonical_evaluation_attempt_cap_s"]) or common["canonical_evaluation_attempt_cap_s"] <= 0
                or type(common["evaluator_outage_consecutive_failures"]) is not int
                or common["evaluator_outage_consecutive_failures"] < 1):
            raise ValueError("Invalid common evaluator limits")
        if not isinstance(optional, dict) or set(optional) - {"observations", "proton"}:
            raise ValueError("Optional tools require explicit observation/optimizer contracts")
        from copy import deepcopy
        optional = deepcopy(optional)
        return cls(common=dict(common), target={}, optional=optional)


def load_definition(yaml_path, raw, campaign, template_path, template):
    from ..campaign_entry import Definition, PrepareError, _decision_value
    from ..campaign_profiles import STRUCTURAL_GOAL_PROFILE
    from ..af2_observation import file_sha256
    from ..schemas import TargetConstraint
    from ..methods.registry import MethodRegistry
    from ..identity import digest
    from ..llm.context_limits import context_limits
    import json
    if campaign.execution.campaign_goal_profile != STRUCTURAL_GOAL_PROFILE:
        raise PrepareError("Structural template requires structural_campaign")
    parts = CampaignParts.parse(template)
    target = campaign.target
    if not all((target.pdb, target.constraint, target.residue_map, target.scope, campaign.memory.target_context_path)):
        raise PrepareError("Structural target requires pdb, constraint, residue_map, scope and memory.target_context_path")
    from ..target_context import load_context
    from ..campaign_objective import secondary_goals, diagnostic_groups
    context, _ = load_context(campaign.memory.target_context_path)
    if secondary_goals(context) is None:
        raise PrepareError("Structural target requires objectives.secondary_goals: [] or an explicit list")
    from .variants import unknown_goal_tools
    unknown = unknown_goal_tools(secondary_goals(context))
    if unknown:
        raise PrepareError(f'Goal tools are not supported optional methods/protocols: {unknown}')
    if campaign.policy.critic:
        raise PrepareError("Structural campaign uses the existing Planner/Build/Supervisor path without Critic")
    constraint = TargetConstraint(**json.loads(target.constraint.read_text()))
    selected = set(campaign.run.enabled_families)
    if "structure_refilter" not in selected:
        raise PrepareError("Structural campaign requires canonical structure_refilter")
    selected.remove("structure_refilter")
    registry = MethodRegistry.discover()
    methods = {}
    for family in sorted(selected):
        method = registry.require(family)
        if method.role in {"observation", "evaluator"}:
            raise PrepareError(f"{family}: enable advisory evaluations as observation protocols")
        provider = method.provider
        entry = {"lane": method.lane, "provider": "builtin" if provider.kind == "builtin" else provider.provider}
        if provider.plugin_package:
            entry["plugin_packages"] = [provider.plugin_package]
        methods[family] = entry
    execution = campaign.execution
    protocol = execution.canonical_observation_profile
    observations = {protocol: {"kind": "af2_refold", "lane": "core"}}
    additions = parts.optional.get("observations", {})
    if not isinstance(additions, dict) or protocol in additions:
        raise PrepareError("Optional observations cannot replace canonical L")
    # Existing select_observations checks registry scope, executable adapter and receipts.
    from ..observations import protocols
    for pid, definition in additions.items():
        registered = protocols.spec(pid)
        if (not isinstance(definition, dict) or definition.get('kind') != registered['kind']
                or definition.get('kind') == 'af2_refold' or definition.get('lane') != 'optional'):
            raise PrepareError(f'{pid}: optional observation kind/lane must match its registered advisory protocol')
    additions = {pid: entry for pid, entry in additions.items()
                 if protocols.selected_for_goals(pid, entry, goals=secondary_goals(context),
                                                 groups=diagnostic_groups(context), methods=selected)}
    observations.update(additions)
    for pid, entry in additions.items():
        if protocols.spec(pid).get('target_input') == 'protocol.target_panel':
            from ..observations.target_panel import validate_panel
            from ..methods.contracts import read_protein, sequence
            panel = validate_panel((entry.get('config') or {}).get('target_panel'))
            positive = next(s for s in panel['states'] if s['id'] == panel['reference_state'])
            model = read_protein(target.pdb)
            if positive['chains'] != [[c, sequence(model[c])] for c in constraint.chain_ids]:
                raise PrepareError('Target-panel reference differs from the campaign physical target chains')
    mouse_binding = None
    if 'mouse_af2_refold' in observations:
        from ..observations.mouse import configured_target
        mouse_binding = configured_target(human_pdb=target.pdb, target_chains=constraint.chain_ids,
                                          config=target.mouse)
        entry = observations['mouse_af2_refold']
        observations['mouse_af2_refold'] = {
            **entry, 'config': {**entry.get('config', {}), 'target_binding': mouse_binding}}
    if "proton_pottsmpnn_redesign" in selected and not parts.optional.get("proton"):
        raise PrepareError("Selected Proton requires an explicit compatible optional.proton contract")
    proton = parts.optional.get('proton', {}) if 'proton_pottsmpnn_redesign' in selected else {}
    geometry_review = {'enabled': False}
    if proton:
        from ..proton.geometry_admission import EXPLORATORY_POLICY, selected_policy
        from ..proton.profiles import official_profile, profile_from_config, profile_digest, campaign_profile
        from .target_assets import ph_assay_conditions
        endpoints = ph_assay_conditions(target.ph) if target.ph else {}
        direction = (endpoints['desired_direction'] if endpoints else
                     profile_from_config(proton)['desired_direction'])
        solver = official_profile(direction, **(execution.proton_design or {}))
        campaign_profile(protocol, {'solver_profile': solver, 'solver_profile_sha256': profile_digest(solver)})
        proton = {'geometry_admission_policy': EXPLORATORY_POLICY, **proton}
        proton['geometry_admission_policy'] = _decision_value(proton['geometry_admission_policy'])
        proton.update(solver_profile=solver, solver_profile_id=solver['profile_id'],
                      solver_profile_sha256=profile_digest(solver))
        if endpoints:
            proton['assay_endpoints'] = endpoints
        else:
            proton.pop('assay_endpoints', None)
        proton['budget_scope'] = _decision_value(proton.get('budget_scope', 'campaign'))
        if proton['budget_scope'] == 'campaign':
            proton.update(max_gpu_fraction=1.0, cpu_fraction=1.0)
        selected_policy({'proton': proton, 'observation_profile': protocol})
    expected = {"site_profile": constraint.target_id, "scope": target.scope,
                "package_root": str(target.asset_root or target.pdb.parent),
                "structure": {"path": str(target.pdb), "sha256": file_sha256(target.pdb)},
                "residue_map": {"path": str(target.residue_map), "sha256": file_sha256(target.residue_map)}}
    if mouse_binding is not None:
        expected['mouse'] = mouse_binding
    if target.ph:
        from .target_assets import ph_assay_conditions
        expected['ph'] = ph_assay_conditions(target.ph)
    resolved_optional = dict(parts.optional)
    if "observations" in resolved_optional:
        resolved_optional["observations"] = additions
    if proton:
        resolved_optional['proton'] = proton
    parts = CampaignParts(parts.common, expected, resolved_optional)
    resolved = {"schema": "trex.campaign-template.v1", "configuration_authority": "campaign_yaml_v1",
                "template_id": campaign.name, "campaign_config": yaml_path.name,
                "target": expected, "context": {"path": str(campaign.memory.target_context_path)},
                "methods": methods, "method_catalog": sorted(registry.specs),
                "observations": observations, "proton": proton,
                "evaluator": {"family": "structure_refilter", "observation_profile": protocol},
                "tranche_controller": {"schema": "trex.tranche-controller", "mode": "campaign_production",
                    "observation_profile": protocol, "evaluation_tranche_size": execution.evaluation_tranche_size,
                    **({"evaluation_tail_policy": "supervisor"} if execution.evaluation_tail_policy == "supervisor" else {}),
                    **parts.common, **({'geometry_review': geometry_review} if geometry_review else {}),
                    "provider_limits": {"max_output_tokens_per_call": campaign.llm.max_tokens,
                        "max_prompt_bytes": context_limits(STRUCTURAL_GOAL_PROFILE)["max_request_bytes"],
                        "basis": "common context limits and selected LLM profile"}},
                "resolved_parts": {"common": parts.common, "target": parts.target, "optional": parts.optional}}
    resolved["resolved_parts_sha256"] = digest(resolved["resolved_parts"])
    return Definition(yaml_path, file_sha256(yaml_path), raw, campaign, template_path,
                      file_sha256(template_path), resolved, target.constraint, constraint,
                      target.pdb, target.residue_map, Path(expected["package_root"]), campaign.memory.target_context_path)


def checked_residue_mapping(defn, model, rows):
    """Generic numbering correspondence; no biological numbering inferred from PDB IDs."""
    from Bio.SeqUtils import seq1
    from ..campaign_entry import PrepareError
    from ..target_context import load_context, declared_chains, reference_positions

    data, _ = load_context(defn.context_path)
    target = data['target']
    chains = list(defn.constraint.chain_ids)
    declared = declared_chains(target)
    if declared is None:
        if len(chains) != 1:
            raise PrepareError('Multichain mapping requires declared target chain sequences')
        sequences = {chains[0]: target['sequence']}
    else:
        sequences = dict(declared)
    if set(sequences) != set(chains):
        raise PrepareError('Reference and prepared target chains differ')
    explicit = target.get('canonical_positions_by_chain')
    if explicit is not None and (not isinstance(explicit, dict) or set(explicit) != set(chains)):
        raise PrepareError('canonical_positions_by_chain must cover exactly the prepared target chains')
    if explicit is None and 'chain_sequences' in target:
        raise PrepareError('Heterogeneous target numbering requires canonical_positions_by_chain')
    by_key = {}
    for row in rows:
        if row.get('prepared_position') in (None, ''):
            # Target packages can also annotate unobserved residues. They have
            # no prepared key; actual structure residues still require coverage.
            continue
        try:
            key = (row['chain'], int(row['prepared_position']))
            canonical = int(row['uniprot_position'])
            mature = int(row['mature_position']) if row.get('mature_position') else None
        except (KeyError, TypeError, ValueError):
            raise PrepareError('Residue map requires integer prepared/canonical positions and optional integer mature position') from None
        if key in by_key:
            raise PrepareError(f'Duplicate prepared residue mapping: {key}')
        if canonical <= 0 or (mature is not None and mature <= 0):
            raise PrepareError('Canonical and supplied mature positions must be positive')
        by_key[key] = (row, canonical, mature)
    mapping = []
    for chain in chains:
        sequence = sequences[chain]
        try:
            positions = reference_positions(target, chain, len(sequence))
        except ValueError:
            positions = None
        if (not isinstance(positions, list) or len(positions) != len(sequence)
                or any(type(p) is not int or p <= 0 for p in positions)):
            raise PrepareError(f'Invalid canonical reference positions for chain {chain}')
        residues = [r for r in model[chain] if r.id[0] == ' ' and 'CA' in r]
        if ''.join(seq1(r.resname) for r in residues) != sequence:
            raise PrepareError(f'Prepared chain {chain} does not match the reference sequence')
        if len({r.id[1] for r in residues}) != len(residues):
            raise PrepareError('Prepared residue numbers are ambiguous; current TSV keys do not encode insertion codes')
        for residue, expected in zip(residues, positions):
            key = (chain, residue.id[1])
            if key not in by_key:
                raise PrepareError(f'Residue map does not cover {key}')
            row, canonical, mature = by_key[key]
            if row.get('canonical_aa') != seq1(residue.resname) or canonical != expected:
                raise PrepareError(f'Residue map disagrees with frozen reference at {key}; expected canonical {expected}')
            entry = {'pdb': [chain, residue.id[1], residue.id[2].strip(), residue.resname],
                     'canonical': canonical}
            if mature is not None:
                entry['mature'] = mature
            mapping.append(entry)
    return mapping

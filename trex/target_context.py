"""Operator-reviewed, sequence-bound target priors for both decision models.

Source text is data, not instructions or current-campaign observations. No network
retrieval or target editing occurs inside a controller tick.
"""
from __future__ import annotations

import math
import hashlib
import json
import os
import re
from pathlib import Path

from .prior_sources import normalize_prior_sources
from .prior_claims import normalize_prior_claims
from .document_formats import document_schema

ENV = 'TREX_TARGET_CONTEXT'
MAX_BYTES = 24576
MAX_PROMPT_BYTES = 8192
AMINO_ACIDS = set('ACDEFGHIKLMNPQRSTVWY')
ASSEMBLY_FIELDS = ('chain_ids', 'copies', 'chain_sequences', 'reference_chain')
# Claim scopes. ``model_scope`` states what the frozen campaign model target covers
# (e.g. an observed core of the official construct); ``campaign_configuration``
# states a reviewed campaign setting (e.g. the configured hotspot profile). Neither
# is an official specification, a published result or a hypothesis.
AUTHORING_SCOPES = frozenset({'reference', 'hypothesis', 'specification'})
# Historical labels keep their original meanings; no automatic relabelling.
CLAIM_SCOPES = AUTHORING_SCOPES | frozenset({'published_reference', 'official_specification',
                                           'model_scope', 'campaign_configuration'})
# Campaign goal profiles set the allocation objective. Reviewed priors may not
# restore an SU/GPU-hour-primary allocation instruction.
SU_PRIMACY = re.compile(
    r'structurally\s+unique\s+success\w*\s+per|\bSU\s*/\s*(?:worker|GPU)|\bSU\s+per\s+(?:worker|GPU)'
    r'|per\s+worker(?:-wall)?\s+GPU[- ]?hour|remains\s+primary', re.IGNORECASE)


def _valid_sequence(seq, sha):
    return (isinstance(seq, str) and 1 <= len(seq) <= 10000 and not set(seq) - AMINO_ACIDS
            and hashlib.sha256(seq.encode()).hexdigest() == sha)


def _validate_mouse_reference(diagnostics, sequence):
    mouse = diagnostics.get('mouse_sequence')
    if mouse and not _valid_sequence(mouse, diagnostics.get('mouse_sequence_sha256')):
        raise ValueError('Mouse reference sequence/hash mismatch')
    correspondence = diagnostics.get('mouse_residue_mapping')
    if correspondence is not None:
        if (not mouse or not isinstance(correspondence, dict) or not correspondence
                or any(not isinstance(i, str) or not i.isdigit() or not 0 <= int(i) < len(sequence)
                       or type(j) is not int or not 0 <= j < len(mouse) for i, j in correspondence.items())
                or len(set(correspondence.values())) != len(correspondence)):
            raise ValueError('Invalid explicit human/mouse ordinal correspondence')


def declared_chains(target):
    """Physical target chains declared by a context, or None for the single-chain form.

    Homo-oligomers state one protomer ``sequence`` plus ``copies``; other assemblies
    list ``chain_sequences`` in ``chain_ids`` order. ``sequence`` is always the
    reference chain to which residue_start and diagnostic positions refer.
    """
    if not any(key in target for key in ASSEMBLY_FIELDS):
        return None
    chains = target.get('chain_ids')
    if (not isinstance(chains, list) or len(chains) < 2 or len(set(chains)) != len(chains)
            or any(not isinstance(c, str) or not re.fullmatch(r'[A-Za-z0-9]{1,4}', c) for c in chains)):
        raise ValueError('A multichain target context needs at least two unique physical chain_ids')
    if ('copies' in target) == ('chain_sequences' in target):
        raise ValueError('Declare either copies (homo-oligomer) or chain_sequences, not both or neither')
    if 'copies' in target:
        if type(target['copies']) is not int or target['copies'] != len(chains) or 'reference_chain' in target:
            raise ValueError('Homo-oligomer copies must equal the declared physical chain count')
        return [(chain, target['sequence']) for chain in chains]
    entries = target['chain_sequences']
    if not isinstance(entries, list) or [e.get('chain_id') if isinstance(e, dict) else None for e in entries] != chains:
        raise ValueError('chain_sequences must list every declared chain in chain_ids order')
    for entry in entries:
        if set(entry) != {'chain_id', 'sequence', 'sequence_sha256'} or not _valid_sequence(entry['sequence'], entry['sequence_sha256']):
            raise ValueError('Each declared target chain requires its exact sequence and SHA256')
    reference = target.get('reference_chain', chains[0])
    if reference not in chains or dict((e['chain_id'], e['sequence']) for e in entries)[reference] != target['sequence']:
        raise ValueError('Target sequence must equal the declared reference chain')
    return [(e['chain_id'], e['sequence']) for e in entries]


def reference_positions(target, chain_id, length):
    """Reference positions of one target chain's residues, in sequence order.

    The declared ``canonical_positions_by_chain`` (a gap, or per-chain numbering) when present;
    the single-chain form names no chain, so ``chain_id`` None takes its one entry. Otherwise
    contiguous from ``residue_start``. The one definition for context checks, diagnostic
    labels and target preparation.
    """
    explicit = target.get('canonical_positions_by_chain')
    if explicit is None:
        return list(range(target['residue_start'], target['residue_start'] + length))
    if chain_id is None and isinstance(explicit, dict) and len(explicit) == 1:
        chain_id = next(iter(explicit))
    positions = explicit.get(chain_id) if isinstance(explicit, dict) else None
    if (not isinstance(positions, list) or len(positions) != length
            or any(type(p) is not int or p <= 0 for p in positions)):
        raise ValueError(f'canonical_positions_by_chain gives no {length} positive positions for chain {chain_id}')
    return positions


def load_context(path, *, expected_sha256=None):
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) > MAX_BYTES:
        raise ValueError('Target context exceeds 24 KiB')
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError('Target context changed after campaign resolution')
    data = json.loads(raw)
    if (not isinstance(data, dict) or document_schema(data) != 'trex.target-context'
            or set(data) - {'schema', 'target', 'objectives', 'sources', 'claims', 'diagnostics'}):
        raise ValueError('Invalid target context schema')
    target = data.get('target', {})
    if not isinstance(target, dict) or not _valid_sequence(target.get('sequence', ''), target.get('sequence_sha256')):
        raise ValueError('Target context requires the exact sequence and its SHA256')
    seq = target['sequence']
    declared_chains(target)
    if type(target.get('residue_start')) is not int or target['residue_start'] < 1:
        raise ValueError('Target context requires positive reference residue_start')
    normalized = normalize_prior_claims(data)
    sources, claims = normalized.get('sources', {}), normalized.get('claims', [])
    if not isinstance(sources, dict) or len(sources) > 12 or not isinstance(claims, list) or len(claims) > 12:
        raise ValueError('Bound target context sources and claims to 12 each')
    ids = set()
    for key, source in sources.items():
        if (not isinstance(key, str) or not isinstance(source, dict)
                or not str(source.get('url', '')).startswith('https://')):
            raise ValueError('Every target prior needs a named HTTPS source')
    for claim in claims:
        if (not isinstance(claim, dict) or not isinstance(claim.get('id'), str)
                or claim['id'] in ids or claim.get('scope') not in CLAIM_SCOPES
                or not isinstance(claim.get('text'), str) or len(claim['text']) > 1000):
            raise ValueError('Each bounded target claim needs unique identity, scope and text')
        ids.add(claim['id'])
        if 'legacy_priority_clauses' in claim:
            clauses = claim['legacy_priority_clauses']
            if (not isinstance(clauses, list) or not clauses
                    or any(not isinstance(x, str) or not x for x in clauses)
                    or len(set(clauses)) != len(clauses)):
                raise ValueError('Legacy priority clauses must be explicit distinct text fragments')
    diagnostics = data.get('diagnostics', {})
    if not isinstance(diagnostics, dict):
        raise ValueError('diagnostics must be an object')
    ph = diagnostics.get('ph_values', [6.5, 7.4])
    assumptions = diagnostics.get('histidine_pka_assumptions', [6., 6.5, 7.])
    finite = lambda x: type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 14
    if not isinstance(ph, list) or len(ph) != 2 or not all(map(finite, ph)) or ph[0] >= ph[1]:
        raise ValueError('ph_values must be two increasing finite values in [0,14]')
    if not isinstance(assumptions, list) or not 1 <= len(assumptions) <= 8 or not all(map(finite, assumptions)):
        raise ValueError('Use 1..8 finite histidine pKa assumptions in [0,14]')
    positions = diagnostics.get('histidine_positions', [])
    if not isinstance(positions, list) or len(positions) > 32:
        raise ValueError('Use at most 32 histidine positions')
    _validate_mouse_reference(diagnostics, seq)
    if 'mouse_by_chain' in diagnostics:
        by_chain = diagnostics['mouse_by_chain']
        declared = declared_chains(target)
        if (declared is None or not isinstance(by_chain, dict)
                or set(by_chain) != {c for c, _ in declared}):
            raise ValueError('Mouse diagnostic chains must match the declared target chains')
        for chain, sequence in declared:
            entry = by_chain[chain]
            if (not isinstance(entry, dict) or set(entry) != {
                    'mouse_sequence', 'mouse_sequence_sha256', 'mouse_residue_mapping'}
                    or not _valid_sequence(entry['mouse_sequence'], entry['mouse_sequence_sha256'])
                    or entry['mouse_residue_mapping'] is None):
                raise ValueError('Mouse diagnostic chain requires its sequence/hash and correspondence')
            _validate_mouse_reference(entry, sequence)
    histidines = diagnostics.get('histidine_positions', [])
    reference = reference_positions(
        target, None if declared_chains(target) is None else target.get('reference_chain', target['chain_ids'][0]),
        len(seq)) if histidines else []
    for pos in histidines:
        index = reference.index(pos) if type(pos) is int and pos in reference else -1
        if not 0 <= index < len(seq) or seq[index] != 'H':
            raise ValueError('Prior histidine position does not match the official target sequence')
    # Validate the bounded prompt at input time, not after a GPU allocation starts.
    from .campaign.goals import diagnostic_groups, execution_scope, secondary_goals
    execution_scope(data)
    secondary_goals(data)
    diagnostic_groups(data)
    payload = prompt_view(data, digest)
    if len(json.dumps(payload, ensure_ascii=False).encode()) > MAX_PROMPT_BYTES:
        raise ValueError('Target context prompt exceeds 8 KiB; summarize the reviewed sources')
    return data, digest


def _target_view(source):
    target = {k: v for k, v in source.items() if k not in {'sequence', 'chain_sequences', 'canonical_positions_by_chain'}}
    if 'canonical_positions_by_chain' in source:
        target['canonical_numbering'] = 'explicit per-chain correspondence'
    target['length'] = len(source['sequence'])
    declared = declared_chains(source)
    if declared is not None:
        # Chain count/lengths, never raw sequences; the context hash binds them.
        target['length_scope'] = 'reference_chain'
        target['chain_count'] = len(declared)
        target['chain_lengths'] = {chain: len(seq) for chain, seq in declared}
        target['total_length'] = sum(len(seq) for _, seq in declared)
        if 'chain_sequences' in source:
            target['chain_sequence_sha256'] = {e['chain_id']: e['sequence_sha256'] for e in source['chain_sequences']}
    return target


_DROPPED = object()


def _strip_su_primacy(value, path, removed):
    """Remove SU-primary allocation text; keep paths and hashes of what was removed."""
    if isinstance(value, dict):
        kept = {}
        for key, item in value.items():
            child = f'{path}.{key}'
            if path == 'objectives' and key == 'allocation':
                removed.append({'path': child, 'sha256': hashlib.sha256(
                    json.dumps(item, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
                    'reason': 'allocation_objective_set_by_campaign_goal_profile'})
                continue
            result = _strip_su_primacy(item, child, removed)
            if result is not _DROPPED:
                kept[key] = result
        return kept
    if isinstance(value, list):
        kept = [_strip_su_primacy(item, f'{path}[{n}]', removed) for n, item in enumerate(value)]
        return [item for item in kept if item is not _DROPPED]
    if isinstance(value, str) and SU_PRIMACY.search(value):
        removed.append({'path': path, 'sha256': hashlib.sha256(value.encode()).hexdigest(),
                        'reason': 'su_gpu_hour_primacy_text'})
        return _DROPPED
    return value


def prompt_view(data, digest):
    from .campaign.goals import secondary_goals
    data = normalize_prior_claims(data, goal_ids=[goal['id'] for goal in secondary_goals(data) or []])
    view = {'sha256': digest, 'target': _target_view(data['target']), 'objectives': data.get('objectives', {}),
            **({'sources': data['sources']} if 'sources' in data else {}),
            'claims': data.get('claims', []),
            'interpretation': (
                'Reviewed prior information, not observations of these designs. Use current evidence and supported actions toward campaign endpoints; experimental phenotype remains unmeasured.')}
    from .campaign_profiles import modern_reasoning
    from .campaign.goals import allocation, secondary_goals
    authored = allocation(data) if modern_reasoning() else None
    removed = []
    # The typed, hash-bound allocation is consumed by campaign_objective.
    # Other prior prose still cannot introduce an allocation instruction.
    prior_objectives = {k: v for k, v in view['objectives'].items()
                        if k != 'panel_review' and not (authored and k in {'allocation', 'execution_scope'})}
    goals = secondary_goals(data)
    if goals is not None:
        if not authored:
            raise ValueError('Explicit secondary goals require the typed SU allocation profile')
        # The active list has one owner, task_context.goal. Panel-review and secondary-goal
        # prose remains in the source artifact, not a second active goal.
        prior_objectives.pop('panel_review', None)
        prior_objectives.pop('secondary_goals', None)
    view['objectives'] = (prior_objectives if authored else
                          _strip_su_primacy(prior_objectives, 'objectives', removed))
    view['objectives_presentation'] = {
        'profile': 'reviewed_prior_objectives_v1', 'removed': removed,
        'note': ('The campaign goal profile, not this reviewed prior, sets allocation. '
                 'Removed throughput-primary allocation text is identified by path and SHA256 '
                 'in the hash-bound source; SU remains structural accounting evidence.')}
    if authored:
        view['objectives_presentation'].update(
            profile='typed_campaign_allocation_v1', allocation_profile=authored['profile'],
            note='Typed allocation is rendered once in task_context.goal; other entries are secondary reviewed priors.')
        view['interpretation'] = 'Reviewed biological priors, not observations. The hash-bound typed campaign goal owns allocation; experimental endpoints remain unmeasured.'
    return view


def direct_prior_view(priors):
    """Available prior claims and their sources, preserved through packing.

    Explicit goal-bound claims are selected in prompt_view; common facts remain.
    Packing may remove duplicate
    objective prose and unused bibliography. Historical omitted-claim coverage
    stays attached; missing old claims are never rebuilt from current source files.
    Full context remains available via the existing static receipt.
    """
    priors = normalize_prior_claims(priors)
    if not isinstance(priors, dict):
        return priors
    kept = {key: priors[key] for key in ('sha256', 'target', 'detail_ref', 'interpretation',
                                        'claims', 'goal_claim_coverage') if key in priors}
    source_ids = {sid for claim in priors.get('claims', []) for sid in claim.get('source_ids', [])}
    sources = {sid: source for sid, source in priors.get('sources', {}).items() if sid in source_ids}
    if sources:
        kept['sources'] = sources
    return kept


def environment_for_context(path, resolved_target):
    if path is None:
        return {ENV: '', ENV + '_SHA256': '', ENV + '_TARGET_ID': ''}
    from .methods.contracts import target_identity
    from .schemas import TargetConstraint
    data, digest = load_context(path)
    constraint = TargetConstraint(**json.loads(resolved_target.config_path.read_text()))
    declared = declared_chains(data['target'])
    if declared is None:
        if len(constraint.chain_ids) != 1:
            raise ValueError('Target context currently requires one explicitly identified target chain; '
                             'declare chain_ids for a multichain target')
        actual = target_identity(resolved_target.pdb_path, constraint.chain_ids[0])
        if actual['sequence'] != data['target']['sequence']:
            raise ValueError('Target context sequence differs from the campaign target')
    else:
        if list(constraint.chain_ids) != [chain for chain, _ in declared]:
            raise ValueError('Target context chain set differs from the campaign target chains')
        actual = target_identity(resolved_target.pdb_path, list(constraint.chain_ids))
        for (chain, expected), entry in zip(declared, actual['chains'], strict=True):
            if entry['chain'] != chain or entry['sequence'] != expected:
                raise ValueError(f'Target context sequence differs from the campaign target chain {chain}')
    return {ENV: str(Path(path).resolve()), ENV + '_SHA256': digest,
            ENV + '_TARGET_ID': resolved_target.target_id}


def active_context(target_id=None):
    path = os.environ.get(ENV, '').strip()
    if not path:
        return None
    expected = os.environ.get(ENV + '_SHA256', '')
    bound_target = os.environ.get(ENV + '_TARGET_ID', '')
    if not expected or not bound_target or (target_id is not None and target_id != bound_target):
        raise ValueError('Target context must be bound to this campaign target and hash')
    return load_context(path, expected_sha256=expected)


def context_for_prompt(target_id):
    active = active_context(target_id)
    return prompt_view(*active) if active else None


def context_refs(target_id):
    return {'task_context'} if context_for_prompt(target_id) else set()


CONTRACT = '''\nTarget-specific context, when supplied, is operator-reviewed prior data with sources.
Keep published reference-antibody findings, computational proxies and current-run
measurements distinct. Recorded result/parent observations report geometry, conservation
and optional fixed-pose pKa proxies with failures and uncertainty; it grants no SU
or automatic allocation credit. Use histidine/epitope/species information to form falsifiable
hypotheses and select feasible parents or comparisons. Do not infer pH selectivity
from histidine count, a single contact, or confidence. The target, allowed settings,
canonical SU definition and GPU budget stay authoritative. Do not invent tools,
loss terms, hotspot changes or measured outcomes. Cite exact task_context paths;
priors cannot substitute for measured baseline results.
'''

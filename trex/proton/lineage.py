"""Exact campaign ancestry for redesign parents; no inferred ID/name joins."""
from ..backend_extensions import is_design_redesign
from ..campaign_profiles import CAMPAIGN_DE_NOVO_GENERATORS
from ..identity import RecordRef, digest
from ..schemas import to_jsonable

MPNN = 'proteinmpnn_redesign'
CANONICAL_L = 'structure_refilter'
# Family list for the ``legacy_mpnn`` projection only; ordinary campaign
# descendants are verified through their exact execution-parent contracts.
ANCESTOR_REDESIGNERS = frozenset({MPNN, 'arcrefine'})


def canonical_L_source(ledger_state, receipt_ref):
    """The design a canonical L row evaluated: ``(source_ref, None)`` or ``(None, reason)``.

    The one canonical-L ancestor rule: a ``structure_refilter`` row resolves only through its unique complete
    canonical primary obligation, whose ``source_ref`` is the evaluated design row.
    """
    observations = [o for o in (ledger_state or {}).get('obligations', {}).values()
                    if o.get('receipt_ref') == receipt_ref and o.get('status') == 'complete'
                    and o.get('canonical_primary', True)]
    if len(observations) != 1:
        return None, 'canonical_ancestor_receipt_not_unique'
    return observations[0].get('source_ref'), None


def design_origin(view, source, candidates, rows, *, legacy_mpnn=False):
    """Follow exact execution-parent references, without a redesign-family veto."""
    from .registry import _row_ref_ok

    def ref(row):
        return RecordRef(view.origin, 'result', row.result_id, digest(to_jsonable(row))).to_dict()

    def fail(reason):
        return {'status': 'descendant_lineage_unsupported', 'family': source.method_family, 'reason': reason}

    current = source
    seen, links, launches = set(), [], []
    while True:
        current_ref = ref(current)
        if current.result_id in seen:
            return fail('cyclic_execution_ancestry')
        seen.add(current.result_id)
        if (_row_ref_ok(rows, current_ref, view.origin) is None or current.target_id != source.target_id
                or current.bins.get('archive_id', view.origin) != view.origin
                or current.bins.get('imported_native_root') or current.exit_status != 'ok'):
            return fail('unverified_or_foreign_ancestor')
        links.append(current_ref)
        if current.method_family == CANONICAL_L:
            parent_ref, reason = canonical_L_source(view.ledger_state, current_ref)
            if reason is not None:
                return fail(reason)
        else:
            launching = [candidates[c] for c in current.parent_ids if c in candidates]
            if len(launching) != 1 or launching[0].method_family != current.method_family:
                return fail('launch_lineage_unverified')
            candidate = launching[0]
            launches.append({'candidate_id': candidate.candidate_id, 'row_sha256': digest(to_jsonable(candidate))})
            if current.method_family in CAMPAIGN_DE_NOVO_GENERATORS and candidate.parent_result_id is None:
                return {'status': 'campaign_mpnn_descendant' if legacy_mpnn else 'campaign_design_descendant',
                        'family': source.method_family,
                        'root_ref': current_ref, 'root_family': current.method_family,
                        'ancestor_refs': links, 'launch_refs': launches}
            if legacy_mpnn and not (current.method_family in ANCESTOR_REDESIGNERS
                                    or is_design_redesign(current.method_family)):
                return fail('unsupported_ancestor_family:' + current.method_family)
            parent_ref = candidate.intent_contract.get('execution_parent_ref')
            if parent_ref is None and not legacy_mpnn and current.method_family == 'proton_pottsmpnn_redesign':
                # Proton binds the same exact parent in its native execution contract.
                parent_ref = (candidate.intent_contract.get('proton_execution') or {}).get('parent_ref')
            if (not isinstance(parent_ref, dict) or parent_ref.get('local_id') != candidate.parent_result_id):
                return fail('execution_parent_ref_missing_or_mismatched')
        try:
            if not isinstance(parent_ref, dict) or parent_ref.get('kind') != 'result':
                return fail('invalid_execution_parent_ref')
            parent = _row_ref_ok(rows, parent_ref, view.origin)
        except (TypeError, ValueError, KeyError):
            return fail('invalid_execution_parent_ref')
        if parent is None:
            return fail('execution_parent_revision_mismatch')
        current = parent

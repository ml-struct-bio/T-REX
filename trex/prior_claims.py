"""Private prior normalization; explicit goal bindings are retained for selection.

Keep source/view identity; optional goal selection never edits the original. Omissions stay
explicit; this helper never loads newer target files to reconstruct missing facts.
"""
from __future__ import annotations

from .prior_sources import normalize_prior_sources


def normalize_prior_claims(priors, *, goal_ids=None):
    """Copy prior facts and explicit goal links, dropping marked priority prose.

    Only explicitly authored legacy_priority_clauses are removed from text.
    Scope, source metadata, original identity and historical coverage are retained.
    Optional source links use their existing common normalization contract.
    """
    result = normalize_prior_sources(priors)
    if not isinstance(result, dict):
        return result
    for claim in result.get("claims", []):
        if "goal_ids" in claim:
            ids = claim["goal_ids"]
            if (not isinstance(ids, list) or not ids
                    or any(not isinstance(x, str) or not x.strip() for x in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError("Claim goal_ids must be distinct nonempty goal IDs")
        if "legacy_priority_clauses" not in claim:
            continue
        clauses = claim.pop("legacy_priority_clauses")
        if (not isinstance(clauses, list)
                or any(not isinstance(clause, str) or not clause for clause in clauses)
                or not isinstance(claim.get("text"), str)):
            raise ValueError("Legacy priority clauses require explicit text fragments and claim text")
        for clause in clauses:
            claim["text"] = claim["text"].replace(clause, "")
    if goal_ids is not None:
        selected = set(goal_ids)
        result['claims'] = [claim for claim in result.get('claims', [])
                            if not claim.get('goal_ids') or selected.intersection(claim['goal_ids'])]
        used = {sid for claim in result['claims'] for sid in claim.get('source_ids', [])}
        if 'sources' in result:
            result['sources'] = {sid: source for sid, source in result['sources'].items() if sid in used}
    return result

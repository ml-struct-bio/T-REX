"""Private display normalization of optional reviewed-prior source links.

Original source keys, metadata and archive hashes are never rewritten. A blank
entry is absent; a meaningful reference must still identify a supplied source.
"""
from __future__ import annotations

from copy import deepcopy


def _blank(value):
    return value is None or (isinstance(value, str) and not value.strip())


def _catalog(value):
    if _blank(value) or (isinstance(value, list) and all(_blank(item) for item in value)):
        return {}
    if not isinstance(value, dict) or any(not isinstance(key, str) or not isinstance(item, dict)
                                          for key, item in value.items()):
        raise ValueError("Prior sources must be a named metadata mapping or empty")
    return value


def _references(value, sources, claim_id):
    if _blank(value):
        return []
    values = [value] if isinstance(value, str) else value
    if not isinstance(values, list):
        raise ValueError(f"Claim {claim_id!r} source_ids must be a source ID, a list of IDs, or empty")
    resolved = []
    seen = set()
    for ref in values:
        if _blank(ref):
            continue
        if not isinstance(ref, str):
            raise ValueError(f"Claim {claim_id!r} source_ids contains a non-string reference")
        key = ref if ref in sources else ref.strip()
        if key not in sources:
            raise ValueError(f"Claim {claim_id!r} refers to unknown prior source {ref!r}")
        if key not in seen:
            resolved.append(key)
            seen.add(key)
    return resolved


def normalize_prior_sources(priors):
    """Copy priors with optional source fields omitted and real links preserved.

    Exact catalog keys take precedence over whitespace trimming. Claim text,
    scope and unrelated metadata are retained unchanged. Non-dictionary
    views pass through privately; dictionary claims retain their existing shape.
    """
    result = deepcopy(priors)
    if not isinstance(result, dict):
        return result
    sources = _catalog(result.get("sources"))
    if sources:
        result["sources"] = sources
    else:
        result.pop("sources", None)
    if "claims" not in result:
        return result
    claims = result["claims"]
    if not isinstance(claims, list) or any(not isinstance(claim, dict) for claim in claims):
        raise ValueError("Prior claims must be a list of claim mappings")
    for claim in claims:
        refs = _references(claim.get("source_ids"), sources, claim.get("id"))
        if refs:
            claim["source_ids"] = refs
        else:
            claim.pop("source_ids", None)
    return result

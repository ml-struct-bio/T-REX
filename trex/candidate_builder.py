"""Build validated execution candidates through the T-REX controller contract."""
from __future__ import annotations
import os
import re
from .schemas import ActionCandidate, EvidenceSummary, HypothesisCard

WARMSTART_FAMILIES: tuple[tuple[str, dict[str, object]], ...] = ()


def configured_warmstart_families() -> tuple[tuple[str, dict[str, object]], ...]:
    """Optional campaign-specific default probes; publication seeds stay unchanged."""
    raw = os.environ.get("TREX_WARMSTART_FAMILIES", "").strip()
    if not raw:
        return WARMSTART_FAMILIES
    names = tuple(part.strip() for part in raw.split(","))
    if (not 1 <= len(names) <= 8 or len(set(names)) != len(names)
            or any(not re.fullmatch(r"[a-z][a-z0-9_]{1,63}", name) for name in names)):
        raise ValueError("TREX_WARMSTART_FAMILIES requires 1..8 distinct method family names")
    # Empty deltas preserve each installed backend's own scientific defaults.
    return tuple((name, {}) for name in names)

def build_candidates(hypotheses: list[HypothesisCard], evidence: EvidenceSummary) -> list[ActionCandidate]:
    """The prepared T-REX controller Build is the sole candidate producer."""
    from . import campaign_contract
    return campaign_contract.build_candidates(hypotheses, evidence)

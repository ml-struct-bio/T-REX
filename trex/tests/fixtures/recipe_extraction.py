"""Fixtures and helpers that ``test_recipe_extraction.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import ActionCandidate
from trex.schemas import ActionCandidate


def _ac(cand_id: str, *, op: str='complexa_beam_default', family: str='complexa_beam', config: dict | None=None, parent_result_id: str | None=None) -> ActionCandidate:
    feas = {'backend_healthy': True, 'runtime_bucket_id': 'rb1', 'compiler_ok': True, 'verifier_ok': True, 'route_cap_ok': True, 'cost_ok': True}
    return ActionCandidate(candidate_id=cand_id, parent_result_id=parent_result_id, method_family=family, config_delta=config or {}, hypothesis_refs=[])

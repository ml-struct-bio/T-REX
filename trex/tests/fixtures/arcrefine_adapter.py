"""Fixtures and helpers that ``test_arcrefine_adapter.py`` shares with other test modules."""

from types import SimpleNamespace
from trex import arcrefine_adapter as arc
from trex.tests.fixtures.arcrefine_input import parent


def context(parent, tmp_path):
    candidate = SimpleNamespace(method_family=arc.FAMILY, candidate_id='arc_candidate',
        parent_result_id=parent['parent_ref'].local_id, config_delta={},
        intent_contract={'execution_parent_ref':parent['parent_ref'].to_dict(),
                         'frozen_parent':{'path':str(parent['parent_pdb']),'sha256':parent['parent_sha256']}})
    return SimpleNamespace(candidate=candidate, parent_pdb=parent['parent_pdb'], target_pdb=parent['parent_pdb'],
        target=SimpleNamespace(chain_ids=['A','B','C']), binder_chain='D', target_chains_csv='A,B,C',
        campaign_seed=42, output_root=tmp_path/'workers', gpu_id='0')

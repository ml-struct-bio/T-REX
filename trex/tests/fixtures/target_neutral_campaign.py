"""Fixtures and helpers that ``test_target_neutral_campaign.py`` shares with other test modules."""

import hashlib
import json
from pathlib import Path
import pytest
import yaml
from trex.campaign_profiles import STRUCTURAL_GOAL_PROFILE as GOAL, STRUCTURAL_BINDER_PROFILE as L


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def target_campaign(tmp_path, monkeypatch):
    def make(name='TARGET_A', goals=None):
        folder = tmp_path / name
        folder.mkdir()
        aa, residue = ('G', 'GLY') if name == 'UNREGISTERED_ENZYME' else ('A', 'ALA')
        pdb = folder / 'target.pdb'
        pdb.write_text(''.join(f'ATOM  {i:5d}  CA  {residue:3s} A{i:4d}    {float(i):8.3f}{float(i%3):8.3f}{float(i%2):8.3f}  1.00 95.00           C\n' for i in range(1, 9))+'END\n')
        constraint = dict(target_id=name, target_class='receptor', chain_ids=['A'], hotspots=['A3'],
                          forbidden_surfaces=[], assay_geometry=None, developability_filters={}, panel_size_K=8)
        (folder/'target.json').write_text(json.dumps(constraint))
        (folder/'map.tsv').write_text('chain\tprepared_position\tcanonical_aa\tuniprot_position\n'+
                                     ''.join(f'A\t{i}\t{aa}\t{i+20}\n' for i in range(1,9)))
        context = dict(schema='trex.target-context', target=dict(sequence=aa*8,
            sequence_sha256=hashlib.sha256((aa*8).encode()).hexdigest(), residue_start=21), sources={}, claims=[],
            objectives=dict(allocation=dict(profile='su_per_worker_gpu_hour'), secondary_goals=goals or []))
        ctx=folder/'context.json';ctx.write_text(json.dumps(context))
        cfg=yaml.safe_load((ROOT/'examples/publication_campaign/campaign.yaml').read_text())
        # The example README's standard run layout: four workers, 12 h.
        cfg['run'].update(worker_gpus=['0','1','2','3'],max_wall_hours=12)
        cfg['name']=name
        cfg['target']=dict(name=name,pdb=str(pdb),constraint=str(folder/'target.json'),
                           residue_map=str(folder/'map.tsv'),scope='prepared_chain_A')
        cfg['run']['archive_root']=str(folder/'campaigns')
        cfg['run']['enabled_families']=['complexa_beam','structure_refilter']
        cfg['memory']['target_context_path']=str(ctx)
        cfg['execution'].update(campaign_goal_profile=GOAL,information_profile='structural_task_aware',
            canonical_observation_profile=L,automatic_observation=None,sequence_only_hotspots=['A3'],
            complexa_mcts_initial_default='native_generic',
            tranche_config_path=str(ROOT/'config/campaigns/structural.template.json'))
        path=folder/'campaign.yaml';path.write_text(yaml.safe_dump(cfg))
        monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE',GOAL)
        monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE',L)
        monkeypatch.setenv('TREX_TARGET_CONTEXT',str(ctx))
        monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256',hashlib.sha256(ctx.read_bytes()).hexdigest())
        monkeypatch.setenv('TREX_TARGET_CONTEXT_TARGET_ID',name)
        return path
    return make

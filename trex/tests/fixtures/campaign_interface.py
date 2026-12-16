"""Fixtures and helpers that ``test_campaign_interface.py`` shares with other test modules."""
from __future__ import annotations

import json
from pathlib import Path
import yaml
from trex.schemas import EvidenceSummary, to_jsonable
from trex.execution.tranches import evaluation_tranche_size


_ONE_RESIDUE_PDB = 'ATOM      1  N   ALA A   1      11.104  13.207   9.121  1.00 20.00           N\nATOM      2  CA  ALA A   1      12.560  13.207   9.121  1.00 20.00           C\nATOM      3  C   ALA A   1      13.000  14.620   9.500  1.00 20.00           C\nTER\nEND\n'


def _campaign_file(root: Path, *, families: list[str] | None=None, extra: dict | None=None, simple_controller=None) -> Path:
    (root / 'inputs').mkdir(parents=True, exist_ok=True)
    constraint = root / 'inputs' / 'target.json'
    pdb = root / 'inputs' / 'target.pdb'
    constraint.write_text(json.dumps({'target_id': 'custom_001', 'target_class': 'protein', 'chain_ids': ['A'], 'hotspots': ['A1'], 'panel_size_K': 8}))
    pdb.write_text(_ONE_RESIDUE_PDB)
    payload = {'schema': 'trex.campaign', 'name': 'readable-test', 'target': {'name': 'custom', 'constraint': 'inputs/target.json', 'pdb': 'inputs/target.pdb'}, 'run': {'archive_root': 'runs/campaign-a', 'max_wall_hours': 2.5, 'seed': 7, 'worker_gpus': [1, 2], 'llm_gpu': None, 'enabled_families': families or ['complexa_beam']}, 'llm': {'model': 'claude-cli/claude-opus-5'}, 'execution': {'tranche_config_path': str(Path(__file__).resolve().parents[3] / 'config/campaigns/structural.template.json')}}
    if extra:
        payload.update(extra)
    if simple_controller is not None:
        (controller, _, _) = simple_controller
        frozen_config = root / 'simple-controller.json'
        frozen_config.write_text(json.dumps(controller.config))
        constraint.write_text(json.dumps(to_jsonable(controller.target)))
        payload['target']['pdb'] = str(controller.target_pdb)
        payload['run']['llm_gpu'] = None
        payload['policy'] = {'critic': False}
        payload['execution'] = {'campaign_goal_profile': 'target_frame_campaign', 'information_profile': 'target_frame_task_context', 'planner_card_profile': 'hypothesis_cards', 'controller_policy': 'llm_adaptive', 'evaluation_policy': 'sequence_evaluation_batches', 'structural_diversity_profile': 'tm_score_0_6', 'canonical_observation_profile': controller.observation_profile, 'af2_protocol': 'af2_refold', 'evaluation_tranche_size': evaluation_tranche_size(controller.config), 'tranche_config_path': str(frozen_config)}
    path = root / 'campaign.yaml'
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return path


def _evidence_summary_for_status() -> EvidenceSummary:
    return EvidenceSummary(tick_id='tick-1', target_id='custom_001', target_class='protein', elapsed_wall_h=2.0, remaining_wall_h=6.0, completed_children=11, pending_children=2, recorded_gpu_h_total=4.5, recent_allocated_worker_gpu_h=1.5, strict_count=3,  run_su_count=2, run_su_count_delta=1, su_per_gpu_h_recent=0.5, axis_stats={}, joint_patterns=[], near_miss_count=1,      state_label='productive', design_examples=[],  worker_wall_gpu_count=3.0, allocated_worker_gpu_h_total=6.0, run_su_per_allocated_worker_gpu_h_total=1.0 / 3.0, gpu_h_since_last_su=0.75)

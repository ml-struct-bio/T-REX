"""Fixtures and helpers that ``test_campaign_definition_resolution.py`` shares with other test modules."""

from pathlib import Path
from types import SimpleNamespace
import json
import yaml
from trex import campaign_entry as ce
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE as L
from trex.tests.fixtures.cd45_example import copy_example


ROOT=Path(__file__).resolve().parents[3]


def changed(tmp_path, *, hours=48, profile=L, families=None, context=False, optional=None):
    """A fresh copy of the CD45 example in the README's standard layout (four workers), with edits."""
    config=copy_example(tmp_path/f"cd45-{len(list(tmp_path.glob('cd45-*')))}")
    raw=yaml.safe_load(config.read_text())
    raw['run']['max_wall_hours']=hours
    raw['run']['worker_gpus']=['0','1','2','3']
    if families is not None: raw['run']['enabled_families']=families
    raw['execution']['canonical_observation_profile']=profile
    if context:
        raw['execution'].pop('context_preset', None)  # this fixture intentionally authors custom switches
        raw['execution'].update(context_profile='shared_evidence',output_profile='explicit_explanation',
            reference_profile='full_refs')
    if optional:
        template=config.parent/raw['execution']['tranche_config_path']
        common=json.loads(template.read_text())
        common['optional']={'observations': optional}
        template.write_text(json.dumps(common))
    config.write_text(yaml.safe_dump(raw,sort_keys=False))
    return ce.load_definition(config)


def args():
    return SimpleNamespace(worker_gpus=None,max_wall_h=None,worker_budget_gpu_h=None,provider_max_attempts=4,
        seed=None,cpus_per_task=4,mem_gb=48,account='example-account',partition='gpu',gpu_type='h100',llm_gpu=None)

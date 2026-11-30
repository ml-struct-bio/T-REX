"""Consumer tests for authored run shape and safe target-package substitution."""
import json

import pytest
import yaml

from trex import campaign_entry as ce
from trex.campaign.definition_resolution import launch_values
from trex.tests.fixtures.campaign_definition_resolution import ROOT, args, changed


@pytest.mark.parametrize('workers', [('0',), ('0', '1')])
def test_yaml_worker_edit_reaches_allocation_and_written_campaign(tmp_path, workers):
    definition = changed(tmp_path, hours=12)
    raw = yaml.safe_load(definition.yaml_path.read_text())
    raw['run']['worker_gpus'] = list(workers)
    definition.yaml_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    definition = ce.load_definition(definition.yaml_path)
    values, origins = launch_values(definition, args())
    launch = ce.parse_launch(**values)
    assert tuple(launch.worker_gpus) == workers
    assert launch.worker_budget_gpu_h == 12 * len(workers)
    assert origins['worker_gpus'] == 'campaign.run.worker_gpus'
    run = tmp_path / 'run'
    run.mkdir()
    path = ce.write_run_campaign(definition, run, source_root=ROOT, launch=launch,
        families=['complexa_beam', 'structure_refilter'], claude_binary='/opt/claude')
    assert yaml.safe_load(path.read_text())['run']['worker_gpus'] == list(workers)
    header = ce._sbatch_header(run, launch, name='test', hours=12, log='log')
    assert f'#SBATCH --gres=gpu:h100:{len(workers)}' in header

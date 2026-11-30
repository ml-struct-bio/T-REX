"""Fixtures and helpers that ``test_campaign_model_switching.py`` shares with other test modules."""

import yaml
from trex import campaign_entry as ce
from trex.tests.fixtures.campaign_definition_resolution import changed


def configured(tmp_path, profile, *, qwen=False, **edits):
    definition = changed(tmp_path, hours=12)
    raw = yaml.safe_load(definition.yaml_path.read_text())
    raw['llm']['profile'] = profile
    if qwen:
        raw['llm'].pop('max_cost_usd')  # API USD accounting is not local GPU accounting.
        raw['run'].update(worker_gpus=['1', '2', '3'], llm_gpu='0')
        raw['llm'].update(base_url='http://127.0.0.1:12000/v1', server={
            'python': '/fixture/vllm/bin/python', 'model_path': '/fixture/weights',
            'model_manifest': '/fixture/weights.sha256', 'gpu': '0'})
    raw['llm'].update(edits)
    definition.yaml_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return ce.load_definition(definition.yaml_path)

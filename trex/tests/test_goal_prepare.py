import json
import pytest
import yaml
from trex import campaign_entry as ce
from trex.campaign.execution_policy import ExecutionConfig
from trex.context_profiles import GOAL_CONTEXT, PRESENTATION_FIELDS
from trex.tests.fixtures.campaign_definition_resolution import changed
from trex.tests.fixtures.campaign_entry_prepare_and_approve import prepared_fixture

@pytest.fixture
def definition(tmp_path):
    definition = changed(tmp_path, hours=12)
    raw = yaml.safe_load(definition.yaml_path.read_text())
    raw['execution']['context_preset'] = 'goals'
    definition.yaml_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return ce.load_definition(definition.yaml_path)

def test_actual_prepare_goal_profile_and_frozen_identity(prepared_fixture, definition):
    (prepare, _, _) = prepared_fixture
    (code, run) = prepare('goal', extra={'campaign': definition.template['template_id']}, **{'--config': str(definition.yaml_path), '--worker-gpus': None, '--max-wall-h': None, '--worker-budget-gpu-h': None, '--seed': None})
    assert code == 3
    manifest = json.loads((run / ce.FILES['manifest']).read_text())
    controller = json.loads((run / ce.FILES['controller_config_draft']).read_text())
    authored = yaml.safe_load((run / ce.FILES['campaign']).read_text())
    resolved = ExecutionConfig.parse(authored['execution'])
    assert authored['execution']['context_preset'] == 'goals'
    assert resolved.context_profile == controller['campaign']['context_profile'] == GOAL_CONTEXT
    assert manifest['configuration_resolution']['context']['resolved'] == {k: controller['campaign'][k] for k in PRESENTATION_FIELDS}
    assert controller['total_gpu_h'] == 48 and controller['evaluation_tranche_size'] == 1
    assert manifest['llm']['effort'] == 'medium'
    assert ce._manifest_files_unchanged(run, manifest) == []
    frozen = run / ce.FILES['resolved_definition']
    frozen.write_text(frozen.read_text() + ' ')
    assert ce._manifest_files_unchanged(run, manifest)

def test_custom_alias_profile_does_not_break_goal_view():
    from trex.tests.fixtures.goal_presentation import sample
    from trex.llm.context_packing import pack_request
    from trex.reference_transport import AliasDialogue, PROFILE
    body = sample()
    context = body['task_context']
    context.update(reference_profile=PROFILE, snapshot_id='s' * 64)
    context['detail_refs'] = [item['detail_ref'] for item in context['lineage_return_summaries']['items'].values()]
    for ref in context['detail_refs']:
        ref['archive_id'] = '12345678-1234-1234-1234-123456789abc'
    request = pack_request(body, 'system', max_bytes=2000000)
    transported = AliasDialogue(context, 'planner').encode(request)
    assert transported['reference_transport']['reference_view_id']

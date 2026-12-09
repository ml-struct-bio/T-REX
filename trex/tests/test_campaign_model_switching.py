"""Provider switching through the authored CD45 example YAML, without real providers.

These tests validate configuration consumers, not checkpoint availability or
model qualification. The production YAML stays on the selected Opus profile.
"""
import pytest
import yaml

from trex import campaign_entry as ce
from trex.llm.profiles import get_profile, resolve_llm
from trex.tests.fixtures.campaign_definition_resolution import changed, args, ROOT
from trex.campaign.definition_resolution import launch_values
from trex.campaign.config import parse_campaign


from trex.tests.fixtures.campaign_model_switching import configured  # noqa: F401


@pytest.mark.parametrize('profile', ['opus5_32k_medium', 'sonnet55_medium_v1', 'opus5_medium_v1'])
def test_claude_single_profile_edit_reaches_template_and_written_campaign(tmp_path, profile):
    definition = configured(tmp_path, profile)
    chosen = get_profile(profile)
    assert definition.campaign.llm.effort == 'medium'
    assert definition.campaign.llm.model == chosen.requested_model
    assert definition.template['tranche_controller']['provider_limits']['max_output_tokens_per_call'] == chosen.max_tokens
    launch = ce.parse_launch(**launch_values(definition, args())[0])
    run = tmp_path/'run'; run.mkdir()
    path = ce.write_run_campaign(definition, run, source_root=ROOT, launch=launch,
        families=['complexa_beam', 'structure_refilter'], claude_binary='/fixture/claude')
    raw = yaml.safe_load(path.read_text())
    assert raw['llm']['profile'] == profile
    written = parse_campaign(path)
    assert written.llm.effort == 'medium'
    assert written.llm.max_tokens == chosen.max_tokens
    # The written run campaign preserves the authored monetary cap.
    assert raw['llm']['max_cost_usd'] == definition.campaign.llm.max_cost_usd
    assert raw['run']['llm_gpu'] is None


def test_qwen_requires_explicit_server_gpu_and_different_cost_accounting(tmp_path):
    definition = configured(tmp_path, 'qwen_v1', qwen=True)
    assert definition.campaign.llm.enable_thinking
    assert definition.campaign.llm.effort is None
    launch = ce.parse_launch(**launch_values(definition, args())[0])
    assert launch.llm_gpu == '0' and launch.worker_budget_gpu_h == 36
    assert launch.as_dict()['allocation_gpus'] == 4
    assert definition.template['tranche_controller']['provider_limits']['max_output_tokens_per_call'] == 16384


@pytest.mark.parametrize('edits', [dict(effort='high'), dict(max_tokens=16384),
    dict(model='claude-cli/claude-sonnet-5-5')])
def test_profile_cannot_silently_mix_model_effort_or_output_limit(tmp_path, edits):
    with pytest.raises(ce.PrepareError, match='conflict|fixes model'):
        configured(tmp_path, 'opus5_32k_medium', **edits)


def test_qwen_does_not_silently_ignore_claude_cost_cap(tmp_path):
    with pytest.raises(ce.PrepareError, match='Claude CLI accounting'):
        configured(tmp_path, 'qwen_v1', qwen=True, max_cost_usd=500)


def test_historical_high_profiles_are_explicit_and_unchanged():
    assert get_profile('opus5_v1').effort == 'high'
    assert get_profile('sonnet55_v1').effort == 'high'
    assert resolve_llm(model='claude-cli/claude-opus-5', campaign=True).effort == 'medium'


def test_relative_server_paths_keep_the_campaign_folder_in_the_run_campaign(tmp_path):
    server = {'python': 'venv/bin/python', 'model_path': 'weights', 'model_manifest': 'weights.sha256', 'gpu': '0'}
    definition = configured(tmp_path, 'qwen_v1', qwen=True, server=server)
    launch = ce.parse_launch(**launch_values(definition, args())[0])
    run = tmp_path / 'run'; run.mkdir()
    path = ce.write_run_campaign(definition, run, source_root=ROOT, launch=launch,
        families=['complexa_beam', 'structure_refilter'], claude_binary='/fixture/claude')
    assert parse_campaign(path).llm.server == definition.campaign.llm.server

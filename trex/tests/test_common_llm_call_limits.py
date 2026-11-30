"""Common inference ceilings without model-specific scientific safeguards."""
import hashlib
import json

import pytest
from trex.campaign_entry import PrepareError
from trex.llm.profiles import get_profile, resolve_llm, qualified_local_profile
from trex.tests.fixtures.campaign_model_switching import configured
from trex.llm.registry import qualified_local_qwen_transport
from trex.llm.local_server import serving_decoding_flags

PROFILES = ('opus5_32k_medium', 'sonnet55_32k_medium', 'qwen_32k')

@pytest.mark.parametrize('name', PROFILES)
def test_authored_profile_reaches_consumer_with_common_ceiling(tmp_path, name):
    definition = configured(tmp_path, name, qwen=qualified_local_profile(name))
    profile = get_profile(name)
    resolved = resolve_llm(model=None, profile=name, campaign=True)
    assert definition.campaign.llm.max_tokens == resolved.max_tokens == 32768
    assert definition.campaign.llm.timeout_s == resolved.timeout_s == 600
    assert definition.template['tranche_controller']['provider_limits']['max_output_tokens_per_call'] == 32768
    assert profile.max_retries == 1
    assert resolved.enable_thinking
    assert profile.effort == (None if qualified_local_profile(name) else 'medium')

@pytest.mark.parametrize('name,sha', [
    ('opus5_32k_medium','2205aa1d2c857ddeb5be13add65bb94208fe5d5d021b79d3fd02c38a1648b584'),
    ('sonnet55_medium_v1','1d1b9e81f2fdfd551bcee81c0008c2bfbc5bf2d744b59bbf26e7564030af5819'),
    ('qwen_v1','5ec9543026974596ca27c9072ab2eeddcaad303138aa4370b556772327a5766e'),
])
def test_profile_settings_preserve_frozen_content_except_approved_name(name, sha):
    record = get_profile(name).as_record()
    assert record['name'] == name
    body = {key: value for key, value in record.items() if key != 'profile_sha256'}
    if name == 'opus5_32k_medium':
        # The public rename changes the hash; all other fields stay frozen.
        body['name'] = 'opus5_32k_medium_v1'
    assert hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest() == sha

@pytest.mark.parametrize('old,new', [('sonnet55_medium_v1','sonnet55_32k_medium'),
                                    ('qwen_v1','qwen_32k')])
def test_only_name_and_call_ceiling_change(old, new):
    before, after = get_profile(old).as_record(), get_profile(new).as_record()
    changed = {key for key in before if before[key] != after[key]}
    assert changed == {'name','timeout_s','max_tokens','profile_sha256'}

@pytest.mark.parametrize('name', ['qwen_v1','qwen_32k'])
def test_local_profiles_share_existing_transport_even_outside_campaign(monkeypatch, name):
    monkeypatch.setenv('TREX_LLM_PROFILE', name)
    monkeypatch.delenv('TREX_LLM_RESOLVED', raising=False)
    monkeypatch.delenv('TREX_CAMPAIGN_GOAL_PROFILE', raising=False)  # outside a campaign profile
    assert qualified_local_qwen_transport(campaign=False)
    assert serving_decoding_flags() == ['--reasoning-parser','qwen3']

@pytest.mark.parametrize('name', ['legacy_public_qwen','sonnet55_32k_medium',None])
def test_unrelated_profile_not_promoted_to_local_transport(name):
    assert not qualified_local_profile(name)

def test_new_local_profile_retains_endpoint_validation(tmp_path):
    with pytest.raises(PrepareError, match='(?i)loopback|localhost|local'):
        configured(tmp_path, 'qwen_32k', qwen=True, base_url='https://example.com/v1')

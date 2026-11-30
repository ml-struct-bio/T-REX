"""Publication profile spellings have one current executable meaning."""
from pathlib import Path
import pytest
from trex import context_profiles as profiles
from trex import assessment_memory
from trex.campaign.execution_policy import ExecutionConfig

_COMMON_EXECUTION = {"tranche_config_path": str(Path(__file__).resolve().parents[2] / "config/campaigns/structural.template.json")}

@pytest.mark.parametrize('field,validator,value',[
    ('context_profile',profiles.configured_profile,'compact'),
    ('context_profile',profiles.configured_profile,'shared_evidence'),
    ('context_profile',profiles.configured_profile,'goal_context'),
    ('output_profile',profiles.configured_output_profile,'supervisor_explanation'),
    ('output_profile',profiles.configured_output_profile,'explicit_explanation'),
    ('reference_profile',profiles.configured_reference_profile,'aliases'),
    ('reference_profile',profiles.configured_reference_profile,'full_refs'),
])
def test_current_spellings_are_preserved_by_their_real_validators(field,validator,value):
    assert validator({'campaign':{field:value}})==value

@pytest.mark.parametrize('field,validator,value',[
    ('context_profile',profiles.configured_profile,'context_efficiency_v1'),
    ('context_profile',profiles.configured_profile,'context_efficiency_v2'),
    ('context_profile',profiles.configured_profile,'goal_context_v1'),
    ('output_profile',profiles.configured_output_profile,'canonical_trace_v1'),
    ('output_profile',profiles.configured_output_profile,'canonical_trace_v2'),
    ('reference_profile',profiles.configured_reference_profile,'reference_aliases_v1'),
])
def test_retired_spellings_do_not_select_another_current_behavior(field,validator,value):
    with pytest.raises(ValueError):validator({'campaign':{field:value}})

@pytest.mark.parametrize('profile,evidence,goal',[
    ('compact',False,False),('shared_evidence',True,False),('goal_context',True,True),
])
def test_current_context_gates_follow_the_authored_behavior(profile,evidence,goal):
    context={'context_efficiency_profile':profile}
    assert profiles.uses_evidence_links(context) is evidence
    assert profiles.uses_goal_context(context) is goal

@pytest.mark.parametrize('preset',['core','goals','legacy'])
def test_preset_configuration_uses_current_names_and_one_resolved_identity(preset):
    config=ExecutionConfig.parse({**_COMMON_EXECUTION, 'context_preset':preset})
    record=profiles.preset_record(config)
    assert record['authored_preset']==preset
    assert tuple(record['resolved'][key] for key in profiles.PRESENTATION_FIELDS)==profiles.PRESETS[preset]
    assert 'TREX_STATE_LABEL_PROFILE' not in config.environment()

@pytest.mark.parametrize('preset',['core_v1','goal_v1'])
def test_retired_preset_names_are_rejected(preset):
    with pytest.raises(ValueError):ExecutionConfig.parse({**_COMMON_EXECUTION, 'context_preset':preset})

def test_assessment_uses_one_current_spelling(monkeypatch):
    assert assessment_memory.validate_profile('advisory')=='advisory'
    monkeypatch.setenv('TREX_ASSESSMENT_PROFILE','advisory')
    assert assessment_memory.enabled()
    with pytest.raises(ValueError):assessment_memory.validate_profile('advisory_assessment_v1')

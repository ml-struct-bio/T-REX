"""Native model-list conversion, call and deadline budgets, and truthful failure diagnostics."""
import pytest

from trex.backends.complexa import canonical_af2_overrides
from trex.execution import deadline
from trex.execution.control_actions import ACTION_SCHEMA, action_schema, validate_shape
from trex import supervisor


def test_one_model_index_needs_no_container_conversion_or_evaluation_count():
    for index in range(5):
        overrides = canonical_af2_overrides(index)
        assert f'++generation.reward_model.reward_models.af2folding.model_nums={index}' in overrides
        assert not any('_convert_' in value or '.num_models=' in value for value in overrides)
    for value in ('0,1,2,3,4', 5, '0'):
        with pytest.raises(ValueError, match='model index'):
            canonical_af2_overrides(value)


def test_single_model_default_is_byte_identical():
    assert canonical_af2_overrides() == [
        '++generation.reward_model.reward_models.af2folding.model_nums=0',
        '++generation.reward_model.reward_models.af2folding.num_recycles=3',
        '++generation.reward_model.reward_models.af2folding.use_initial_guess=True',
        '++generation.reward_model.reward_models.af2folding.use_multimer=True',
    ]


def test_call_exhaustion_does_not_claim_campaign_ended(monkeypatch):
    monkeypatch.setenv('TREX_PLANNING_DEADLINE_EPOCH', '1000')
    monkeypatch.setattr(deadline.time, 'time', lambda: 100.)
    with pytest.raises(deadline.CallBudgetExhausted, match='retry budget not reset') as exc:
        deadline.remaining_call_seconds(-0.2)
    assert exc.value.reason_code == 'call_budget_exhausted'


def test_actual_campaign_deadline_is_distinct(monkeypatch):
    monkeypatch.setenv('TREX_PLANNING_DEADLINE_EPOCH', '99')
    monkeypatch.setattr(deadline.time, 'time', lambda: 100.)
    with pytest.raises(deadline.PlanningDeadlineReached, match='cleanup reserved'):
        deadline.remaining_call_seconds(300.)


def test_remaining_call_budget_stays_bounded(monkeypatch):
    monkeypatch.setenv('TREX_PLANNING_DEADLINE_EPOCH', '110')
    monkeypatch.setattr(deadline.time, 'time', lambda: 100.)
    assert deadline.remaining_call_seconds(300.) == 10.
    assert deadline.remaining_call_seconds(3.) == 3.


def test_missing_action_field_names_are_reported():
    action = dict.fromkeys(action_schema()['required'], 'placeholder')
    del action['reason_refs']
    with pytest.raises(ValueError, match='Missing scientific action fields: reason_refs'):
        validate_shape(action)


def test_supervisor_repair_names_the_bad_action(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    action = dict.fromkeys(action_schema()['required'], 'placeholder')
    del action['reason_refs']
    ok, reason = supervisor._validate_schema({'actions': [action]}, set())
    assert not ok
    assert reason == 'invalid_scientific_action:actions[0]:Missing scientific action fields: reason_refs'


def test_lease_instructions_explain_review_does_not_extend_authority():
    text = ACTION_SCHEMA['resource_increment_fields']['next_review_after_s']
    assert 'gpu_h*3600' in text
    assert 'does not extend the lease' in text


def test_restart_profile_is_explicit_and_historical_profile_unchanged():
    from trex.llm.profiles import get_profile
    old, new = get_profile('opus5_v1'), get_profile('opus5_32k_v1')
    assert (old.max_tokens, old.timeout_s) == (16384, 300.)
    assert (new.max_tokens, new.timeout_s) == (32768, 600.)
    assert (new.requested_model, new.effort, new.max_retries) == (old.requested_model, old.effort, old.max_retries)

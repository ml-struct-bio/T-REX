"""Current ActionCandidate schema: seven fields, retired fields absent and rejected."""
from dataclasses import fields

import pytest

from trex.archive import _reconstruct
from trex.identity import RecordRef
from trex.schemas import ActionCandidate, to_jsonable

CURRENT_FIELDS = {'candidate_id', 'hypothesis_refs', 'parent_result_id', 'method_family',
                  'config_delta', 'refilter_role', 'intent_contract'}

RETIRED_FIELD_VALUES = {
    'estimated_cost_class': None,
    'evidence_refs': ['Duplicate evidence must not be accepted'],
    'expected_signal': 'A duplicate expectation must not be accepted',
    'feasibility': {'backend_healthy': True, 'runtime_bucket_id': 'rb', 'compiler_ok': True,
                    'verifier_ok': True, 'route_cap_ok': True, 'cost_ok': True},
    'runtime_bucket_id': 'Do not relocate the same stored copy',
    'lane_id': 'generation',
    'operator_id': 'rfd4_proteina_default',
    'downstream_route_plan': ['structure_refilter'],
    'supervisor_mode': 'exploit',
}


def current(**changes):
    values = dict(candidate_id='same-execution-id',
                  hypothesis_refs=[RecordRef('11111111-1111-4111-8111-111111111111', 'hypothesis', 'H1', 'a' * 64)],
                  parent_result_id=None, method_family='rfd4_proteina', config_delta={'nsteps': 80},
                  refilter_role=None,
                  intent_contract={'description': 'Existing source and execution contract',
                                   'execution_parent_ref': None})
    return ActionCandidate(**{**values, **changes})


def test_current_candidate_has_exactly_the_seven_fields_and_round_trips():
    candidate = current()
    row = to_jsonable(candidate)
    assert len(fields(ActionCandidate)) == 7
    assert len(row) == 7
    assert set(row) == CURRENT_FIELDS
    assert 'mode' not in row['intent_contract']
    assert type(_reconstruct(ActionCandidate, row)) is ActionCandidate
    assert to_jsonable(_reconstruct(ActionCandidate, row)) == row


@pytest.mark.parametrize('removed', RETIRED_FIELD_VALUES)
def test_removed_field_is_absent_from_instance_class_and_row(removed):
    candidate = current()
    row = to_jsonable(candidate)
    assert removed not in row
    assert removed not in row['intent_contract']
    assert not hasattr(candidate, removed)
    assert not hasattr(ActionCandidate, removed)


@pytest.mark.parametrize('removed,value', RETIRED_FIELD_VALUES.items())
def test_constructor_rejects_removed_field(removed, value):
    with pytest.raises(TypeError, match=removed):
        current(**{removed: value})

"""Candidate reduction retains the chosen comparison without inventing an origin.

These current-record read-view checks do not select comparisons, qualify
predictors or grant execution.
"""
from copy import deepcopy
import pytest
from trex.candidate_comparisons import local_baseline_id
from trex.identity import digest
from trex.llm.context_packing import _candidates, _core_candidates
from trex.schemas import ActionCandidate, to_jsonable
from trex.supervisor import _candidate_for_prompt
LOCAL = '11111111-1111-4111-8111-111111111111'
FOREIGN = '22222222-2222-4222-8222-222222222222'
MISSING = object()
PATHS = {'compact': (_candidates,), 'core': (_core_candidates,), 'compact-to-core': (_candidates, _core_candidates)}

def reference(origin=LOCAL, sha='a', local_id='R17'):
    return {'archive_id': origin, 'kind': 'result', 'local_id': local_id, 'row_sha256': sha * 64}

def contract(primary=MISSING):
    out = {'intent': 'structural_improvement', 'execution_parent_ref': reference(sha='c', local_id='R21'), 'frozen_parent': {'path': '/frozen/input-R21.pdb', 'sha256': 'd' * 64}, 'frozen_metric_reference': {'path': '/frozen/reference-R21.pdb', 'sha256': 'e' * 64}}
    if primary is not MISSING:
        out['primary_comparison_ref'] = primary
    return out

def row(binding, baseline=MISSING):
    out = {'candidate_id': 'selected-comparison', 'hypothesis_refs': [], 'parent_result_id': 'R21', 'method_family': 'proteinmpnn_redesign', 'config_delta': {'sampling_temp': 0.1}, 'refilter_role': None, 'intent_contract': binding}
    if baseline is not MISSING:
        out['baseline_result_id'] = baseline
    return out

def packed(source, path):
    original = deepcopy(source)
    original_hash = digest(source)
    payload = {'candidates': [source]}
    for step in PATHS[path]:
        step(payload)
    assert source == original and digest(source) == original_hash
    return payload['candidates'][0]

@pytest.mark.parametrize('difference', ['archive', 'row-hash'])
def test_distinct_exact_comparators_stay_distinct_after_core(difference):
    first = reference()
    second = reference(origin=FOREIGN) if difference == 'archive' else reference(sha='b')
    assert first['local_id'] == second['local_id'] and first != second
    for path in ('core', 'compact-to-core'):
        one = packed(row(contract(first)), path)['intent_contract']
        two = packed(row(contract(second)), path)['intent_contract']
        assert one != two, 'Different origins/revisions must not collapse to one local ID'
        assert one['primary_comparison_ref'] == first
        assert two['primary_comparison_ref'] == second

@pytest.mark.parametrize('path', PATHS)
def test_execution_input_and_chosen_comparison_remain_separate(path):
    selected = reference(local_id='R17')
    source = row(contract(selected))
    view = packed(source, path)
    assert view['parent_result_id'] == 'R21'
    assert view['intent_contract']['execution_parent_ref'] == source['intent_contract']['execution_parent_ref']
    assert view['intent_contract']['primary_comparison_ref'] == selected
    for key in ('candidate_id', 'hypothesis_refs', 'method_family', 'config_delta', 'refilter_role'):
        assert view[key] == source[key]

@pytest.mark.parametrize('form', ['single-exact', 'single-null', 'single-absent', 'multiple'])
def test_each_source_contract_keeps_supplied_primary_presence(form):
    if form == 'single-exact':
        supplied = contract(reference())
    elif form == 'single-null':
        supplied = contract(None)
    elif form == 'single-absent':
        supplied = contract()
    else:
        supplied = [contract(reference()), contract(None), contract(), contract(reference(FOREIGN, 'b'))]
    for path in ('core', 'compact-to-core'):
        view = packed(row(supplied), path)['intent_contract']
        before = supplied if isinstance(supplied, list) else [supplied]
        after = view if isinstance(view, list) else [view]
        assert len(after) == len(before)
        for (source, actual) in zip(before, after):
            assert ('primary_comparison_ref' in actual) == ('primary_comparison_ref' in source)
            if 'primary_comparison_ref' in source:
                assert actual['primary_comparison_ref'] == source['primary_comparison_ref']
            assert 'primary_comparison_local_id' not in actual
            for key in ('intent', 'execution_parent_ref', 'frozen_parent', 'frozen_metric_reference'):
                assert actual[key] == source[key]


@pytest.mark.parametrize('path', PATHS)
def test_absent_scalar_is_not_manufactured_as_an_explicit_null(path):
    source = row(contract(reference()))
    assert 'baseline_result_id' not in source
    assert 'baseline_result_id' not in packed(source, path)


def test_rendering_and_packing_do_not_rewrite_current_records(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    candidate = ActionCandidate('raw-record', [], 'R21', 'proteinmpnn_redesign', {}, intent_contract=contract(reference()))
    original = deepcopy(to_jsonable(candidate))
    original_hash = digest(original)
    full = _candidate_for_prompt(candidate)
    assert full['baseline_result_id'] is None
    for path in ('core', 'compact-to-core'):
        view = packed(full, path)
        assert 'baseline_result_id' in view and view['baseline_result_id'] == full['baseline_result_id']
    assert to_jsonable(candidate) == original and digest(to_jsonable(candidate)) == original_hash
    assert 'baseline_result_id' not in original
    assert original['intent_contract']['primary_comparison_ref'] == reference()

def test_repeated_core_keeps_exact_identity_without_reinterpretation():
    source = row(contract(reference(FOREIGN, 'b')))
    payload = {'candidates': [source]}
    _core_candidates(payload)
    assert payload['candidates'][0]['intent_contract']['primary_comparison_ref'] == reference(FOREIGN, 'b')
    assert 'baseline_result_id' not in payload['candidates'][0]
    first = deepcopy(payload)
    assert _core_candidates(payload) is None
    assert payload == first

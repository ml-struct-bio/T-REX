"""One exact comparator for new candidates, without rewriting historical meaning."""
from copy import deepcopy
from dataclasses import fields, replace
import json
from pathlib import Path
import pytest
from trex.archive import Archive, _reconstruct
from trex.archive_schema import archive_layout
from trex.candidate_comparisons import comparison_ref, local_baseline_id, result_ref
from trex.candidate_hypotheses import candidate_intent_contracts
from trex.identity import RecordRef, digest
from trex.schemas import ActionCandidate, ResultRecord, to_jsonable
ORIGIN = '11111111-1111-4111-8111-111111111111'
FOREIGN = '22222222-2222-4222-8222-222222222222'
CURRENT_FIELDS = {'candidate_id', 'hypothesis_refs', 'parent_result_id', 'method_family', 'config_delta', 'refilter_role', 'intent_contract'}

def ref(*, archive_id=ORIGIN, kind='result', local_id='same-id', sha='a'):
    return RecordRef(archive_id, kind, local_id, sha * 64)

def current(**changes):
    values = dict(candidate_id='unchanged-execution-identity', hypothesis_refs=[ref(kind='hypothesis', local_id='H1', sha='b')], parent_result_id='input-A', method_family='proteinmpnn_redesign', config_delta={'num_sequences': 2}, refilter_role=None, intent_contract={'primary_comparison_ref': ref().to_dict()})
    return ActionCandidate(**{**values, **changes})

def old_baseline(value, **changes):
    row = {**to_jsonable(current()), 'baseline_result_id': value}
    return {**row, **changes}

def test_current_seven_stores_only_the_existing_exact_comparison_owner():
    action = current()
    row = to_jsonable(action)
    assert len(fields(ActionCandidate)) == len(row) == 7
    assert set(row) == CURRENT_FIELDS
    assert not hasattr(ActionCandidate, 'baseline_result_id')
    assert not hasattr(action, 'baseline_result_id')
    assert set(row['intent_contract']) == {'primary_comparison_ref'}
    assert comparison_ref(action) == ref()
    assert local_baseline_id(action, archive_id=ORIGIN) == 'same-id'
    assert type(_reconstruct(ActionCandidate, row)) is ActionCandidate
    assert type(_reconstruct(ActionCandidate, row)) is ActionCandidate
    assert to_jsonable(_reconstruct(ActionCandidate, row)) == row

@pytest.mark.parametrize('value', [None, 'same-id', '', False, 0, [], {}])
def test_current_constructor_rejects_even_a_null_or_falsy_scalar_copy(value):
    with pytest.raises(TypeError, match='baseline_result_id'):
        current(baseline_result_id=value)

@pytest.mark.parametrize('raw', [False, True])
def test_foreign_comparator_never_aliases_a_local_result_with_the_same_id(raw):
    foreign = ref(archive_id=FOREIGN)
    action = current(intent_contract={'primary_comparison_ref': foreign.to_dict()})
    candidate = to_jsonable(action) if raw else action
    assert comparison_ref(candidate) == foreign
    assert local_baseline_id(candidate, archive_id=ORIGIN) is None
    assert local_baseline_id(candidate, archive_id=FOREIGN) == 'same-id'
    assert local_baseline_id(candidate) is None

@pytest.mark.parametrize('reverse', [False, True])
def test_hypothesis_order_and_foreign_source_ids_cannot_infer_comparator_scope(reverse):
    refs = [ref(kind='hypothesis', local_id='same-id', sha='b'), ref(archive_id=FOREIGN, kind='hypothesis', local_id='same-id', sha='c')]
    if reverse:
        refs.reverse()
    chosen = ref(archive_id=FOREIGN, sha='d')
    action = current(hypothesis_refs=refs, intent_contract={'primary_comparison_ref': chosen.to_dict()})
    assert comparison_ref(action) == chosen
    assert local_baseline_id(action) is None
    assert local_baseline_id(action, archive_id=ORIGIN) is None
    assert local_baseline_id(action, archive_id=FOREIGN) == chosen.local_id
    unchosen = replace(action, intent_contract={'primary_comparison_ref': None})
    assert comparison_ref(unchosen) is None
    assert local_baseline_id(unchosen, archive_id=ORIGIN) is None
    assert local_baseline_id(unchosen, archive_id=FOREIGN) is None

@pytest.mark.parametrize('contract', [None, {}, {'primary_comparison_ref': None}])
def test_source_free_system_contract_does_not_acquire_a_hypothesis_requirement(contract):
    action = current(hypothesis_refs=[ref(archive_id=FOREIGN, kind='hypothesis')], intent_contract=deepcopy(contract))
    before = to_jsonable(action)
    assert candidate_intent_contracts(action, {}, archive_id=None) == [contract]
    assert comparison_ref(action) is None
    assert local_baseline_id(action, archive_id=ORIGIN) is None
    assert to_jsonable(action) == before

def test_system_comparison_only_contract_remains_source_free():
    contract = {'primary_comparison_ref': ref().to_dict()}
    action = current(hypothesis_refs=[], intent_contract=deepcopy(contract))
    assert candidate_intent_contracts(action, {}, archive_id=None) == [contract]
    assert local_baseline_id(action, archive_id=ORIGIN) == 'same-id'

@pytest.mark.parametrize('kind', ['hypothesis', 'candidate', 'launch', 'evidence', 'receipt'])
def test_new_exact_owner_rejects_non_result_reference_kinds(kind):
    action = current(intent_contract={'primary_comparison_ref': ref(kind=kind).to_dict()})
    before = to_jsonable(action)
    with pytest.raises(ValueError):
        comparison_ref(action)
    with pytest.raises(ValueError):
        local_baseline_id(action, archive_id=ORIGIN)
    assert to_jsonable(action) == before

def test_comparison_views_preserve_execution_snapshot_native_and_resource_payloads(monkeypatch):
    contract = {'primary_comparison_ref': ref(local_id='comparison-B').to_dict(), 'snapshot_id': 'f' * 64, 'execution_parent_ref': ref(local_id='input-A', sha='b').to_dict(), 'frozen_parent': {'path': '/frozen/A.pdb', 'sha256': 'c' * 64}, 'frozen_metric_reference': {'path': '/frozen/reference-A.pdb', 'sha256': 'd' * 64}, 'proton_execution': {'request': {'native': {'solver': {'lambda': 0.3, 'max_edits': 20}}, 'cpu_threads': 8, 'seed': 0}}}
    action = current(intent_contract=contract)
    before = to_jsonable(action)

    def forbidden(*args, **kwargs):
        raise AssertionError('Comparison projection must not rescan an archive')
    monkeypatch.setattr(Archive, 'iter_records', forbidden)
    assert comparison_ref(action) == ref(local_id='comparison-B')
    assert local_baseline_id(action, archive_id=ORIGIN) == 'comparison-B'
    assert action.parent_result_id == 'input-A'
    assert to_jsonable(action) == before

def test_result_reference_hashes_the_actual_row_not_a_matching_id_or_artifact_path():
    row = ResultRecord('same-id', ['generator'], 'target', 'rfd4_proteina',  {'plddt': 80.0},   0.25, 'ok', artifacts={'pdb': '/frozen/result.pdb'})
    before = to_jsonable(row)
    actual = result_ref(row, archive_id=ORIGIN)
    assert actual == RecordRef(ORIGIN, 'result', row.result_id, digest(before))
    changed = replace(row, metrics={'plddt': 81.0})
    alternate = result_ref(changed, archive_id=ORIGIN)
    assert alternate.local_id == actual.local_id and alternate.row_sha256 != actual.row_sha256
    assert result_ref(row, archive_id=FOREIGN).archive_id == FOREIGN
    assert to_jsonable(row) == before

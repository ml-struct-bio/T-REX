"""Alias wire contracts restore exact references; malformed comparison responses are rejected, not repaired."""
from copy import deepcopy
import json
import pytest
from trex.identity import RecordRef, digest
from trex.reference_transport import AliasDialogue, PROFILE, restore, restore_input

ORIGIN = '00000000-0000-0000-0000-000000000001'
OTHER = '00000000-0000-0000-0000-000000000002'


def _wire(prior=None):
    refs = [RecordRef(ORIGIN, 'result', f'R-source-{i}', digest({'actual_row': i})).to_dict() for i in range(2)]
    body = {'task_context': {'input_rows': [{'ref': r, 'metrics': {'pLDDT': 92.}} for r in refs]},
            'candidates': [{'candidate_id': 'C1', 'intent_contract': {
                'execution_parent_ref': refs[0], 'primary_comparison_ref': refs[1]}}]}
    if prior is not None:
        body['hypotheses'] = [{'description': 'Prior R1 belongs to its original view.', 'reference_origin': prior}]
    context = {'snapshot_id': digest('current snapshot'), 'reference_profile': PROFILE, 'detail_refs': refs}
    request = {'system': 'Current reference test', 'payload': json.dumps(body), 'validation_payload': json.dumps(body)}
    original = deepcopy(request)
    dialogue = AliasDialogue(context, 'planner', call_id='current-call')
    sent = dialogue.encode(request)
    assert request == original
    return sent, refs, [dialogue.by_ref[digest(r)] for r in refs]


def _card(alias):
    return {'description': f'Test whether {alias} retains its pose.', 'intent': 'structural_improvement',
            'evidence_refs': [], 'proposals': [{'method_family': 'proteinmpnn_redesign',
                'config_delta': {'num_sequences': 2}, 'execution_parent_ref': alias}],
            'comparison_refs': [{'ref': alias, 'primary': True}], 'requested_observations': []}


def _restore(card, sent):
    receipt = sent['reference_transport']
    return restore({'reference_view_id': receipt['reference_view_id'], 'cards': [card]}, receipt, role='planner')


def test_current_parent_and_structured_comparison_restore_exact_hashes():
    sent, refs, aliases = _wire()
    result, audit = _restore(_card(aliases[0]), sent)
    assert audit['rejections'] == []
    card, = result['cards']
    assert card['proposals'][0]['execution_parent_ref'] == refs[0]
    assert card['comparison_refs'] == [{'ref': refs[0], 'primary': True}]
    assert card['reference_origin']['bindings'][aliases[0]] == refs[0]
    assert card['reference_origin']['reference_view_id'] == sent['reference_transport']['reference_view_id']


def test_current_nullable_parent_is_preserved():
    sent, refs, aliases = _wire()
    card = _card(aliases[0])
    card['proposals'] = [{'method_family': 'rfd4_proteina', 'config_delta': {}, 'execution_parent_ref': None}]
    result, audit = _restore(card, sent)
    assert audit['rejections'] == []
    assert result['cards'][0]['proposals'][0]['execution_parent_ref'] is None
    assert result['cards'][0]['comparison_refs'][0]['ref'] == refs[0]


def test_current_inner_primary_comparison_encodes_and_input_roundtrips():
    sent, refs, aliases = _wire()
    contract = json.loads(sent['payload'])['candidates'][0]['intent_contract']
    assert contract == {'execution_parent_ref': aliases[0], 'primary_comparison_ref': aliases[1]}
    canonical = json.loads(restore_input(sent['payload'], sent['reference_transport']))
    assert canonical == json.loads(sent['validation_payload'])
    assert canonical['candidates'][0]['intent_contract']['primary_comparison_ref'] == refs[1]


def test_prior_reference_origin_keeps_original_namespace():
    old_ref = RecordRef(OTHER, 'result', 'other-source', digest('original row')).to_dict()
    prior = {'profile': PROFILE, 'snapshot_id': digest('prior snapshot'),
             'reference_view_id': digest('prior view'), 'bindings': {'R1': old_ref}}
    original = deepcopy(prior)
    sent, refs, aliases = _wire(prior)
    shown = json.loads(sent['payload'])['hypotheses'][0]['reference_origin']
    assert shown == original and prior == original
    assert shown['bindings']['R1'] != refs[0]
    assert json.loads(restore_input(sent['payload'], sent['reference_transport']))['hypotheses'][0]['reference_origin'] == original


@pytest.mark.parametrize('value', [None, 'alias'])
def test_independent_primary_response_rejected(value):
    sent, refs, aliases = _wire()
    card = _card(aliases[0]); card['primary_comparison_ref'] = aliases[1] if value == 'alias' else None
    result, audit = _restore(card, sent)
    assert result['cards'] == []
    assert audit['rejections'] == [{'proposal': 'cards:0', 'reason': 'independent_comparison_reference_is_not_a_response_field'}]


@pytest.mark.parametrize('shape', ['bare_alias', 'bare_typed_ref'])
def test_unwrapped_comparison_response_rejected(shape):
    sent, refs, aliases = _wire()
    card = _card(aliases[0]); card['comparison_refs'] = [aliases[0] if shape == 'bare_alias' else refs[0]]
    result, audit = _restore(card, sent)
    assert result['cards'] == []
    assert audit['rejections'] == [{'proposal': 'cards:0', 'reason': 'comparison_entries_require_ref_objects'}]


def test_bad_card_does_not_discard_independent_current_card():
    sent, refs, aliases = _wire()
    invalid = _card(aliases[0]); invalid['comparison_refs'] = [aliases[0]]
    receipt = sent['reference_transport']
    result, audit = restore({'reference_view_id': receipt['reference_view_id'],
        'cards': [invalid, _card(aliases[1])]}, receipt, role='planner')
    assert len(audit['rejections']) == 1 and len(result['cards']) == 1
    assert result['cards'][0]['comparison_refs'][0]['ref'] == refs[1]


def test_controller_reference_origin_cannot_be_forged():
    sent, refs, aliases = _wire()
    card = _card(aliases[0]); card['reference_origin'] = {'bindings': {'R1': refs[1]}}
    result, audit = _restore(card, sent)
    assert result['cards'] == []
    assert audit['rejections'][0]['reason'] == 'reference_origin_is_controller_derived'


@pytest.mark.parametrize('expanded', [False, True])
@pytest.mark.parametrize('indent', [None, 2])
def test_serialized_proton_ref_roundtrips_without_changing_source_hash(expanded, indent):
    native = RecordRef(ORIGIN, 'result', 'proton-source', digest('native row')).to_dict()
    literal = json.dumps(native, indent=indent)
    row = {'result_id': 'af2-result', 'bins': {'proton_native_diagnostics_ref': literal}}
    evaluation = RecordRef(ORIGIN, 'result', 'af2-result', digest(row)).to_dict()
    expansion = {'ref': evaluation, 'row': row}
    body = ({'context_expansions': [expansion]} if expanded else
            {'task_context': {'input_rows': [{'ref': evaluation, **row}]}})
    original = deepcopy(body)
    context = {'snapshot_id': digest('pointer snapshot'), 'detail_refs': [native, evaluation]}
    dialogue = AliasDialogue(context, 'planner', call_id='pointer-call')
    request = {'system': '', 'payload': json.dumps(body), 'validation_payload': json.dumps(body)}
    sent = dialogue.encode(request, source_expansions=[expansion] if expanded else [])
    shown = json.loads(sent['payload'])
    pointer = (shown['context_expansions'][0]['row'] if expanded else
               shown['task_context']['input_rows'][0])['bins']['proton_native_diagnostics_ref']
    assert pointer == dialogue.by_ref[digest(native)]
    receipt = sent['reference_transport']
    resolved, audit = restore({'reference_view_id': receipt['reference_view_id'],
                              'needs_context_refs': [pointer]}, receipt, role='planner')
    assert resolved['needs_context_refs'] == [native] and audit['rejections'] == []
    restored = json.loads(restore_input(sent['payload'], receipt))
    assert restored == original and body == original
    assert json.loads(sent['validation_payload']) == original
    if expanded:
        assert digest(restored['context_expansions'][0]['row']) == evaluation['row_sha256']
        occurrences = sent['reference_transport']['manifest']['exposed'][dialogue.by_ref[digest(evaluation)]]['occurrences']
        full_row, = [item for item in occurrences if item['representation'] == 'full_row']
        assert full_row['exact_source_hash'] is True
    with pytest.raises(ValueError, match='unknown_unshown_or_nonalias_reference'):
        restore({'reference_view_id': receipt['reference_view_id'], 'needs_context_refs': [native]},
                receipt, role='planner')
    tampered = deepcopy(receipt)
    path = next(iter(tampered['manifest']['serialized_refs']))
    tampered['manifest']['serialized_refs'][path] = '{}'
    with pytest.raises(ValueError, match='reference_manifest_mismatch'):
        restore_input(sent['payload'], tampered)


@pytest.mark.parametrize('case', ['malformed', 'extra_field', 'foreign_archive', 'stale_hash', 'wrong_kind', 'outside_bins'])
def test_serialized_proton_ref_never_guesses_an_unbound_source(case):
    native = RecordRef(ORIGIN, 'result', 'proton-source', digest('native row')).to_dict()
    value = dict(native)
    if case == 'extra_field':
        value['unexpected'] = 'not a typed ref'
    elif case == 'foreign_archive':
        value['archive_id'] = OTHER
    elif case == 'stale_hash':
        value['row_sha256'] = digest('changed native row')
    elif case == 'wrong_kind':
        value['kind'] = 'candidate'
    literal = 'not JSON' if case == 'malformed' else json.dumps(value)
    container = {'proton_native_diagnostics_ref': literal}
    body = {'task_context': {'input_rows': [container if case == 'outside_bins' else {'bins': container}]}}
    context = {'snapshot_id': digest('pointer snapshot'), 'detail_refs': [native, *([value] if case == 'wrong_kind' else [])]}
    dialogue = AliasDialogue(context, 'planner', call_id='unbound-pointer-call')
    request = {'system': '', 'payload': json.dumps(body), 'validation_payload': json.dumps(body)}
    sent = dialogue.encode(request)
    shown = json.loads(sent['payload'])['task_context']['input_rows'][0]
    assert (shown if case == 'outside_bins' else shown['bins']) == container
    assert not sent['reference_transport']['manifest'].get('serialized_refs')
    assert json.loads(restore_input(sent['payload'], sent['reference_transport'])) == body
    with pytest.raises(ValueError, match='unknown_unshown_or_nonalias_reference'):
        restore({'reference_view_id': sent['reference_transport']['reference_view_id'],
                 'needs_context_refs': [dialogue.by_ref[digest(native)]]},
                sent['reference_transport'], role='planner')

"""Exact observation provenance survives delayed dispatch and deduplication.

Only synthetic archive/ledger fixtures are used; no worker or predictor is run.
"""

from trex.tests.fixtures.observations_request_lifecycle import campaign
from trex.tests.fixtures.observations_request_lifecycle import bridge
from dataclasses import fields, replace
import pytest
from trex.candidate_hypotheses import hypothesis_ref, candidate_hypothesis_refs
from trex.execution.control_actions import ActionRejected, apply_actions
from trex.observations import dispatch, ledger
from trex.schemas import ActionCandidate, HypothesisCard, to_jsonable
from trex.tests.fixtures.observations_request_lifecycle import obs, admit, item, ref_of, reproject, request

from trex.tests.fixtures.observation_hypothesis_refs import _card, _queued, _admit  # noqa: F401


def test_admitted_source_survives_hypothesis_revision_before_dispatch(obs):
    (adapter, evidence) = obs
    original = _card('source')
    adapter.archive.append(original)
    evidence = reproject(adapter, evidence)
    oid = _admit(adapter, evidence, original.hypothesis_id)
    first = _queued(adapter, oid)
    adapter.archive.append(replace(original, description='A later, different strategy'))
    evidence = reproject(adapter, evidence)
    delayed = _queued(adapter, oid)
    assert delayed.hypothesis_refs == [hypothesis_ref(original, archive_id=adapter.origin)]
    assert delayed.candidate_id == first.candidate_id
    assert delayed.config_delta == first.config_delta
    request = ledger.records(adapter.ledger.read())[oid]['requests'][0]
    assert request['hypothesis_ref'] == delayed.hypothesis_refs[0].to_dict()

def test_admission_uses_decision_revision_even_if_archive_already_changed(obs):
    (adapter, evidence) = obs
    original = _card('source')
    adapter.archive.append(original)
    evidence = reproject(adapter, evidence)
    adapter.archive.append(replace(original, description='Changed after the decision snapshot'))
    oid = _admit(adapter, evidence, original.hypothesis_id)
    assert _queued(adapter, oid).hypothesis_refs == [hypothesis_ref(original, archive_id=adapter.origin)]

def test_same_observation_keeps_all_exact_sources_without_new_cost(obs):
    (adapter, evidence) = obs
    cards = [_card('first'), _card('second')]
    for card in cards:
        adapter.archive.append(card)
    evidence = reproject(adapter, evidence)
    oid = _admit(adapter, evidence, 'first')
    reserved = ledger.records(adapter.ledger.read())[oid]['reserved_gpu_h']
    assert _admit(adapter, evidence, 'second', 'q2') == oid
    assert _admit(adapter, evidence, 'first', 'q3') == oid
    candidate = _queued(adapter, oid)
    expected = [hypothesis_ref(c, archive_id=adapter.origin) for c in cards]
    assert candidate.hypothesis_refs == expected
    records = ledger.records(adapter.ledger.read())
    assert len(records) == 1
    assert records[oid]['reserved_gpu_h'] == reserved
    assert len(records[oid]['requests']) == 3

def test_dedup_keeps_two_revisions_of_the_same_hypothesis(obs):
    (adapter, evidence) = obs
    original = _card('source')
    adapter.archive.append(original)
    evidence = reproject(adapter, evidence)
    oid = _admit(adapter, evidence, 'source')
    revision = replace(original, description='Second question about the same observation')
    adapter.archive.append(revision)
    evidence = reproject(adapter, evidence)
    assert _admit(adapter, evidence, 'source', 'q2') == oid
    refs = _queued(adapter, oid).hypothesis_refs
    assert {r.row_sha256 for r in refs} == {hypothesis_ref(c, archive_id=adapter.origin).row_sha256 for c in (original, revision)}

def test_old_id_only_request_does_not_invent_a_revision(obs):
    (adapter, evidence) = obs
    original = _card('source')
    adapter.archive.append(original)
    evidence = reproject(adapter, evidence)
    oid = _admit(adapter, evidence, 'source')
    state = adapter.ledger.read()
    record = ledger.records(state)[oid]
    del record['requests'][0]['hypothesis_ref']
    with pytest.raises(ValueError, match="exact hypothesis_ref"):
        _queued(adapter, oid, state)
    record['requests'].append({'request_id': 'later', 'decision_id': 'later', 'hypothesis_id': 'known', 'hypothesis_ref': hypothesis_ref(_card('known'), archive_id=adapter.origin).to_dict()})
    with pytest.raises(ValueError, match="exact hypothesis_ref"):
        _queued(adapter, oid, state)


def test_system_observation_has_no_hypothesis_source(obs):
    (adapter, evidence) = obs
    response = admit(adapter, evidence, [item(ref_of(evidence))], 'system', 'd:system')
    oid = response['observation_requests'][0]['observation_id']
    candidate = _queued(adapter, oid)
    assert isinstance(candidate, ActionCandidate)
    assert candidate.hypothesis_refs == []

def test_unknown_or_ambiguous_source_is_not_bound_to_latest(obs):
    (adapter, evidence) = obs
    for card in (_card('ambiguous'), _card('ambiguous', 'Another revision')):
        adapter.archive.append(card)
    for hid in ('unknown', 'ambiguous'):
        oid = _admit(adapter, evidence, hid, 'legacy:' + hid)
        with pytest.raises(ValueError, match='exact hypothesis_ref'):
            _queued(adapter, oid)
        record = ledger.records(adapter.ledger.read())[oid]
        request = record['requests'][-1]
        assert request['hypothesis_id'] == hid and 'hypothesis_ref' not in request

def test_actual_supervised_card_overrides_older_snapshot_without_latest_lookup(obs):
    (adapter, evidence) = obs
    original = _card('source')
    adapter.archive.append(original)
    evidence = reproject(adapter, evidence)
    supervised = replace(original, description='The newly proposed card actually shown to Supervisor')
    adapter.archive.append(supervised)
    adapter.archive.append(replace(original, description='An unrelated later revision'))
    action = request(evidence, [item(ref_of(evidence), hypothesis_id='source')], 'supervised')
    result = apply_actions(adapter, evidence.task_context, [action], [], decision_id='d:supervised', source_hypotheses=[supervised])
    oid = result.responses['supervised']['observation_requests'][0]['observation_id']
    assert _queued(adapter, oid).hypothesis_refs == [hypothesis_ref(supervised, archive_id=adapter.origin)]

def test_canonical_requester_revision_is_durable_and_generator_origin_unchanged(obs):
    (adapter, evidence) = obs
    (generator_card, requester) = (_card('H1'), _card('H2'))
    for card in (generator_card, requester):
        adapter.archive.append(card)
    generator = next((c for c in adapter.archive.iter_records(ActionCandidate) if c.candidate_id == 'g'))
    source_fields = {field.name: getattr(generator, field.name) for field in fields(ActionCandidate) if field.name != 'hypothesis_refs'}
    generator = ActionCandidate(**source_fields, hypothesis_refs=[hypothesis_ref(generator_card, archive_id=adapter.origin)])
    adapter.archive.append(generator)
    adapter.ledger._mutate('fixture_approved_source', {}, lambda state: state['batches']['g'].update(approved_candidate=to_jsonable(generator)))
    evidence = reproject(adapter, evidence)
    canonical = item(ref_of(evidence), pid='canonical_af2_target_aligned', kind='af2_refold', hypothesis_id='H2')
    action = request(evidence, [canonical], 'canonical:H2')
    result = apply_actions(adapter, evidence.task_context, [action], [], decision_id='canonical:H2:decision', source_hypotheses=[requester])
    response = result.responses['canonical:H2']
    expected_ref = hypothesis_ref(requester, archive_id=adapter.origin).to_dict()
    assert response['observation_requests'][0]['hypothesis_ref'] == expected_ref
    before = adapter.evaluation_candidates()
    assert before and all((c.hypothesis_refs == generator.hypothesis_refs for c in before))
    adapter.archive.append(replace(requester, description='Later requester revision'))
    saved = adapter.ledger.read()
    assert saved['scientific_request_ids']['canonical:H2']['response'] == response
    assert saved['scientific_decisions']['canonical:H2:decision']['responses']['canonical:H2'] == response
    assert saved['scientific_request_ids']['canonical:H2']['response']['observation_requests'][0]['hypothesis_ref'] == expected_ref
    assert adapter.evaluation_candidates() == before

def test_canonical_legacy_request_without_original_is_admitted(obs):
    (adapter, evidence) = obs
    canonical = item(ref_of(evidence), pid='canonical_af2_target_aligned', kind='af2_refold', hypothesis_id='unknown-history')
    response = admit(adapter, evidence, [canonical], 'canonical:legacy', 'canonical:legacy:decision')
    entry = response['observation_requests'][0]
    assert entry['role'] == 'canonical_primary_L'
    assert entry['hypothesis_id'] == 'unknown-history'
    assert 'hypothesis_ref' not in entry
    saved = adapter.ledger.read()['scientific_request_ids']['canonical:legacy']['response']
    assert saved == response

def test_explicit_source_without_its_archived_revision_is_rejected(obs):
    (adapter, evidence) = obs
    source = _card('unarchived')
    action = request(evidence, [item(ref_of(evidence), hypothesis_id=source.hypothesis_id)], 'invalid:source')
    before = adapter.ledger.read()
    with pytest.raises(ActionRejected) as error:
        apply_actions(adapter, evidence.task_context, [action], [], decision_id='invalid:source:decision', source_hypotheses=[source])
    assert error.value.code == 'observation_hypothesis_invalid'
    assert adapter.ledger.read() == before

"""Diagnostic views resolve referenced revisions without adding stored history."""
from copy import deepcopy
from dataclasses import fields, replace
import pytest
from trex.archive import Archive
from trex.candidate_hypotheses import candidate_evidence_refs, complete_hypothesis_sources, hypothesis_ref, hypothesis_revision_index
from trex.identity import archive_uuid, digest
from trex.schemas import ActionCandidate, HypothesisCard, to_jsonable
from trex.tests.fixtures.prototypes import _card
REF_FORMATS = [ActionCandidate]
FOREIGN = '22222222-2222-4222-8222-222222222222'

@pytest.fixture
def source_archive(tmp_path):
    archive = Archive(tmp_path / 'archive')
    archive.bind_target('t')
    origin = archive_uuid(archive.root, create=True)
    return (archive, origin)

def card(description='original', *, evidence=None):
    return HypothesisCard('same-H', 1, description, ['baseline'] if evidence is None else evidence)

def candidate(refs, kind=ActionCandidate):
    assert kind is ActionCandidate
    return ActionCandidate('diagnostic-action',list(refs),None,'rfd4_proteina',{'num_samples':8})

class CountedArchive:

    def __init__(self, archive):
        (self.archive, self.root, self.scans) = (archive, archive.root, 0)

    def iter_records(self, kind, **kwargs):
        self.scans += 1
        return self.archive.iter_records(kind, **kwargs)

@pytest.mark.parametrize('kind', REF_FORMATS, ids=lambda kind: kind.__name__)
def test_diagnostic_mode_completes_all_exact_ref_formats_and_keeps_default_display(source_archive, kind):
    (archive, origin) = source_archive
    (original, latest) = (card(), card('latest', evidence=['later-source']))
    archive.append(original)
    archive.append(latest)
    action = candidate([hypothesis_ref(original, archive_id=origin)], kind)
    (source_before, action_before) = (deepcopy(to_jsonable(original)), deepcopy(to_jsonable(action)))
    counted = CountedArchive(archive)
    completed = complete_hypothesis_sources([latest], [action], counted)
    assert completed == [original, latest] and counted.scans == 1
    assert {row.hypothesis_id: row for row in completed}[latest.hypothesis_id] == latest
    assert hypothesis_revision_index(completed)['same-H', digest(source_before)] == original
    assert complete_hypothesis_sources([latest], [action], archive) == [original, latest]
    assert to_jsonable(original) == source_before and to_jsonable(action) == action_before

def test_only_distinct_referenced_revisions_are_supplemented_not_the_previous_revision(source_archive):
    (archive, origin) = source_archive
    (original, unreferenced, referenced, latest) = (card(name) for name in ('A', 'B', 'C', 'D'))
    for row in (original, unreferenced, referenced, latest):
        archive.append(row)
    (a, c) = (hypothesis_ref(row, archive_id=origin) for row in (original, referenced))
    actions = [candidate([c, a, a]), replace(candidate([a]), candidate_id='second-action')]
    completed = complete_hypothesis_sources([latest], actions, archive)
    assert completed == [original, referenced, latest]
    assert unreferenced not in completed
    assert len({digest(to_jsonable(row)) for row in completed}) == 3
    assert {row.hypothesis_id: row for row in completed}['same-H'] == latest

def test_many_candidates_sharing_one_revision_use_one_bulk_archive_lookup(source_archive):
    (archive, origin) = source_archive
    (original, latest) = (card(), card('latest'))
    archive.append(original)
    archive.append(latest)
    action = candidate([hypothesis_ref(original, archive_id=origin)])
    actions = (replace(action, candidate_id=f'action-{i}') for i in range(1000))
    counted = CountedArchive(archive)
    assert complete_hypothesis_sources([latest], actions, counted) == [original, latest]
    assert counted.scans == 1



def test_already_supplied_exact_source_needs_no_archive_lookup(source_archive):
    (archive, origin) = source_archive
    original = card()
    action = candidate([hypothesis_ref(original, archive_id=origin)])
    counted = CountedArchive(archive)
    assert complete_hypothesis_sources([original], [action], counted) == [original]
    assert counted.scans == 0

def test_missing_revision_never_borrows_a_newer_same_id_row(source_archive):
    (archive, origin) = source_archive
    (original, latest) = (card(), card('latest'))
    archive.append(latest)
    action = candidate([hypothesis_ref(original, archive_id=origin)])
    completed = complete_hypothesis_sources([latest], [action], archive)
    assert completed == [latest]
    assert candidate_evidence_refs(action, hypothesis_revision_index(completed), archive_id=origin) == []

def test_foreign_exact_source_is_not_loaded_from_equal_local_content(source_archive):
    (archive, _) = source_archive
    original = card()
    archive.append(original)
    action = candidate([hypothesis_ref(original, archive_id=FOREIGN)])
    counted = CountedArchive(archive)
    assert complete_hypothesis_sources([], [action], counted) == []
    assert counted.scans == 0

@pytest.mark.parametrize('kind', [ActionCandidate], ids=lambda kind: kind.__name__)
def test_sourcefree_candidates_require_no_archive_or_namespace(kind):

    class NoArchive:

        @property
        def root(self):
            raise AssertionError('No exact source requires no namespace')

        def iter_records(self, *args, **kwargs):
            raise AssertionError('No exact source requires no source scan')
    latest = card('provided latest')
    action = candidate([], kind)
    assert complete_hypothesis_sources([latest], [action], NoArchive()) == [latest]

def test_supplement_is_read_only_and_private_without_copying_or_pruning_archive_rows(source_archive):
    (archive, origin) = source_archive
    (original, latest) = (card(), card('latest', evidence=['later']))
    archive.append(original)
    archive.append(latest)
    path = archive.root / 'hypothesis_cards.jsonl'
    before = path.read_bytes()
    original_hash = hypothesis_ref(original, archive_id=origin).row_sha256
    action = candidate([hypothesis_ref(original, archive_id=origin)])
    completed = complete_hypothesis_sources([latest], [action], archive)
    assert candidate_evidence_refs(action, hypothesis_revision_index(completed), archive_id=origin) == ['baseline']
    completed[0].evidence_refs.append('private-view-only')
    stored = next((row for row in archive.iter_records(HypothesisCard) if row.description == 'original'))
    assert hypothesis_ref(stored, archive_id=origin).row_sha256 == original_hash
    assert path.read_bytes() == before
    assert latest.evidence_refs == ['later']

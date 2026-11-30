"""Optional geometry diagnostics never replace parent quality/input authority."""
import json
from pathlib import Path

import pytest

from trex.identity import digest
from trex.af2_observation import file_sha256
from trex.proton import cache, registry
from trex.tests.fixtures.proton_auto_admission import (
    PH_P1, STRICT, add_design, build, complete_L, review,
)


@pytest.mark.parametrize('payload', ['{', '[]', '{"review": []}',
    '{"subject_sha256": []}', '{"schema": []}', '{"status": []}',
    '{"rule_profile": [1]}', '{"target_geometry": [1]}'])
def test_malformed_geometry_is_typed_unknown_evidence(tmp_path, payload):
    directory = tmp_path / 'proton_registry/geometry_reviews'
    directory.mkdir(parents=True)
    (directory / 'partial.json').write_text(payload)
    evidence = registry.geometry_status(tmp_path, subject_sha256s=[digest('subject')],
                                       target_profile_sha256=digest('target'))
    assert evidence['status'] == 'review_required'
    assert evidence['reviews'][0]['status'] == 'invalid_review'
    assert evidence['reviews'][0]['error_type'] in {'JSONDecodeError', 'ValueError'}


def test_unreadable_geometry_is_typed_unknown_evidence(tmp_path, monkeypatch):
    directory = tmp_path / 'proton_registry/geometry_reviews'
    directory.mkdir(parents=True)
    path = directory / 'unreadable.json'
    path.write_text('{}')
    original = cache.json_file
    def read(candidate):
        if candidate == path:
            raise PermissionError(str(path))
        return original(candidate)
    monkeypatch.setattr(cache, 'json_file', read)
    evidence = registry.geometry_status(tmp_path, subject_sha256s=[digest('subject')],
                                       target_profile_sha256=digest('target'))
    assert evidence['status'] == 'review_required'
    assert evidence['reviews'][0]['error_type'] == 'PermissionError'


@pytest.mark.parametrize('damage', ['disappeared', 'changed'])
def test_geometry_receipt_race_stays_unknown(tmp_path, monkeypatch, damage):
    directory = tmp_path / 'proton_registry/geometry_reviews'
    directory.mkdir(parents=True)
    receipt = directory / 'review.json'
    backing = tmp_path / 'evidence.txt'
    backing.write_text('reviewed')
    payload = {'schema': 'trex.full-target-geometry-review.v1',
               'subject_sha256': digest('subject'), 'target_profile_sha256': digest('target'),
               'status': 'clear', 'review': {'reviewer': 'fixture', 'rationale': 'reviewed',
                                            'files': {str(backing): file_sha256(backing)}}}
    receipt.write_text(json.dumps(payload))
    original = cache.sha256
    def hash_receipt(candidate):
        if candidate == receipt:
            if damage == 'disappeared':
                receipt.unlink()
            else:
                receipt.write_text(json.dumps({**payload, 'status': 'blocked'}))
        return original(candidate)
    monkeypatch.setattr(cache, 'sha256', hash_receipt)
    evidence = registry.geometry_status(tmp_path, subject_sha256s=[digest('subject')],
                                       target_profile_sha256=digest('target'))
    assert evidence['status'] == 'review_required'
    assert evidence['reviews'][0]['status'] == 'invalid_review'
    assert evidence['reviews'][0]['error_type'] in {'FileNotFoundError', 'ValueError'}


def test_diagnostic_error_does_not_bypass_quality_or_frozen_input(tmp_path, monkeypatch):
    controller, target, binder = build(tmp_path, monkeypatch)
    controller.config['campaign'] = {'geometry_review': {'enabled': True}}
    add_design(controller, target, binder, tmp_path, 'd0')
    _, good = complete_L(controller, tmp_path, STRICT, 'd0')
    add_design(controller, target, binder, tmp_path, 'd1')
    complete_L(controller, tmp_path, PH_P1, 'd1')
    review(controller, tmp_path, good['frozen_input']['file_sha256'], 'clear')
    directory = controller.archive.root / 'proton_registry/geometry_reviews'
    (directory / 'unrelated-partial.json').write_text('{')
    entries = {e['local_ref']['local_id']: e for e in
               registry.admit_campaign_parents(controller)['entries']}
    assert entries['row_d0']['status'] == 'admissible'
    assert entries['row_d1']['status'] == 'ineligible'
    assert entries['row_d0']['geometry']['status'] == 'review_required'
    parent = registry.load_parent(controller, entries['row_d0']['registration_id'])
    Path(parent['frozen_parent']['path']).write_text('changed input')
    with pytest.raises(ValueError, match='Frozen parent bytes changed'):
        registry.load_parent(controller, entries['row_d0']['registration_id'])

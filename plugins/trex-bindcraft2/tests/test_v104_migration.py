"""Native v1.0.4 boundaries retain Simple's adaptive interface."""
import json
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest
from test_plugin import case, candidate, emit  # noqa: F401
from trex_bindcraft2 import BACKEND_REVISION, __version__, adapter, worker
from trex_bindcraft2.parser import build_ledger, parse_output

V104 = 'd502f19a187a1bc8c05e833ca9cbab7bc1934fe7'
UUID = 'GPU-00112233-4455-6677-8899-aabbccddeeff'


def test_reviewed_native_revision_and_plugin_version():
    assert BACKEND_REVISION == V104
    assert __version__ == '0.3.0'


@pytest.mark.parametrize('status', [' M bindcraft/design.py\n', '?? local_note.txt\n'])
@pytest.mark.parametrize('boundary', ['adapter', 'worker'])
def test_full_native_dirty_stamp_rejected_before_import(tmp_path, monkeypatch, status, boundary):
    calls = []
    def output(argv, **kwargs):
        calls.append(argv)
        return V104 if argv[-2:] == ['rev-parse', 'HEAD'] else status
    monkeypatch.setattr(adapter.subprocess, 'check_output', output)
    if boundary == 'adapter':
        monkeypatch.setattr(adapter, 'runtime_paths', lambda: (tmp_path, Path(sys.executable), tmp_path))
        monkeypatch.setattr(adapter, 'BACKEND_REVISION', V104)
        with pytest.raises(ValueError, match='modif|dirty|source|clean'):
            adapter.check_runtime()
    else:
        path = tmp_path / 'launch.json'
        path.write_text(json.dumps({'backend_repo': str(tmp_path), 'backend_revision': V104}))
        monkeypatch.setattr(sys, 'argv', ['worker', str(path)])
        with pytest.raises(ValueError, match='Backend source changed'):
            worker.main()
    assert calls[-1][-2:] == ['status', '--porcelain']


def _stage1(out, logged, archive, corrupt=False, intermediate=True):
    design = 'design_l30_1234'
    folder = out / '1_Trajectories'
    folder.mkdir()
    if logged:
        (folder / '!_Trajectories.csv').write_text(
            'trajectory,design,length,hash,terminated\n' + f'1,{design},30,1234,harden\n')
    # v1.0.4 claims by directory creation; the state file has no attempted list.
    (out / '.campaign_state.json').write_text(json.dumps({'trajectories': 1, 'accepted': 0}))
    if archive:
        path = folder / f'{design}.zip'
        if corrupt:
            path.write_bytes(b'incomplete zip')
        else:
            with zipfile.ZipFile(path, 'w') as handle:
                suffix = f'{design}_forced_targeting_target.pdb' if intermediate else 'other.txt'
                handle.writestr(f'{design}/{suffix}', 'native stage 1')
    else:
        path = folder / design
        path.mkdir()
        if intermediate:
            (path / f'{design}_forced_targeting_target.pdb').write_text('native stage 1')
    return design


@pytest.mark.parametrize('archive', [False, True])
def test_unfinished_claim_without_legacy_attempted_state(case, archive):
    launch, context = case
    out = adapter.build_command(launch).output_dir
    design = _stage1(out, False, archive)
    assert parse_output(out, context) == []
    entry, = build_ledger(out)['entries']
    assert entry['design'] == design and entry['native_outcome'] == 'unfinished'
    assert entry['is_final'] is False and entry['eligibility'] == 'not_eligible'
    assert entry['claimed_in_native_state'] is True
    assert entry['trajectory_archived'] is archive
    assert entry['forced_targeting_intermediate_present'] is True
    assert entry['provenance'][0]['path'] == f'1_Trajectories/{design}' + ('.zip' if archive else '')


@pytest.mark.parametrize('logged', [False, True])
@pytest.mark.parametrize('intermediate', [False, True, None])
def test_zip_attempts_preserve_unknown_corrupt_evidence_without_extraction(case, logged, intermediate):
    launch, context = case
    out = adapter.build_command(launch).output_dir
    design = _stage1(out, logged, True, corrupt=intermediate is None, intermediate=intermediate)
    assert parse_output(out, context) == []
    entry, = build_ledger(out)['entries']
    assert entry['design'] == design
    assert entry['native_outcome'] == ('terminated:harden' if logged else 'unfinished')
    assert entry['forced_targeting_intermediate_present'] is intermediate
    assert entry['trajectory_archived'] is True and entry['is_final'] is False
    assert not (out / '1_Trajectories' / design).exists()


@pytest.mark.parametrize('forced', [None, 0])
def test_adaptive_omission_and_explicit_false_remain_supported(case, monkeypatch, forced):
    launch, _ = case
    monkeypatch.setenv('TREX_OFFICIAL_BINDER_DEFAULTS', '1')
    monkeypatch.setenv('TREX_BINDCRAFT2_SETTINGS_MODE', 'adaptive')
    changes = {} if forced is None else {'forced_targeting': forced}
    out = adapter.build_command(replace(launch, candidate=candidate(changes))).output_dir
    settings = json.loads((out / 'settings.json').read_text())
    manifest = json.loads((out / adapter.MANIFEST).read_text())
    assert settings.get('forced_targeting', False) is False
    assert ('forced_targeting' in settings) is (forced is not None)
    assert manifest['settings_mode'] == 'adaptive'
    assert 'archive_trajectories' not in settings


def test_eight_adaptive_weights_and_resolved_provenance_survive_upgrade(case, monkeypatch):
    launch, context = case
    monkeypatch.setenv('TREX_OFFICIAL_BINDER_DEFAULTS', '1')
    monkeypatch.setenv('TREX_BINDCRAFT2_SETTINGS_MODE', 'adaptive')
    weights = {'weights_interface_pae': .2, 'weights_interface_contacts': 2.,
               'weights_iptm_loss': .1, 'weights_plddt_loss': .2,
               'weights_binder_pae': .8, 'weights_binder_contacts': 2.,
               'weights_compactness': 1., 'weights_binder_helicity': -.5}
    changes = {**weights, 'sequence_candidates': 128, 'design_recycles': 16, 'forced_targeting': 0}
    out = adapter.build_command(replace(launch, candidate=candidate(changes))).output_dir
    settings = json.loads((out / 'settings.json').read_text())
    assert {k for k in adapter.PARAMETERS if k.startswith('weights_')} == set(weights)
    assert all(settings[k] == v for k, v in changes.items())
    assert settings['forced_targeting'] is False
    resolved = {**changes, 'forced_targeting': False, 'autotune': True, 'desperation': True}
    (out / 'campaign_metadata.json').write_text(json.dumps({'settings': resolved}))
    emit(out, outcome='passed')
    record, = parse_output(out, context)
    assert record.bins['bindcraft2_wt_target_restoration'] == 'verified'
    ledger = build_ledger(out)
    assert ledger['launch']['explicit_action_overrides'] == changes
    assert ledger['launch']['resolved_design_settings'] == resolved

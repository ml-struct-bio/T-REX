"""Tests for the best-N-by-score wet-lab export.

The export is intentionally DIFFERENT from select_production_panel: it ranks
strict successes by score and keeps structural near-duplicates (you may want
several variants of a strong basin), whereas the panel deduplicates to one per
structure bin. These tests lock in: (1) hard gates (strict + exit ok + a real
PDB on disk), (2) score-descending order, (3) structural duplicates are KEPT,
(4) PDBs are physically copied with a stable manifest.
"""
from __future__ import annotations
from trex.schemas import ActionCandidate
import csv
import hashlib
from dataclasses import replace
import json
from pathlib import Path
import pytest
from trex.archive import Archive
from trex.export_best_n import BEST_N_MANIFEST_SCHEMA, BEST_N_OUTPUT_SCHEMA, export_best_n, main as export_main
from trex.panel import production_quality
from trex.schemas import ResultRecord

@pytest.fixture
def native_af2_profile(monkeypatch):
    """These library export inputs are final native-AF2 scores, not canonical observations."""
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'native_af2')


from trex.tests.fixtures.export_best_n import (  # noqa: F401
    _rec,
    CAMPAIGN_PROFILE,
    _scored,
    _mk_pdb,
    AA3,
    _complex_pdb,
)


def _append(archive, rows):
    for row in rows:
        archive.append(row)

@pytest.mark.usefixtures('structural_campaign_profile')
def test_export_ranks_by_score_and_copies_pdbs(tmp_path):
    arch = Archive(tmp_path / 'arch')
    (pa, pb, pc) = (_mk_pdb(tmp_path / f'{n}.pdb') for n in ('a', 'b', 'c'))
    _append(arch, _scored('a', pa, plddt=96.0, ipae=0.1, rmsd=0.6))
    _append(arch, _scored('b', pb, plddt=93.0, ipae=0.18, rmsd=1.0))
    _append(arch, _scored('c', pc, plddt=90.5, ipae=0.224, rmsd=1.45))
    out = tmp_path / 'panel'
    diag = export_best_n(arch, target_id='02_PDL1', n=100, out_dir=out, copy_pdbs=True, annotate_dedup=False)
    man = json.loads((out / 'manifest.json').read_text())
    assert man['schema'] == BEST_N_MANIFEST_SCHEMA
    assert man['diagnostics']['settings']['su_tm_score'] == 0.6
    assert [d['result_id'] for d in man['designs']] == ['a', 'b', 'c']
    qs = [d['production_quality'] for d in man['designs']]
    assert qs == sorted(qs, reverse=True)
    assert diag['n_pdbs_copied'] == 3
    copied = sorted((p.name for p in (out / 'pdbs').glob('*.pdb')))
    # The exported strict rows are canonical L rows: the copy name carries the row's family and the
    # manifest its generating family.
    assert copied == ['rank001_structure_refilter_a.pdb', 'rank002_structure_refilter_b.pdb', 'rank003_structure_refilter_c.pdb']
    assert {d['generating_family'] for d in man['designs']} == {'complexa_beam'}
    with (out / 'manifest.csv').open() as fh:
        header = next(csv.reader(fh))
    for axis in ('pLDDT', 'iPAE', 'binder_scRMSD', 'production_quality'):
        assert axis in header

@pytest.mark.usefixtures("structural_campaign_profile")
@pytest.mark.parametrize("state, seed", [
    ("verified", 0), ("verified", 17), ("missing", 0), ("tampered", 0),
    ("invalid_json", 0), ("unverified", 0), ("invalid_fields", 0),
])
def test_export_scoring_input_is_read_from_verified_af2_report(tmp_path, state, seed):
    archive = Archive(tmp_path / "archive")
    pdb = _mk_pdb(tmp_path / "binder.pdb")
    row = _rec("scored", pdb, canonical=CAMPAIGN_PROFILE)
    input_hash = hashlib.sha256(pdb.read_bytes()).hexdigest()
    report = tmp_path / "af2_refilter_result.json"
    identity = {"input_sha256": input_hash, "seed": seed}
    if state == "invalid_fields":
        identity = {"input_sha256": "invalid", "seed": False}
    report_bytes = (b"{" if state == "invalid_json"
                    else json.dumps({"execution_input": identity}).encode())
    if state != "missing":
        report.write_bytes(report_bytes)
    if state == "tampered":
        report.write_text(json.dumps({"execution_input": {"input_sha256": "f" * 64, "seed": 9}}))
    status = "missing_or_mismatched" if state == "unverified" else "verified"
    archive.append(replace(
        row,
        bins={**row.bins, "scoring_protocol_status": status,
              "scoring_input_sha256": "d" * 64, "scoring_seed": "99"},
        artifacts={**row.artifacts, "af2_report_path": str(report),
                   "af2_report_sha256": hashlib.sha256(report_bytes).hexdigest()},
    ))

    out = tmp_path / "export"
    export_best_n(archive, target_id=row.target_id, out_dir=out, copy_pdbs=False, annotate_dedup=False)
    [json_row] = json.loads((out / "manifest.json").read_text())["designs"]
    with (out / "manifest.csv").open() as stream:
        [csv_row] = csv.DictReader(stream)
    expected = (input_hash, str(seed)) if state == "verified" else ("unknown", "unknown")
    for exported in (json_row, csv_row):
        assert exported["result_id"] == row.result_id
        assert (exported["scoring_input_sha256"], exported["scoring_seed"]) == expected
        assert exported["scoring_protocol_status"] == status


@pytest.mark.usefixtures('structural_campaign_profile')
def test_export_hard_gates(tmp_path):
    arch = Archive(tmp_path / 'arch')
    good = _mk_pdb(tmp_path / 'good.pdb')
    _append(arch, _scored('strict_ok', good))
    _append(arch, _scored('not_strict', good, plddt=80.0, ipae=0.4, rmsd=3.0))
    _append(arch, _scored('bad_exit', good, ok=False))
    _append(arch, _scored('no_pdb', None))
    directory_named_pdb = tmp_path / 'directory.pdb'
    directory_named_pdb.mkdir()
    _append(arch, _scored('directory_pdb', directory_named_pdb))
    _append(arch, _scored('missing_pdb', tmp_path / 'does_not_exist.pdb'))
    diag = export_best_n(arch, target_id='02_PDL1', n=100, out_dir=tmp_path / 'panel', copy_pdbs=True, annotate_dedup=False)
    man = json.loads((tmp_path / 'panel' / 'manifest.json').read_text())
    assert [d['result_id'] for d in man['designs']] == ['strict_ok']
    assert diag['n_strict_with_structure'] == 1

def _one_cluster_foldseek(tmp_path):
    """Fake Foldseek easy-cluster that puts every input structure in one cluster."""
    fake = tmp_path / 'foldseek'
    fake.write_text('#!/bin/bash\nrep=""\nfor f in "$2"/*.pdb; do n=$(basename "$f" .pdb); [ -z "$rep" ] && rep="$n"; printf "%s\\t%s\\n" "$rep" "$n"; done > "$3_cluster.tsv"\n')
    fake.chmod(493)
    return str(fake)

@pytest.mark.usefixtures('structural_campaign_profile')
def test_export_keeps_structural_duplicates(tmp_path):
    """Unlike the diversity panel, best-N keeps same-structure-bin duplicates."""
    arch = Archive(tmp_path / 'arch')
    (p1, p2) = (_mk_pdb(tmp_path / '1.pdb'), _mk_pdb(tmp_path / '2.pdb'))
    _append(arch, _scored('dup1', p1, fam='complexa_mcts', plddt=96.0, ipae=0.1, rmsd=0.6, fs='FS_x'))
    _append(arch, _scored('dup2', p2, fam='complexa_mcts', plddt=95.0, ipae=0.11, rmsd=0.7, fs='FS_y'))
    diag = export_best_n(arch, target_id='02_PDL1', n=100, out_dir=tmp_path / 'panel', copy_pdbs=True, foldseek_binary=_one_cluster_foldseek(tmp_path), mmseqs_binary=str(tmp_path / 'no_mmseqs'))
    man = json.loads((tmp_path / 'panel' / 'manifest.json').read_text())
    assert [d['result_id'] for d in man['designs']] == ['dup1', 'dup2']
    assert diag['n_exported'] == 2 and diag['foldseek_su_status'] == 'ok'
    assert diag['distinct_structure_bins'] == 1
    assert {d['structure_bin'] for d in man['designs']} == {'foldseek:dup1'}

@pytest.mark.usefixtures('structural_campaign_profile')
def test_structure_bins_are_unknown_without_an_ok_foldseek_pass(tmp_path):
    """Archived/fallback bins never count as distinct structures (dedup off or Foldseek failed)."""
    arch = Archive(tmp_path / 'arch')
    for rid in ('u1', 'u2'):
        _append(arch, _scored(rid, _mk_pdb(tmp_path / f'{rid}.pdb'), fam='complexa_mcts', fs=f'FS_{rid}'))
    for (out, kwargs) in (('off', {'annotate_dedup': False}), ('missing', {'foldseek_binary': str(tmp_path / 'no_foldseek'), 'mmseqs_binary': str(tmp_path / 'no_mmseqs')})):
        diag = export_best_n(arch, target_id='02_PDL1', out_dir=tmp_path / out, copy_pdbs=False, **kwargs)
        designs = json.loads((tmp_path / out / 'manifest.json').read_text())['designs']
        assert diag['distinct_structure_bins'] is None and diag['n_exported'] == 2
        assert {d['structure_bin'] for d in designs} == {''}

@pytest.mark.usefixtures('structural_campaign_profile')
def test_export_respects_n_cap(tmp_path):
    arch = Archive(tmp_path / 'arch')
    for i in range(5):
        _append(arch, _scored(f'r{i}', _mk_pdb(tmp_path / f'r{i}.pdb'), plddt=96.0 - i, ipae=0.1 + 0.01 * i, rmsd=0.6))
    diag = export_best_n(arch, target_id='02_PDL1', n=3, out_dir=tmp_path / 'panel', copy_pdbs=False, annotate_dedup=False)
    assert diag['n_exported'] == 3
    man = json.loads((tmp_path / 'panel' / 'manifest.json').read_text())
    assert [d['result_id'] for d in man['designs']] == ['r0', 'r1', 'r2']

@pytest.mark.parametrize(('argument', 'value'), (('n', 0), ('su_tm_score', 0.0), ('sequence_identity', 1.1)))
def test_export_rejects_invalid_settings(tmp_path, argument, value):
    archive = Archive(tmp_path / 'archive')
    settings = {argument: value}
    with pytest.raises(ValueError):
        export_best_n(archive, target_id='02_PDL1', out_dir=tmp_path / 'panel', annotate_dedup=False, **settings)

def test_export_cli_rejects_missing_archive_without_creating_it(tmp_path, capsys):
    missing = tmp_path / 'missing'
    return_code = export_main(['--archive-root', str(missing), '--target-id', '02_PDL1'])
    assert return_code == 2
    assert 'not a directory' in capsys.readouterr().err
    assert not missing.exists()

def test_export_cli_output_is_versioned_and_points_to_manifest(tmp_path, capsys):
    archive_root = tmp_path / 'archive'
    Archive(archive_root)
    out_dir = tmp_path / 'export'
    arguments = ['--archive-root', str(archive_root), '--target-id', '02_PDL1', '--n', '2', '--out-dir', str(out_dir), '--no-copy', '--no-dedup']
    return_code = export_main(arguments)
    assert return_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['schema'] == BEST_N_OUTPUT_SCHEMA
    assert payload['manifest_json'] == str(out_dir / 'manifest.json')
    manifest = json.loads((out_dir / 'manifest.json').read_text())
    assert manifest['schema'] == BEST_N_MANIFEST_SCHEMA
    assert payload['manifest_csv'] == str(out_dir / 'manifest.csv')
    assert (out_dir / 'manifest.csv').read_text().startswith('rank,result_id,')
    assert export_main(arguments) == 2
    assert 'output directory is not empty' in capsys.readouterr().err
    assert export_main([*arguments, '--overwrite']) == 0
    replacement = json.loads(capsys.readouterr().out)
    assert replacement['diagnostics']['settings']['overwrite'] is True
    assert (out_dir / 'manifest.csv').is_file()
    assert (out_dir / 'manifest.json').is_file()

def test_export_overwrite_never_removes_unrecognized_files(tmp_path):
    archive = Archive(tmp_path / 'archive')
    out_dir = tmp_path / 'export'
    out_dir.mkdir()
    note = out_dir / 'notes.txt'
    note.write_text('keep me')
    with pytest.raises(ValueError, match='unrecognized entries'):
        export_best_n(archive, target_id='02_PDL1', out_dir=out_dir, copy_pdbs=False, annotate_dedup=False, overwrite=True)
    assert note.read_text() == 'keep me'

@pytest.mark.usefixtures('structural_campaign_profile')
def test_failed_overwrite_preserves_the_previous_complete_export(tmp_path, monkeypatch):
    archive = Archive(tmp_path / 'archive')
    structure = _mk_pdb(tmp_path / 'binder.pdb')
    _append(archive, _scored('binder', structure))
    out_dir = tmp_path / 'export'
    export_best_n(archive, target_id='02_PDL1', out_dir=out_dir, copy_pdbs=False, annotate_dedup=False)
    original_manifest = (out_dir / 'manifest.json').read_bytes()

    def fail_copy(*_args, **_kwargs):
        raise OSError('simulated copy failure')
    monkeypatch.setattr('trex.export_best_n.shutil.copy2', fail_copy)
    with pytest.raises(OSError, match='simulated copy failure'):
        export_best_n(archive, target_id='02_PDL1', out_dir=out_dir, annotate_dedup=False, overwrite=True)
    assert (out_dir / 'manifest.json').read_bytes() == original_manifest
    assert not list(tmp_path.glob('.export.tmp-*'))
    assert not list(tmp_path.glob('.export.previous-*'))
def _canonical_run(tmp_path, *, tm=0.5, iptm=None):
    """An canonical_af2_binder_aligned archive: run TM/target chains recorded, a native generator row whose
    metrics look strict, and two canonical L rows evaluating its design."""
    import hashlib
    from trex.identity import molecule_key
    from trex.output_identity import resolve_output_chains
    from trex.schemas import ActionCandidate
    root = tmp_path / 'run' / 'archive'
    arch = Archive(root)
    target = _complex_pdb(tmp_path / 'target.pdb', {'A': 'GSALW'})
    constraint = tmp_path / 'constraint.json'
    constraint.write_text(json.dumps({'chain_ids': ['A']}))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (root / 'run_provenance.json').write_text(json.dumps({'controller': {'foldseek_su_tm_score': tm}, 'target': {'pdb_path': str(target), 'pdb_sha256': sha(target), 'config_path': str(constraint), 'config_sha256': sha(constraint)}}))
    from trex.evaluation_policy import ResolvedEvaluationPolicy, legacy_baseline, record_binding
    selected = ResolvedEvaluationPolicy('canonical_af2_binder_aligned', legacy_baseline())
    (root / 'tranche_controller_config.json').write_text(json.dumps({'observation_profile': 'canonical_af2_binder_aligned', 'resolved_evaluation_policy': selected.document(), 'target_profile': {'target_chains': ['A']}}))
    design = _complex_pdb(tmp_path / 'design.pdb', {'A': 'GSALW', 'B': 'MKEIVD'})
    arch.append(ActionCandidate(candidate_id='cand_g', parent_result_id=None, method_family='complexa_beam', config_delta={}, hypothesis_refs=[]))
    strict = {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}
    arch.append(ResultRecord(result_id='gen', parent_ids=['cand_g'], target_id='02_PDL1', method_family='complexa_beam',  metrics=dict(strict),   gpu_h=0.1, exit_status='ok', bins=record_binding(selected), artifacts={'pdb_path': str(design)}))
    for (rid, recorded, quality) in (('L_ok', 'MKEIVD', 96.0), ('L_bad', 'MKEIVF', 95.5)):
        prediction = _complex_pdb(tmp_path / f'{rid}.pdb', {'A': 'GSALW', 'B': 'MKEIVD'})
        mapping = resolve_output_chains(prediction, target, ['A'])
        arch.append(ResultRecord(result_id=rid, parent_ids=[f'tranche_L_{rid}', 'gen'], target_id='02_PDL1', method_family='structure_refilter',  metrics={**strict, 'pLDDT': quality, **({'iptm': iptm} if iptm is not None else {})},   gpu_h=0.01, exit_status='ok', bins={**record_binding(selected), 'observation_profile': 'canonical_af2_binder_aligned', 'evaluation_status': 'complete', 'canonical_evaluation_class': 'strict', 'canonical_primary': 'true', 'refilter_role': 'canonical_score_conversion', 'refilter_source': 'gen', 'molecule_key': molecule_key(recorded)}, artifacts={'pdb_path': str(prediction), 'output_chain_map': json.dumps(mapping, sort_keys=True)}))
    return (arch, root)

def test_best_n_is_order_ready_under_the_run_settings(tmp_path, monkeypatch):
    """Canonical-SU eligibility under the run's profile, run TM, verified sequences, generating family."""
    from trex.identity import molecule_key
    monkeypatch.delenv('TREX_CANONICAL_OBSERVATION_PROFILE', raising=False)
    (arch, root) = _canonical_run(tmp_path)
    diag = export_best_n(arch, target_id='02_PDL1', out_dir=tmp_path / 'out', copy_pdbs=False, annotate_dedup=False)
    designs = {d['result_id']: d for d in json.loads((tmp_path / 'out' / 'manifest.json').read_text())['designs']}
    assert set(designs) == {'L_ok', 'L_bad'}
    settings = diag['settings']
    assert settings['su_tm_score'] == 0.5 and settings['su_tm_score_source'] == 'run_provenance'
    assert settings['observation_profile'] == 'canonical_af2_binder_aligned' and settings['fallback_binder_chain'] == 'B'
    assert settings['eligibility'] == 'trex.evidence.attribution.is_canonical_su_record'
    (ok, bad) = (designs['L_ok'], designs['L_bad'])
    assert (ok['binder_sequence'], ok['molecule_key'], ok['sequence_status']) == ('MKEIVD', molecule_key('MKEIVD'), 'verified')
    assert (bad['binder_sequence'], bad['sequence_status']) == ('', 'molecule_key_mismatch')
    assert (ok['binder_chain'], ok['target_chains']) == ('B', 'A')
    assert ok['generating_family'] == bad['generating_family'] == 'complexa_beam'
    assert ok['method_family'] == 'structure_refilter' and diag['family_counts'] == {'complexa_beam': 2}
    assert diag['sequence_status_counts'] == {'verified': 1, 'molecule_key_mismatch': 1}
    explicit = export_best_n(arch, target_id='02_PDL1', out_dir=tmp_path / 'explicit', copy_pdbs=False, annotate_dedup=False, su_tm_score=0.8)
    assert explicit['settings']['su_tm_score'] == 0.8 and explicit['settings']['su_tm_score_source'] == 'explicit'


def test_best_n_reports_the_canonical_af2_iptm(tmp_path, monkeypatch):
    """Canonical AF2 rows carry ipTM as ``iptm``; the manifest reports it in its own column."""
    monkeypatch.delenv('TREX_CANONICAL_OBSERVATION_PROFILE', raising=False)
    (arch, _) = _canonical_run(tmp_path, iptm=0.86)
    export_best_n(arch, target_id='02_PDL1', out_dir=tmp_path / 'out', copy_pdbs=False, annotate_dedup=False)
    designs = json.loads((tmp_path / 'out' / 'manifest.json').read_text())['designs']
    assert designs and all(d.get('iptm') == 0.86 and d.get('ipTM') is None for d in designs)
    with open(tmp_path / 'out' / 'manifest.csv', newline='') as handle:
        assert {row['iptm'] for row in csv.DictReader(handle)} == {'0.86'}

def test_cli_default_output_is_beside_the_archive(tmp_path, capsys):
    """The default best-N directory never lies inside the archive."""
    (arch, root) = _canonical_run(tmp_path)
    assert export_main(['--archive-root', str(root), '--target-id', '02_PDL1', '--n', '5', '--no-copy', '--no-dedup']) == 0
    out_dir = Path(json.loads(capsys.readouterr().out)['out_dir'])
    assert out_dir == root.parent / 'archive_best5_export' and (out_dir / 'manifest.json').is_file()
    assert root not in out_dir.parents and (not list(root.glob('*best*')))

def test_final_panel_uses_canonical_su_and_the_run_tm(tmp_path, monkeypatch):
    """finalize_panel's strict pool is the canonical-SU rule; its SU TM is the run's."""
    from trex.finalize_panel import finalize_panel
    monkeypatch.delenv('TREX_CANONICAL_OBSERVATION_PROFILE', raising=False)
    (arch, _) = _canonical_run(tmp_path, tm=0.55)
    (_, diagnostics) = finalize_panel(arch, target_id='02_PDL1', run_dedup=False)
    assert diagnostics['n_strict'] == 2
    assert diagnostics['settings']['su_tm_score'] == 0.55
    assert diagnostics['settings']['su_tm_score_source'] == 'run_provenance'
    assert diagnostics['settings']['fallback_binder_chain'] == 'B'


def test_export_and_panel_resolve_the_profile_from_the_archive_not_the_shell(tmp_path, monkeypatch):
    """An archive that records no observation profile resolves it as final_su does (the env-unset
    default), never from a conflicting TREX_CANONICAL_OBSERVATION_PROFILE in the shell."""
    import os
    from trex.final_su import _observation_profile, archive_observation_profile
    from trex.finalize_panel import finalize_panel
    monkeypatch.delenv('TREX_CAMPAIGN_GOAL_PROFILE', raising=False)
    (arch, root) = _canonical_run(tmp_path)
    (root / 'tranche_controller_config.json').unlink()
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'canonical_af2_target_aligned')
    assert archive_observation_profile(root) == _observation_profile(root.parent)
    assert archive_observation_profile(root)[0] == 'canonical_af2_structural_target_aligned'
    diag = export_best_n(arch, target_id='02_PDL1', out_dir=tmp_path / 'out', copy_pdbs=False, annotate_dedup=False)
    assert diag['settings']['observation_profile'] == 'canonical_af2_structural_target_aligned' and diag['n_strict_with_structure'] == 2
    (_, diagnostics) = finalize_panel(arch, target_id='02_PDL1', run_dedup=False)
    assert diagnostics['settings']['observation_profile'] == 'canonical_af2_structural_target_aligned' and diagnostics['n_strict'] == 2
    assert os.environ['TREX_CANONICAL_OBSERVATION_PROFILE'] == 'canonical_af2_target_aligned'


@pytest.mark.native_library
@pytest.mark.usefixtures('structural_campaign_profile')
def test_export_and_panel_follow_the_recorded_profile_over_a_conflicting_shell(tmp_path):
    """An archive that records native_af2 (as the analysis demo does) is exported and paneled under
    it; the shell's conflicting canonical profile, which counts none of its rows, is ignored."""
    import os
    from trex.evidence.attribution import is_canonical_su_record
    from trex.finalize_panel import finalize_panel
    root = tmp_path / 'run' / 'archive'
    arch = Archive(root)
    _append(arch, [_rec(rid, _mk_pdb(tmp_path / f'{rid}.pdb')) for rid in ('a', 'b')])
    (root / 'tranche_controller_config.json').write_text(json.dumps({'observation_profile': 'native_af2'}))
    assert not any(is_canonical_su_record(r) for r in arch.iter_records(ResultRecord))  # the shell's rule
    diag = export_best_n(arch, target_id='02_PDL1', out_dir=tmp_path / 'out', copy_pdbs=False, annotate_dedup=False)
    assert diag['settings']['observation_profile'] == 'native_af2' and diag['n_strict_with_structure'] == 2
    (_, diagnostics) = finalize_panel(arch, target_id='02_PDL1', run_dedup=False)
    assert diagnostics['settings']['observation_profile'] == 'native_af2' and diagnostics['n_strict'] == 2
    assert os.environ['TREX_CANONICAL_OBSERVATION_PROFILE'] == CAMPAIGN_PROFILE


def test_unselected_export_observation_mode_remains_current_common(monkeypatch):
    from trex.af2_protocol import selected_observation_profile
    from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
    monkeypatch.delenv('TREX_CANONICAL_OBSERVATION_PROFILE', raising=False)
    assert selected_observation_profile() == 'canonical_af2_structural_target_aligned'

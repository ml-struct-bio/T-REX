"""Campaign goal-profile semantics: score-conversion identity, scRMSD label boundaries,
native diagnostic metric namespaces and duplicate result IDs in Foldseek views.

Diagnostic storage uses one prefix contract independently of scientific profile selection.
CPU-only fixtures; no Foldseek binary, predictor, GPU or LLM is used.
"""
from __future__ import annotations
import csv
from dataclasses import replace
from pathlib import Path
import pytest
from trex.output_parsers.types import ParserContext
from trex.schemas import ResultRecord
CAMPAIGN_GOALS = ('target_frame_campaign', 'structural_campaign')
MISSING_FOLDSEEK = 'foldseek-binary-that-does-not-exist-fx5'

def _campaign_profile(monkeypatch, goal):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', goal)
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'canonical_af2_target_aligned' if goal == 'target_frame_campaign' else 'canonical_af2_binder_aligned')

def _record(rid, family='structure_refilter', metrics=None, artifacts=None, bins=None):
    return ResultRecord(rid, [], 't', family,  dict(metrics or {}),   0.1, 'ok', dict(bins or {}), dict(artifacts or {}))

def _pdb(path, x=0.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'ATOM      1  CA  TRP B   1    {x:8.3f}   0.000   0.000  1.00 90.00           C\nEND\n')
    return path


def _rmsd(rid, value):
    return _record(rid, metrics={'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': value})

@pytest.mark.parametrize('goal', CAMPAIGN_GOALS)
def test_campaign_scrmsd_boundary_is_exclusive(monkeypatch, goal):
    from trex.evidence_reducer import ReducerConfig, _axis_exclusive, build_axis_stat, label_axis
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', goal)
    assert label_axis(1.5, 1.5, 'decrease', 0.3) == ('near_pass', 0.0)
    assert label_axis(1.4999, 1.5, 'decrease', 0.3) == ('pass', 0.0)
    assert label_axis(7 / 31, 7 / 31, 'decrease', 0.05) == ('pass', 0.0)
    assert _axis_exclusive('binder_scRMSD') and (not _axis_exclusive('iPAE'))
    stat = build_axis_stat([_rmsd('a', 1.5), _rmsd('b', 1.2)], 'binder_scRMSD', ReducerConfig())
    assert stat.pass_count == 1 and stat.near_pass_count == 1
CTX = ParserContext(target_id='TRIMER_SITE_LOWER', runtime_bucket_id='rb', candidate_id='cand', parent_ids=['cand'], method_family='complexa_beam', tick_id='t1')
COMPLEXA_ROW = {'sample_type': 'final', 'af2folding_plddt_log': '0.93', 'af2folding_i_pae': '0.1', 'af2folding_rmsd': '1.0', 'af2folding_i_ptm_log': '0.85', 'af2folding_min_ipae': '0.05', 'af2folding_avg_ipsae': '0.7', 'af2folding_i_con': '0.4', 'af2folding_fape': '1.2'}
COMPLEXA_DIAGNOSTICS = {'ipTM': 0.85, 'min_ipae': 0.05, 'avg_ipsae': 0.7, 'interface_contact_loss': 0.4, 'fape': 1.2}

def _complexa(tmp_path, row=COMPLEXA_ROW):
    from trex.output_parsers.complexa import parse_complexa_output
    out = tmp_path / 'complexa'
    out.mkdir(parents=True)
    pdb = out / 's0.pdb'
    pdb.write_text('ATOM\n')
    with (out / 'rewards_search_binder_local_pipeline_0.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['pdb_path', *row])
        writer.writeheader()
        writer.writerow({'pdb_path': str(pdb), **row})
    (record,) = parse_complexa_output(out, replace(CTX, method_family='complexa_beam'))
    return record

@pytest.mark.parametrize('goal', CAMPAIGN_GOALS)
def test_campaign_native_diagnostics_stay_namespaced(monkeypatch, tmp_path, goal):
    from trex.output_parsers.native_metrics import COMPLEXA_DIAGNOSTIC_KEYS
    _campaign_profile(monkeypatch, goal)
    complexa = _complexa(tmp_path / 'cx')
    assert complexa.metrics['complexa_native_ipTM'] == 0.85 and complexa.metrics['complexa_native_fape'] == 1.2
    assert not {'ipTM', 'min_ipae', 'avg_ipsae', 'pLDDT'} & set(complexa.metrics)
    assert COMPLEXA_DIAGNOSTIC_KEYS == {'ipTM': 'complexa_native_ipTM', 'min_ipae': 'complexa_native_min_ipae', 'avg_ipsae': 'complexa_native_avg_ipsae', 'max_ipsae': 'complexa_native_max_ipsae', 'contact_loss': 'complexa_native_contact_loss', 'interface_contact_loss': 'complexa_native_interface_contact_loss', 'fape': 'complexa_native_fape'}

@pytest.mark.parametrize('goal', CAMPAIGN_GOALS + ('unknown_profile',))
def test_native_diagnostic_storage_does_not_depend_on_profile(monkeypatch, goal):
    from trex.output_parsers.native_metrics import diagnostic_write_keys, native_diagnostics
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', goal)
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'unknown_profile')
    assert diagnostic_write_keys('complexa_beam')['ipTM'] == 'complexa_native_ipTM'
    assert native_diagnostics('complexa_beam', COMPLEXA_DIAGNOSTICS) == {
        f'complexa_native_{key}': value for key, value in COMPLEXA_DIAGNOSTICS.items()
    }

@pytest.mark.parametrize('goal', CAMPAIGN_GOALS)
def test_diagnostic_readers_use_current_native_carriers_in_every_profile(monkeypatch, goal):
    from trex.evidence_reducer import build_diagnostic_metric_stats
    from trex.output_parsers.native_metrics import native_diagnostic_value
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', goal)
    core = {'complexa_native_pLDDT': 93.0, 'complexa_native_iPAE': 0.1, 'complexa_native_binder_scRMSD': 1.0}
    metrics = {**core, **{f'complexa_native_{key}': value for key, value in COMPLEXA_DIAGNOSTICS.items()}}
    current = _record('n', 'complexa_beam', metrics)
    for axis, value in COMPLEXA_DIAGNOSTICS.items():
        assert native_diagnostic_value(current, axis) == value
    rows = [replace(current, result_id=f'n{i}') for i in range(6)]
    stats = build_diagnostic_metric_stats(rows)
    assert stats['complexa_native_ipTM'].n == 6 and stats['complexa_native_min_ipae'].n == 6


def _scored(rid, path):
    return _record(rid, metrics={'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}, artifacts={'pdb_path': str(path)})

@pytest.mark.parametrize('scope', CAMPAIGN_GOALS)
def test_campaign_duplicate_result_id_is_rejected(monkeypatch, tmp_path, scope):
    from trex.foldseek_clusterer import cluster_archive_pdbs
    _campaign_profile(monkeypatch, scope)
    path = _pdb(tmp_path / 'a.pdb')
    with pytest.raises(ValueError, match='Duplicate local result ID'):
        cluster_archive_pdbs([_scored('dup', path), _scored('dup', path)], target_id='t', foldseek_binary=MISSING_FOLDSEEK)
    ok = cluster_archive_pdbs([_scored('a', path), _scored('b', path)], target_id='t', foldseek_binary=MISSING_FOLDSEEK)
    assert ok.status == 'no_binary' and ok.n_structures == 2

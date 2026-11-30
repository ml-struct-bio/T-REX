"""Native ledgers: pLDDT unit adapter, diagnostic namespaces, SU guard, ledger merge and filter evaluation."""
from __future__ import annotations
import csv
import math
import pytest
from trex.output_parsers.native_ledger import evaluate_filters, resolve_duplicates
from trex.output_parsers.native_metrics import FRACTION, PERCENT, NativeUnitError, native_diagnostic_value, plddt_percent
from trex.output_parsers.types import ParserContext
from trex.schemas import ResultRecord
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401

def test_plddt_adapter_uses_declared_unit_never_magnitude():
    assert plddt_percent(0.95, declared_unit=FRACTION) == pytest.approx(95.0)
    assert plddt_percent(95.0, declared_unit=PERCENT) == 95.0
    assert plddt_percent(None, declared_unit=FRACTION) is None
    assert plddt_percent(float('nan'), declared_unit=FRACTION) is None
    with pytest.raises(NativeUnitError):
        plddt_percent(95.0, declared_unit=FRACTION)
    with pytest.raises(NativeUnitError):
        plddt_percent(1.2, declared_unit=FRACTION)
    with pytest.raises(NativeUnitError):
        plddt_percent(0.9, declared_unit='unknown')

_IDS = iter(range(10 ** 6))

def _record(family, metrics, **bins):
    return ResultRecord(result_id=f'{family}-{next(_IDS)}', parent_ids=[], target_id='t', method_family=family,  metrics=metrics,   gpu_h=0.0, exit_status='ok', bins=dict(bins))

def _rewards(tmp_path, rows):
    out = tmp_path / 'complexa'
    out.mkdir()
    pdbs = []
    for i in range(len(rows)):
        pdb = out / f's{i}.pdb'
        pdb.write_text('ATOM\n')
        pdbs.append(pdb)
    fields = ['pdb_path', 'sample_type', 'af2folding_plddt_log', 'af2folding_i_pae', 'af2folding_rmsd', 'af2folding_i_ptm_log', 'af2folding_min_ipae', 'af2folding_avg_ipsae']
    with (out / 'rewards_search_binder_local_pipeline_0.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (pdb, values) in zip(pdbs, rows):
            writer.writerow({'pdb_path': str(pdb), **values})
    return out
COMPLEXA_ROWS = [{'sample_type': 'lookahead', 'af2folding_plddt_log': '0.5', 'af2folding_i_pae': '0.3', 'af2folding_rmsd': '3', 'af2folding_i_ptm_log': '0.4'}, {'sample_type': 'final', 'af2folding_plddt_log': '0.93', 'af2folding_i_pae': '0.1', 'af2folding_rmsd': '1.0', 'af2folding_i_ptm_log': '0.85', 'af2folding_min_ipae': '0.05', 'af2folding_avg_ipsae': '0.7'}, {'sample_type': 'final', 'af2folding_plddt_log': '0.91', 'af2folding_i_pae': '0.12', 'af2folding_rmsd': '1.2', 'af2folding_i_ptm_log': '0.8'}]
COMPLEXA_CTX = ParserContext(target_id='TRIMER_SITE_LOWER', runtime_bucket_id='rb', candidate_id='cand', parent_ids=['cand'], method_family='complexa_beam', tick_id='t1')

@pytest.mark.native_library  # the native_af2 parser branch, which no campaign profile selects
def test_complexa_current_native_names_and_trusted_AF2_emission_order_native_af2_profile(tmp_path, monkeypatch):
    from trex.output_parsers.complexa import parse_complexa_output
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'native_af2')
    (first, second) = parse_complexa_output(_rewards(tmp_path, COMPLEXA_ROWS), COMPLEXA_CTX)
    assert first.metrics['complexa_native_ipTM'] == first.metrics['complexa_native_ipTM'] == 0.85
    assert first.metrics['complexa_native_min_ipae'] == 0.05
    assert first.metrics['complexa_native_avg_ipsae'] == 0.7
    assert first.metrics['complexa_native_pLDDT'] == pytest.approx(93.0)
    assert first.metrics['pLDDT'] == pytest.approx(93.0)
    assert not {'min_ipae', 'avg_ipsae'} & set(first.metrics)
    assert first.bins['strict_score_source'] == 'complexa_af2folding_canonical'
    assert [r.bins['final_emission_ordinal'] for r in (first, second)] == ['1', '2']
    assert {r.bins['final_emission_ordinal_source'] for r in (first, second)} == {'complexa_rewards_csv_row_order'}
    assert native_diagnostic_value(first, 'min_ipae') == 0.05

def test_complexa_native_rows_never_carry_canonical_keys_under_L_profile(tmp_path, structural_campaign_profile):
    from trex.evidence.attribution import is_canonical_su_record
    from trex.output_parsers.complexa import parse_complexa_output
    (first, _) = parse_complexa_output(_rewards(tmp_path, COMPLEXA_ROWS), COMPLEXA_CTX)
    assert not {'pLDDT', 'iPAE', 'binder_scRMSD', 'ipTM', 'iptm'} & set(first.metrics)
    assert first.metrics['complexa_native_ipTM'] == 0.85
    assert first.bins['needs_canonical_score_conversion'] == '1'
    assert 'strict_score_source' not in first.bins
    assert not is_canonical_su_record(first)

def test_diagnostic_readers_use_current_native_keys_and_keep_refilter_iptm_distinct(fake_generator):
    from trex.evidence_reducer import build_diagnostic_metric_stats
    complexa = [_record('complexa_beam', {'complexa_native_ipTM': 0.7 + i / 100, 'complexa_native_min_ipae': 0.06}) for i in range(6)]
    plugin = [_record('fake_generator', {'fake_generator_interface_dG': -50.0 - i}) for i in range(6)]
    stats = build_diagnostic_metric_stats(complexa + plugin)
    assert stats['complexa_native_ipTM'].n == 6 and stats['complexa_native_min_ipae'].n == 6 and stats['fake_generator_interface_dG'].n == 6
    assert stats['complexa_native_ipTM'].source_families == {'complexa_beam': 6}
    canonical = _record('structure_refilter', {'iptm': 0.9})
    assert native_diagnostic_value(canonical, 'iptm') == 0.9
    assert native_diagnostic_value(canonical, 'ipTM') is None
    refold = _record('structure_refilter', {'ipTM': 0.85})
    assert native_diagnostic_value(refold, 'ipTM') == 0.85
    assert native_diagnostic_value(refold, 'iptm') is None
STRICT = {'pLDDT': 95.0, 'iPAE': 0.1, 'binder_scRMSD': 1.0}

@pytest.mark.parametrize('goal,profile', [('target_frame_campaign', 'canonical_af2_target_aligned'),
                                          ('structural_campaign', 'canonical_af2_binder_aligned'),
                                          ('structural_campaign', 'canonical_af2_binder_aligned')])
def test_canonical_profile_su_only_from_complete_primary_L(monkeypatch, goal, profile):
    from trex.evidence.attribution import is_canonical_su_record
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', goal)
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', profile)
    L = {'observation_profile': profile, 'evaluation_status': 'complete', 'canonical_evaluation_class': 'strict', 'canonical_primary': 'true', 'refilter_role': 'canonical_score_conversion'}
    assert is_canonical_su_record(_record('structure_refilter', STRICT, **L))
    for missing in ('canonical_primary', 'canonical_evaluation_class'):
        assert not is_canonical_su_record(_record('structure_refilter', STRICT, **{k: v for (k, v) in L.items() if k != missing}))
    for family in ('complexa_beam', 'complexa_mcts', 'bindcraft2', 'pxdesign'):
        assert not is_canonical_su_record(_record(family, STRICT))
    assert not is_canonical_su_record(_record('structure_refilter', STRICT))
    assert not is_canonical_su_record(_record('structure_refilter', STRICT, **{**L, 'evaluation_status': 'incomplete'}))
    assert not is_canonical_su_record(_record('structure_refilter', STRICT, **{**L, 'canonical_primary': 'false'}))
    assert not is_canonical_su_record(_record('structure_refilter', STRICT, **{**L, 'refilter_role': 'parent_model_refold'}))

@pytest.mark.native_library  # the native_af2 attribution branch, which no campaign profile selects
def test_native_af2_profile_su_attribution_unchanged(monkeypatch):
    from trex.evidence.attribution import is_canonical_su_record
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'native_af2')
    assert is_canonical_su_record(_record('complexa_beam', STRICT))
    assert is_canonical_su_record(_record('structure_refilter', STRICT))
    assert not is_canonical_su_record(_record('structure_refilter', STRICT, observation_profile='canonical_af2_binder_aligned'))

def test_ledger_merges_only_identical_molecule_pose_protocol():

    def final(stage, ordinal, pose, outcome):
        return {'entry_id': f'{stage}{ordinal}', 'is_final': True, 'eligibility': 'eligible', 'molecule_key': 'm', 'pose_sha256': pose, 'protocol_key': 'p', 'native_stage': stage, 'native_outcome': outcome, 'emission': {'ordinal': ordinal, 'source': 'x'}, 'provenance': [{'stage': stage}]}
    merged = resolve_duplicates([final('refolded', 0, 'a', 'passed'), final('ranked', None, 'a', 'accepted'), final('refolded', 1, 'b', 'passed')], stage_rank={'refolded': 0, 'ranked': 1})
    assert len(merged) == 2
    primary = next((e for e in merged if e['pose_sha256'] == 'a'))
    assert primary['native_outcome'] == 'accepted' and len(primary['provenance']) == 2

def test_filter_evaluation_reports_missing_values_not_passes():
    (failed, margins, missing) = evaluate_filters({'a': '0.4'}, {'a': {'threshold': 0.5, 'higher': True}, 'b': {'threshold': 1, 'higher': False}, 'c': {'threshold': 'Infinity', 'higher': False}}, lambda name: 'u')
    assert failed == ['a'] and missing == ['b'] and math.isclose(margins[0]['margin'], 0.1)


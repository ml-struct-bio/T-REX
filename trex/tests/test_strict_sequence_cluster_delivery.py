"""Verified binder sequence and measured cluster ID have distinct output fields."""
import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from trex.archive import Archive
from trex.output_identity import annotate_output_identity
from trex.panel import production_bins
from trex.sequence_clusterer import STRICT_SEQUENCE_CLUSTER_KEY
from trex.tests.fixtures.export_best_n import _complex_pdb, _mk_pdb, _rec, _scored


def test_raw_sequence_is_not_a_panel_cluster(tmp_path):
    record = _rec('r', _mk_pdb(tmp_path / 'r.pdb'))
    record = replace(record, bins={**record.bins, 'sequence': 'ACDE', 'seq': 'other-id'})
    assert STRICT_SEQUENCE_CLUSTER_KEY not in production_bins(record)


@pytest.mark.usefixtures('structural_campaign_profile')
@pytest.mark.parametrize('mode', ['ok', 'failed', 'disabled'])
def test_export_cluster_and_binder_sequence_stay_distinct(tmp_path, monkeypatch, mode):
    import trex.export_best_n as export
    archive = Archive(tmp_path / 'archive')
    target = _complex_pdb(tmp_path / 'target.pdb', {'A': 'GSALW'})
    for index in range(2):
        pdb = _complex_pdb(tmp_path / f'r{index}.pdb', {'A': 'GSALW', 'B': 'MKEIVD'})
        # The campaign's export candidate is the design's complete canonical L row.
        design, scored = _scored(f'r{index}', pdb, plddt=95.0-index)
        archive.append(design)
        row = annotate_output_identity(scored, target_pdb=target, target_chains=['A'])
        assert row.bins['output_chain_identity'] == 'verified'
        archive.append(replace(row, bins={**row.bins, STRICT_SEQUENCE_CLUSTER_KEY: 'stale-id'}))

    def cluster(records, **kwargs):
        assert mode != 'disabled'
        assert kwargs['only_result_ids'] == {'r0', 'r1'}
        assert kwargs['min_seq_id'] == 0.9 and kwargs['coverage'] == 0.8
        return SimpleNamespace(status=mode, cluster_by_result_id=dict.fromkeys(('r0', 'r1'), 'measured-id'))

    monkeypatch.setattr(export, 'cluster_archive_sequences', cluster)
    monkeypatch.setattr(export, 'cluster_archive_pdbs', lambda *a, **k:
        SimpleNamespace(status='failed', cluster_by_result_id={}))
    out = tmp_path / 'export'
    diagnostics = export.export_best_n(archive, target_id='02_PDL1', out_dir=out, n=2,
        copy_pdbs=False, annotate_dedup=mode != 'disabled')
    designs = json.loads((out / 'manifest.json').read_text())['designs']
    with (out / 'manifest.csv').open() as handle:
        reader = csv.DictReader(handle)
        assert STRICT_SEQUENCE_CLUSTER_KEY in reader.fieldnames and 'sequence_bin' not in reader.fieldnames
        csv_rows = list(reader)
    expected = 'measured-id' if mode == 'ok' else None
    assert diagnostics['sequence_dedup_status'] == mode
    assert [row['result_id'] for row in designs] == [row['result_id'] for row in csv_rows] == ['r0', 'r1']
    for row, csv_row in zip(designs, csv_rows):
        assert row[STRICT_SEQUENCE_CLUSTER_KEY] == expected
        assert csv_row[STRICT_SEQUENCE_CLUSTER_KEY] == (expected or '')
        assert row['binder_sequence'] == csv_row['binder_sequence'] == 'MKEIVD'

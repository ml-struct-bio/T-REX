"""Fixtures and helpers that ``test_structural_roots_supply_and_pools.py`` shares with other test modules."""
from __future__ import annotations

import pytest
from trex import clustering_cache as cache
from trex.foldseek_clusterer import ClusteringResult
from trex.schemas import ResultRecord
from trex.tests.fixtures.tranche_controller import write_pdb


GENERATORS = {'rfdiffusion3', 'fake_generator'}


def rec(rid, parents=(), family='rfdiffusion3', *, pdb=None, metrics=None, bins=None, status='ok'):
    return ResultRecord(rid, list(parents), 't', family,  dict(metrics or {}),   0.01, status, dict(bins or {}), {'pdb_path': str(pdb)} if pdb else {})


def _stub_clusters(monkeypatch, mapping, status='ok'):
    calls = []

    def fake(structures, **kwargs):
        calls.append({'structures': dict(structures), **kwargs})
        return ClusteringResult({rid: cid for (rid, cid) in mapping.items() if rid in structures}, len(structures), len(set(mapping.values())), status, provenance={'inputs': {rid: {'structure_sha256': 's' + rid} for rid in structures}, 'binary': '/fixture/foldseek', 'command': ['fixture'], 'input_order': sorted(structures)})
    cache.clear_clustering_caches()
    monkeypatch.setattr(cache, 'cluster_structure_files', fake)
    return calls


@pytest.fixture
def lineage(tmp_path):
    pdb = tmp_path / 'design.pdb'
    write_pdb(pdb)
    rows = [rec('rootA', ['genA'], pdb=pdb), rec('rootB', ['genB'], 'fake_generator', pdb=pdb), rec('rootC', ['genC'], pdb=pdb), rec('rootA_L', ['tranche_L_a', 'rootA'], 'structure_refilter', pdb=pdb), rec('childA', ['mpnn1', 'rootA_L'], 'proteinmpnn_redesign', pdb=pdb), rec('childA_L', ['tranche_L_c', 'childA'], 'structure_refilter', pdb=pdb), rec('orphan', ['mpnn2', 'not_in_archive_xyz'], 'proteinmpnn_redesign', pdb=pdb), rec('ambiguous', ['x', 'rootA', 'rootB'], 'proteinmpnn_redesign', pdb=pdb)]
    return (rows, pdb)

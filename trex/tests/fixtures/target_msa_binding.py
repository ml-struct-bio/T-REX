"""Fixtures and helpers that ``test_target_msa_binding.py`` shares with other test modules."""

import hashlib
import json
from types import SimpleNamespace as NS
from trex.identity import digest
from trex.af2_observation import file_sha256
from trex.campaign.models import TargetInput
from trex.methods.catalog import import_plugin
from trex.tests.fixtures.tranche_controller import bridge


def msa(tmp_path, query='AGC', name='input.a3m'):
    path = tmp_path / name
    path.write_text('>query\n' + query + '\n>homolog\n' + query + '\n')
    return path


def definition(bridge, tmp_path, query='AGC'):
    adapter, _, _ = bridge
    path = msa(tmp_path, query)
    target = TargetInput('fixture', msa={'A': {'unpaired': path}})
    return NS(campaign=NS(target=target), target_pdb=adapter.target_pdb,
              constraint=adapter.target, methods={}, template={'observations': {}})


def px_runtime(tmp_path):
    old = tmp_path / 'old_msa'
    old.mkdir()
    for name in ('pairing.a3m', 'non_pairing.a3m'):
        (old / name).write_text('>query\nTTT\n')
    runtime = {'target_msas': {hashlib.sha256(b'TTT').hexdigest(): {
                   'sequence': 'TTT', 'msa_dir': str(old), 'msa_mode': 'query_only_fallback'}},
               'assets': {str(p): file_sha256(p) for p in old.iterdir()}}
    definition = import_plugin('trex_pxdesign.adapter').definition()
    original_digest = digest({'revision': definition.spec['source_revision'], 'assets': runtime['assets'],
                              'models': {}, 'protocol': definition.protocol(runtime)})
    q = tmp_path / 'old_gpu.json'
    q.write_text(json.dumps({'status': 'passed', 'family': 'pxdesign', 'asset_digest': original_digest,
                            'scope': 'synthetic metadata only, not actual qualification'}))
    runtime['gpu_qualification'] = str(q)
    path = tmp_path / 'runtime.json'
    path.write_text(json.dumps({'methods': {'pxdesign': runtime}}))
    return path

"""Fixtures and helpers that ``test_protenix_observation.py`` shares with other test modules."""

import json
from pathlib import Path
import numpy as np
from trex.observations import protocols


V2, MINI = 'protenix-v2', 'protenix_mini_default_v0.5.0'


def protenix_case(tmp_path):
    from trex.tests.fixtures.r_pose_support_and_evidence import _r_case
    record, row = _r_case(tmp_path, models=(V2,))
    record.update(protocol_id='protenix_complex_prediction',
                  protocol_spec_sha256=protocols.spec_sha256('protenix_complex_prediction'))
    record['frozen_input'].update(sample_seeds=[101], sample_models=[V2], r_pose_policy=None)
    original = json.loads(row.artifacts['samples'])[0]
    out = Path(row.artifacts['output_dir'])
    meta = []
    summary = {'iptm': .95, 'ptm': .96, 'ranking_score': .94, 'has_clash': False,
               'chain_iptm': [.7, .7, .7, .3], 'chain_ptm': [.9, .9, .9, .4],
               'chain_plddt': [.9, .9, .9, .8], 'chain_pair_iptm': np.full((4, 4), .3).tolist()}
    assessment = out / 'protenix.json'
    assessment.write_text(json.dumps({'metrics': {'protenix_iptm': .95, 'protenix_ptm': .96},
                                      'native_summary': summary}))
    for rank in range(5):
        meta.append({**original, 'seed': 101, 'native_sample_index': rank, 'assessment': assessment.name})
    row.artifacts['samples'] = json.dumps(meta)
    return record, row

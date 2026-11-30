"""Fixtures and helpers that ``test_automatic_cross_evaluation.py`` shares with other test modules."""

import copy
import pytest
from trex.identity import digest
from trex.tests.fixtures.automatic_observations import positive
from trex.tests.fixtures.observations_request_lifecycle import qualify, reproject, RUNTIME


FAST = {'protocol_id': 'esmfold2_complex_prediction', 'model': 'esmfold2_fast', 'seed': 0}


BOLTZ = {'protocol_id': 'boltz2_complex_prediction', 'model': 'boltz2', 'seed': 0}


POLICY = {'profile': 'new_su_cross_model_checks', 'observations': [FAST, BOLTZ],
          'max_gpu_fraction': None}


@pytest.fixture
def dual(positive, tmp_path, monkeypatch):
    adapter, evidence, row = positive
    fake = {'target_msa_sha256': digest('synthetic-msa'), 'python': 'fixture-only'}
    monkeypatch.setattr('trex.observations.boltz2.validate_runtime', lambda value, seq: value)
    adapter.config['campaign']['observation_protocols'][BOLTZ['protocol_id']] = {
        **qualify(adapter, tmp_path, BOLTZ['protocol_id'], runtime_identity=RUNTIME, predictor_runtime=fake),
        'attempt_cap_s': 600}
    adapter.config['automatic_observation'] = copy.deepcopy(POLICY)
    return adapter, reproject(adapter, evidence), row

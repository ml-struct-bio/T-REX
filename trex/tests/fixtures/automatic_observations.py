"""Fixtures and helpers that ``test_automatic_observations.py`` shares with other test modules."""

from dataclasses import replace
import pytest
from trex.identity import RecordRef, digest
from trex.evaluation_policy import record_binding
from trex.schemas import ResultRecord, to_jsonable
from trex.tests.fixtures.observations_request_lifecycle import (
    obs,
    campaign,
    bridge,
    reproject,
    ref_of,
    item,
    admit,
)


POLICY = {'profile': 'new_su_fast_check', 'protocol_id': 'esmfold2_complex_prediction',
          'model': 'esmfold2_fast', 'seed': 0, 'max_gpu_fraction': .05}


@pytest.fixture
def positive(obs, monkeypatch):
    adapter, evidence = obs
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'canonical_af2_target_aligned')
    adapter.config['automatic_observation'] = dict(POLICY)
    adapter.config['campaign']['observation_protocols'][POLICY['protocol_id']].update(
        sample_models=['esmfold2_full', 'esmfold2_fast'], sample_seeds=[0, 1, 2])
    admit(adapter, evidence, [item(ref_of(evidence), pid='canonical_af2_target_aligned', kind='af2_refold')],
          'canonical', 'canonical-decision')
    row = ResultRecord('L1', ['r'], adapter.target.target_id, 'structure_refilter', 
        {'pLDDT': 95., 'iPAE': .1, 'binder_scRMSD': .5},   .001, 'ok',
        {**record_binding(adapter.evaluation_policy), 'observation_profile': 'canonical_af2_target_aligned', 'evaluation_status': 'complete', 'canonical_evaluation_class': 'strict',
         'canonical_primary': 'true', 'refilter_role': 'canonical_score_conversion'})
    adapter.archive.append(row)
    typed = RecordRef(adapter.origin, 'result', row.result_id, digest(to_jsonable(row))).to_dict()
    oid = next(iter(adapter.ledger.read()['obligations']))
    adapter.ledger.claim_evaluation(oid, token='canonical')
    adapter.ledger.finish_evaluation(oid, token='canonical', cumulative_gpu_h=.001,
                                     evaluation_key=digest('canonical'), receipt_ref=typed)
    evidence = reproject(adapter, replace(evidence, foldseek_su_status='ok'))
    classified = replace(row, bins={**row.bins, 'foldseek_su': 'cluster-A'})
    return adapter, evidence, classified

import json
from copy import deepcopy
import pytest

from trex.identity import digest
from trex.observations import protocols, dispatch
from trex.observations.requests import _r_sample_plan
from trex.observations.boltz2 import validate_runtime
from trex.tests.fixtures.observations_request_lifecycle import (obs, campaign, qualify, reproject,
    admit, item, ref_of, RUNTIME, bridge)  # noqa: F401


def test_dispatch_preserves_explicit_models_and_runtime():
    frozen = {"sample_models": ["esmfold2_full", "esmfold2_fast"], "sample_seeds": [0, 1, 2],
              "predictor_runtime": {"target_msa_sha256": "sha"}}
    record = {"frozen_input": frozen, "observation_id": "o", "kind": "complex_prediction",
              "protocol_id": "p", "protocol_spec_sha256": "s"}
    assert dispatch.payload(record, 1)["frozen"] == frozen


def test_model_domains_remain_protocol_specific():
    esm = protocols.spec('esmfold2_complex_prediction')
    boltz = protocols.spec('boltz2_complex_prediction')
    assert _r_sample_plan(boltz, {}) == ([0], ['boltz2'])
    for spec, model in ((esm, 'boltz2'), (boltz, 'esmfold2_full')):
        with pytest.raises(ValueError):
            _r_sample_plan(spec, {'sample_models': [model]})


def test_predictor_settings_are_owned_by_protocol(monkeypatch):
    from trex.observations.boltz2_worker import predictor_arguments
    pid = 'boltz2_complex_prediction'
    spec = deepcopy(protocols.spec(pid))
    spec['predictor']['recycling_steps'] = 4
    monkeypatch.setattr(protocols, 'spec', lambda _: spec)
    launch = {'protocol_id': pid, 'protocol_spec_sha256': protocols.spec_sha256(pid)}
    args = predictor_arguments(launch)
    assert args[args.index('--recycling_steps') + 1] == '4'
    launch['protocol_spec_sha256'] = digest('stale')
    with pytest.raises(ValueError, match='changed'):
        predictor_arguments(launch)


def test_msa_query_and_hash_are_verified(tmp_path):
    import hashlib
    msa = tmp_path/'target.csv'; msa.write_text('key,sequence\n-1,ACDE\n')
    checkpoint = tmp_path/'checkpoint';checkpoint.write_text('fixture')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    runtime = {'python': str(checkpoint), 'cache':str(tmp_path), 'checkpoint':str(checkpoint),
               'target_msa':str(msa), 'target_msa_sha256':sha(msa),
               'files':{str(msa):sha(msa), str(checkpoint):sha(checkpoint)}}
    spec = {'chains':[['A','ACDE'],['B','ACDE'],['D','AAAA']]}
    assert validate_runtime(runtime,spec)==runtime
    with pytest.raises(ValueError, match='query'):
        validate_runtime(runtime, {'chains':[['A','AAAA'],['D','AAAA']]})
    msa.write_text('key,sequence\n-1,AAAA\n')
    with pytest.raises(ValueError, match='changed'):
        validate_runtime(runtime,spec)


def test_boltz_admission_identity_reuse_and_worker_payload(obs, tmp_path, monkeypatch):
    adapter,evidence=obs
    pid='boltz2_complex_prediction'
    fake={'target_msa_sha256':digest('target-msa'), 'python':'fixture-only'}
    monkeypatch.setattr('trex.observations.boltz2.validate_runtime',lambda value,seq: value)
    config={**qualify(adapter,tmp_path,pid,runtime_identity=RUNTIME,predictor_runtime=fake),
            'attempt_cap_s':600}
    adapter.config['campaign']['observation_protocols'][pid]=config
    evidence=reproject(adapter,evidence)
    assert evidence.task_context['observation_protocols'][pid]['executable']
    request=item(ref_of(evidence),pid=pid)
    result=admit(adapter,evidence,[request],'boltz1','decision1')
    assert result['created']==1
    state=adapter.ledger.read()
    record=next(r for r in state['advisory_observations'].values() if r['protocol_id']==pid)
    assert record['execution_family']=='observation_boltz2'
    assert record['frozen_input']['sequence_input']['msa']=={'target':digest('target-msa'),'binder':'single_sequence'}
    candidate=next(c for c in dispatch.candidates(state) if c.method_family=='observation_boltz2')
    assert candidate.config_delta['frozen']['sample_models']==['boltz2']
    assert candidate.config_delta['frozen']['predictor_runtime']==fake
    again=admit(adapter,reproject(adapter,evidence),[request],'boltz2','decision2')
    assert again['created']==0 and again['reused']==1


@pytest.mark.parametrize('family', ['boltz2', 'protenix'])
def test_one_launch_reference_survives_parse_ingestion_and_execution_report(tmp_path, monkeypatch, family):
    from pathlib import Path
    from types import SimpleNamespace
    from trex.observations import boltz2, protenix, ingest
    from trex.observations.backends import LAUNCH_SCHEMA, _sha
    from trex.schemas import to_jsonable
    from trex.tests.fixtures.r_pose_support_and_evidence import _r_case
    from trex.tests.fixtures.protenix_observation import protenix_case
    from trex.tests.fixtures.execution_files_report import execution, collect

    backend = boltz2 if family == 'boltz2' else protenix
    if family == 'boltz2':
        record, source = _r_case(tmp_path, models=('boltz2',))
        # The shared structure fixture's ESMFold-only support policy does not apply to Boltz-2.
        record['frozen_input'].pop('r_pose_policy')
        record.update(protocol_id='boltz2_complex_prediction',
                      protocol_spec_sha256=protocols.spec_sha256('boltz2_complex_prediction'))
    else:
        record, source = protenix_case(tmp_path)
    frozen = record['frozen_input']
    frozen['predictor_runtime'] = {'fixture': 'offline parser contract only'}
    monkeypatch.setattr(backend, 'validate_runtime', lambda *args, **kwargs: frozen['predictor_runtime'])
    directory = Path(source.artifacts['output_dir'])
    samples = json.loads(source.artifacts['samples'])
    for sample in samples:
        sample['files'] = {sample[key]: _sha(directory / sample[key]) for key in ('pdb', 'confidence', 'assessment')}
    launch_path = directory / 'observation_launch.json'
    launch_path.write_text(json.dumps({'schema': LAUNCH_SCHEMA, 'candidate_id': 'C',
        'observation_id': record['observation_id'], 'kind': record['kind'],
        'protocol_id': record['protocol_id'], 'protocol_spec_sha256': record['protocol_spec_sha256'],
        'frozen': frozen}))
    original_launch = launch_path.read_bytes()
    completed = directory / (family + '_completed.json')
    completed.write_text(json.dumps({'launch_sha256': _sha(launch_path), 'samples': samples}))
    context = SimpleNamespace(candidate_id='C', parent_ids=['C'], target_id='toy', tick_id='dispatch-one')
    parsed, = backend.parse(directory, context)
    assert 'observation_launch' not in parsed.artifacts
    assert parsed.artifacts['method_launch'] == str(launch_path.resolve())
    assert parsed.metrics[backend.FAMILY + '_completed_samples'] == len(samples)
    assert parsed.metrics[backend.FAMILY + '_planned_samples'] == len(samples)
    body, metrics = ingest._r(None, record, 1, parsed)
    assert body['method_launch'] == {'path': str(launch_path.resolve()), 'sha256': _sha(launch_path)}
    assert body['status'] == 'complete' and body['strict_or_SU'] is False
    assert metrics == {'complete_samples': float(len(samples)), 'planned_samples': float(len(samples))}
    assert all(sample['mapping_status'] == 'complete' for sample in body['samples'])

    case = list(execution(tmp_path / 'report'))
    result = to_jsonable(parsed)
    result['bins']['worker_launch_key'] = case[2]['bins']['worker_launch_key']
    case[2] = result
    reported, = collect(tmp_path / 'report', [case])['rows'][0]['results']
    references = [ref for ref in reported['files'] if ref['path'] == str(launch_path.resolve())]
    assert len(references) == 1
    assert references[0]['source'] == 'ResultRecord.artifacts.method_launch'
    assert references[0]['status'] == 'present'
    assert reported['result_record'] == result
    assert launch_path.read_bytes() == original_launch
    completed.write_text(json.dumps({'launch_sha256': digest('wrong launch'), 'samples': samples}))
    with pytest.raises(ValueError, match='another launch'):
        backend.parse(directory, context)

"""Fixtures and helpers that ``test_common_observation_input_binding.py`` shares with other test modules."""

import json
from trex import campaign_entry as ce
from trex.af2_observation import file_sha256
from trex.campaign import target_assets as assets
from trex.identity import digest
from trex.observations import protocols


PIDS = ['esmfold2_complex_prediction', 'boltz2_complex_prediction', 'protenix_complex_prediction']


EVALUATOR = {'revision': digest('fixture-evaluator')}


def setup(config, tmp_path, pid=PIDS[0]):
    definition = ce.load_definition(config)
    ce.check_target(definition)
    profile = ce.build_target_profile(definition)
    definition.template['observations'][pid] = {'kind': 'complex_prediction', 'lane': 'optional',
        'registry_config_keys': ['attempt_cap_s', 'sample_models', 'sample_seeds', 'r_pose_policy']}
    native = tmp_path / 'native_asset'; native.write_text('synthetic fixture')
    receipt = {'schema': protocols.QUALIFICATION_SCHEMA, 'protocol_id': pid,
        'kind': 'complex_prediction', 'status': 'qualified', 'reviewer': 'synthetic-test-only',
        'rationale': 'Unit fixture, not model qualification',
        'target_profile_sha256': digest('previous target'),
        'evaluator_profile_sha256': digest(EVALUATOR),
        'protocol_spec_sha256': protocols.spec_sha256(pid),
        'source_files': protocols.source_hashes(protocols.DEFAULT_SOURCES[pid]),
        'runtime_files': {str(native): file_sha256(native)}, 'evidence': [{'unchanged': True}]}
    path = tmp_path / 'qualification.json'
    path.write_text(json.dumps(receipt))
    registry = {'observations': {pid: {**assets._ref(path), 'config': {'attempt_cap_s': 600}}}}
    return definition, profile, registry, receipt, path


def write(path, value, registry, pid=PIDS[0]):
    path.write_text(json.dumps(value))
    registry['observations'][pid].update(assets._ref(path))


def bind(definition, profile, registry, run):
    return assets.bind_observation_qualifications(definition, registry, run,
        target_profile=profile, evaluator=EVALUATOR)

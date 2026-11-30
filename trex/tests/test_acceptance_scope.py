"""Actual prepare/activation boundaries; synthetic receipts never qualify science."""
import json
from pathlib import Path

import pytest

from trex.execution import acceptance_scope as contract, production
from trex.identity import digest
from trex.tests.fixtures.production_activation import activation


from trex.tests.fixtures.acceptance_scope import scoped  # noqa: F401


def test_scoped_activation_accepts_matching_contract_and_different_budget(activation):
    config, receipt, root, _, freeze = scoped(activation)
    config["total_gpu_h"] = 10  # no arbitrary identical smoke/production budget requirement
    freeze()
    assert production.validate_activation(config, source_root=root) == receipt


@pytest.mark.parametrize("field,value", [
    ("observation_profile", "canonical_af2_binder_aligned"),
    ("evaluation_tranche_size", 16),
    ("target_profile", {"target": "other"}),
    ("evaluator_profile", {"evaluator": "other"}),
    ("target_constraint_sha256", digest("changed hotspot constraint")),
])
def test_changed_scientific_or_tranche_scope_cannot_reuse_pass(activation, field, value):
    config, _, root, _, freeze = scoped(activation)
    config[field] = value
    freeze()
    with pytest.raises(ValueError, match="tested scope differs"):
        production.validate_activation(config, source_root=root)


@pytest.mark.parametrize("field", contract.ROLE_FIELDS)
def test_feedback_binds_actual_role_settings(activation, field):
    config, _, root, _, freeze = scoped(activation)
    config["campaign"][field] = digest("other") if field == "llm_profile_sha256" else "changed"
    freeze()
    with pytest.raises(ValueError, match="tested scope differs"):
        production.validate_activation(config, source_root=root)


def test_feedback_reuses_execution_without_relabelling_tested_model(activation):
    config, receipt, root, _, freeze = scoped(activation)
    original = production.checked_json(receipt['acceptance']['de_novo_feedback'])
    tested = production.checked_json(original['tested_controller_config'])
    config['campaign']['llm_profile_sha256'] = digest('another provider-qualified model')
    freeze()
    assert production.validate_activation(config, source_root=root) == receipt
    assert production.checked_json(original['tested_controller_config']) == tested
    assert tested['campaign']['llm_profile_sha256'] != config['campaign']['llm_profile_sha256']


def test_acceptance_policy_change_does_not_repeat_execution_test(activation):
    config, receipt, root, _, freeze = scoped(activation)
    policy = root / 'trex/execution/acceptance_scope.py'
    policy.write_text('# applicability policy only\n')
    receipt['source_files'] = production.source_files(root)
    freeze()
    assert production.validate_activation(config, source_root=root) == receipt


def test_status_only_old_receipt_does_not_qualify_new_config(activation):
    config, receipt, root, write, freeze = scoped(activation)
    receipt["acceptance"]["af2_refold"] = write("old.json", {"status": "passed"})
    freeze()
    with pytest.raises(ValueError, match="does not demonstrate"):
        production.validate_activation(config, source_root=root)


def test_runtime_change_is_distinct_from_review_of_new_source(activation):
    config, receipt, root, _, freeze = scoped(activation)
    (root / contract.RESTART_FILES[0]).write_text("# changed implementation\n")
    receipt["source_files"] = production.source_files(root)  # review is not a test
    freeze()
    with pytest.raises(ValueError, match="tested runtime differs"):
        production.validate_activation(config, source_root=root)


def test_frozen_evidence_tamper_and_kind_cannot_be_promoted(activation):
    config, receipt, root, _, _ = scoped(activation)
    body = production.checked_json(receipt["acceptance"]["af2_refold"])
    body["acceptance_kinds"] = ["af2_refold"]
    with pytest.raises(ValueError, match="does not demonstrate"):
        contract.validate(body, config, "de_novo_feedback", source_root=root)
    Path(body["tested_controller_config"]["path"]).write_text('{}')
    with pytest.raises(ValueError, match="artifact changed"):
        contract.validate(body, config, "af2_refold", source_root=root)


def test_prepare_uses_same_applicability_check(tmp_path):
    from trex import campaign_entry as ce
    root = Path(__file__).resolve().parents[2]
    from trex.tests.fixtures.cd45_example import copy_example
    definition = ce.load_definition(copy_example(tmp_path / "cd45"))
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"status": "passed"}))
    registry = {"acceptance": {kind: ce._ref(old) for kind in contract.KINDS}}
    accepted, blockers = ce.check_provider_and_acceptance(definition, registry)
    assert not accepted and len(blockers) == 4
    accepted, blockers = ce.check_provider_and_acceptance(
        definition, registry, config={"observation_profile": "canonical_af2_binder_aligned"}, source_root=root)
    assert not accepted and len(blockers) == 4


def split_receipt(activation):
    config, receipt, root, write, freeze = scoped(activation)
    original = production.checked_json(receipt['acceptance']['de_novo_feedback'])
    parts = {name: write(name+'.json', {**original, 'acceptance_component': name})
             for name in contract.FEEDBACK_COMPONENTS}
    return config, root, write, original, {'status': 'passed', 'components': parts}


def test_both_components_required_and_individual_cannot_qualify(activation):
    config, root, _, _, wrapper = split_receipt(activation)
    contract.validate(wrapper, config, 'de_novo_feedback', source_root=root)
    one = production.checked_json(wrapper['components']['generation_feedback'])
    with pytest.raises(ValueError, match='single feedback component'):
        contract.validate(one, config, 'de_novo_feedback', source_root=root)
    del wrapper['components']['existing_work_control']
    with pytest.raises(ValueError, match='both mandatory'):
        contract.validate(wrapper, config, 'de_novo_feedback', source_root=root)


@pytest.mark.parametrize('mutation', ['failed', 'wrong_identity', 'changed_source', 'changed_scope', 'tamper'])
def test_split_does_not_promote_failed_or_incompatible_evidence(activation, mutation):
    config, root, write, original, wrapper = split_receipt(activation)
    body = {**original, 'acceptance_component': 'existing_work_control'}
    if mutation == 'failed': body['status'] = 'failed'
    if mutation == 'wrong_identity': body['acceptance_component'] = 'generation_feedback'
    if mutation == 'changed_source': body['tested_source_files'] = {}
    if mutation == 'changed_scope': config['evaluation_tranche_size'] = 16
    wrapper['components']['existing_work_control'] = write('changed.json', body)
    if mutation == 'tamper': Path(wrapper['components']['existing_work_control']['path']).write_text('{}')
    with pytest.raises(ValueError):
        contract.validate(wrapper, config, 'de_novo_feedback', source_root=root)

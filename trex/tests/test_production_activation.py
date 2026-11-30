"""Fail-closed activation tests; fixture receipts never qualify a real campaign."""
import copy
import json
from types import SimpleNamespace

import pytest

from trex.af2_observation import file_sha256
from trex.identity import digest
from trex.execution import production
from trex.tests.fixtures.tranche_controller import bridge


from trex.tests.fixtures.production_activation import FAMILY, ENABLED, activation  # noqa: F401


def test_reviewed_entry_and_changed_config(activation):
    config, receipt, source, _, _ = activation
    assert production.validate_activation(config, source_root=source) == receipt
    config["total_gpu_h"] = 2.
    with pytest.raises(ValueError, match="configuration differs"):
        production.validate_activation(config, source_root=source)


def test_activation_bound_to_a_plan_document_must_be_prepared_again(activation):
    config, receipt, source, _, freeze = activation
    receipt["plan_sha256"] = "0" * 64
    freeze()
    with pytest.raises(ValueError, match="prepare the run again"):
        production.validate_activation(config, source_root=source)


def test_reviewed_entry_refuses_the_removed_legacy_goal_profile(activation, monkeypatch):
    """A reviewed activation under the unsupported ``legacy`` goal profile is refused with
    the explicit ``LEGACY_GOAL_PROFILE_REMOVED`` message."""
    import re
    from trex.campaign_profiles import LEGACY_GOAL_PROFILE_REMOVED
    config, receipt, source, _, _ = activation
    assert production.validate_activation(config, source_root=source) == receipt
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "legacy")
    with pytest.raises(ValueError, match=re.escape(LEGACY_GOAL_PROFILE_REMOVED)):
        production.validate_activation(config, source_root=source)


def test_plugin_added_after_review_is_detected(activation):
    config, _, source, _, _ = activation
    plugin = source / "plugins" / "new" / "adapter.py"
    plugin.parent.mkdir(parents=True)
    plugin.write_text("# changed source\n")
    with pytest.raises(ValueError, match="source differs"):
        production.validate_activation(config, source_root=source)


def test_plugin_distribution_copy_is_not_another_runtime_source(tmp_path):
    source=tmp_path/'plugins'/'example'/'src'/'example'/'adapter.py'
    source.parent.mkdir(parents=True)
    source.write_text('# actual adapter\n')
    before=production.source_files(tmp_path)
    generated=tmp_path/'plugins'/'example'/'build'/'lib'/'example'/'adapter.py'
    generated.parent.mkdir(parents=True)
    generated.write_text('# stale generated duplicate\n')
    assert production.source_files(tmp_path)==before
    assert str(generated.relative_to(tmp_path)) in production.source_files(tmp_path,profile='all_sources_v1')
    source.write_text('# changed actual adapter\n')
    assert production.source_files(tmp_path)!=before
    # A real source/native input underneath src is not excluded by its basename.
    native=source.parent/'build'/'runner.py'
    native.parent.mkdir()
    native.write_text('# tracked native input\n')
    assert str(native.relative_to(tmp_path)) in production.source_files(tmp_path)


def test_qualification_only_cannot_promote_itself(activation):
    config, _, source, write, freeze = activation
    ref = write("method.json", {"status": "qualification_only", "method_family": FAMILY,
                               "native_sources": {"trex/x.py": "x"}, "runtime_files": {"x":"x"}})
    config["campaign"]["capabilities"][FAMILY] = {
        "qualification_receipt": ref["path"], "qualification_sha256": ref["sha256"]}
    freeze()
    with pytest.raises(ValueError, match="qualified source-pinned"):
        production.validate_activation(config, source_root=source)


@pytest.mark.parametrize("key,value", [("total_gpu_h", float("inf")), ("total_gpu_h", True),
                                       ("canonical_evaluation_attempt_cap_s", 0)])
def test_invalid_resource_bounds(activation, key, value):
    config, _, source, _, freeze = activation
    config[key] = value
    with pytest.raises(ValueError, match="resource ceilings"):
        production.validate_activation(config, source_root=source)


def test_optional_unimplemented_lane_not_advertised(activation):
    config, _, source, _, freeze = activation
    config["campaign"]["observation_protocols"]["mouse"] = {"kind": 'mouse_refold'}
    freeze()
    with pytest.raises(ValueError, match="observation adapter"):
        production.validate_activation(config, source_root=source)


def test_acceptance_modified_or_failed(activation):
    config, receipt, source, write, freeze = activation
    receipt["acceptance"]["de_novo_feedback"] = write("failed.json", {"status": "failed"})
    freeze()
    with pytest.raises(ValueError, match="Incomplete core acceptance"):
        production.validate_activation(config, source_root=source)


def test_launch_cannot_change_worker_count_or_model(activation, monkeypatch):
    config, receipt, _, _, _ = activation
    monkeypatch.setattr(production, "validate_activation", lambda config: receipt)
    adapter = SimpleNamespace(config=config)
    args = SimpleNamespace(worker_gpus="0", max_wall_h=1., llm_model="fixture-model", enabled_families=",".join(ENABLED))
    production.validate_launch(adapter, args)
    for field, value in [("worker_gpus", "0,1"), ("llm_model", "another-model"), ("max_wall_h", 2.)]:
        changed = copy.copy(args)
        setattr(changed, field, value)
        with pytest.raises(ValueError, match="launch differs"):
            production.validate_launch(adapter, changed)


def test_production_initializes_adaptive_provider_and_reopens(bridge, tmp_path, monkeypatch):
    """Controller wiring only: acceptance and method runtime are fixtures."""
    from trex.archive import Archive
    from trex.execution import tranche_controller, campaign_runtime
    adapter, _, _ = bridge
    config = copy.deepcopy(adapter.config)
    config.update(mode=production.PRODUCTION_MODE, campaign={"provider_limits": {
        "max_attempts": 5, "max_output_tokens_per_call": 100, "max_prompt_bytes": 1000}})
    from trex.schemas import to_jsonable
    config["target_constraint_sha256"] = digest(to_jsonable(adapter.target))
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    monkeypatch.setenv("TREX_PROVIDER_BUDGET_ROOT", "")
    monkeypatch.setattr(tranche_controller, "validate_activation", lambda config: {})
    monkeypatch.setattr(campaign_runtime, "capabilities", lambda adapter: {"fixture": {"executable": True}})
    archive = Archive(tmp_path / "production_fixture")
    first = tranche_controller.TrancheController(archive, target=adapter.target,
        target_pdb=adapter.target_pdb, config=config)
    assert first.adaptive
    budget = json.loads((archive.root / "provider_budget.json").read_text())
    assert budget["limits"]["max_attempts"] == 5
    second = tranche_controller.TrancheController(Archive(archive.root), target=adapter.target,
        target_pdb=adapter.target_pdb, config=config)
    assert second.adaptive and second.ledger.read() == first.ledger.read()
    from dataclasses import replace
    with pytest.raises(ValueError, match="target constraint/hotspots"):
        tranche_controller.TrancheController(Archive(tmp_path / "wrong_hotspot"),
            target=replace(adapter.target, hotspots=["A2"]), target_pdb=adapter.target_pdb, config=config)

"""Compiler enum choices reach native launch manifests using their declared types."""
from dataclasses import replace
import json

import pytest

from trex.campaign_contract import native_parameters
from trex.methods import adapters
from trex.methods.catalog import definition_for, import_plugin
from trex.tests.fixtures.backend_manifest import context


@pytest.mark.parametrize("steps", [75.0, 150.0, 225.0])
def test_compiler_choice_reaches_native_manifest_and_loop(tmp_path, monkeypatch, steps):
    definition = definition_for("esmfold2_design")
    parameter = definition.spec["parameters"]["optimization_steps"]
    source = {"optimization_steps": steps}
    normalized = native_parameters(
        {"native_parameters": {"optimization_steps": {"enum": parameter["values"]}}}, source)
    assert type(normalized["optimization_steps"]) is int
    runtime = {"python": "/env/python", "repo": "/upstream/esm", "revision": "pinned",
               "hf_hub_cache": "/cache", "ccd_path": "/cache/ccd.pkl"}
    monkeypatch.setattr(adapters, "check_runtime", lambda *a, **k: (runtime, "fixture-assets"))
    monkeypatch.setattr(adapters, "environment_hash", lambda _: "fixture")
    original = context(tmp_path)
    candidate = replace(original.candidate, method_family="esmfold2_design", config_delta=normalized)
    command = adapters.build_launch(replace(original, candidate=candidate, length_range=(80, 80)), qualification_smoke=True)
    manifest = json.loads((command.output_dir / "launch.json").read_text())
    assert manifest["search_parameters"]["optimization_steps"] == steps
    assert type(manifest["search_parameters"]["optimization_steps"]) is int
    from types import ModuleType
    module = ModuleType("pinned_loop_fixture")
    exec("STEPS=150\ndef loop():\n return [(i+1)/STEPS for i in range(STEPS)]", module.__dict__)
    native = import_plugin("trex_esmfold2.native")
    assert native.configure_design_steps(module, manifest) == steps
    assert len(module.loop()) == steps and module.loop()[-1] == 1
    assert source == {"optimization_steps": steps} and type(source["optimization_steps"]) is float


def test_launch_integer_count_stays_strict(tmp_path, monkeypatch):
    original = context(tmp_path)
    runtime = {"python": "/env/python", "repo": "/upstream/esm", "revision": "pinned",
               "hf_hub_cache": "/cache", "ccd_path": "/cache/ccd.pkl"}
    monkeypatch.setattr(adapters, "check_runtime", lambda *a, **k: (runtime, "fixture-assets"))
    candidate = replace(original.candidate, method_family="esmfold2_design", config_delta={"num_designs": 1.0})
    with pytest.raises(ValueError, match="Job count must be an integer"):
        adapters.build_launch(replace(original, candidate=candidate), qualification_smoke=True)
    assert not original.output_root.exists()

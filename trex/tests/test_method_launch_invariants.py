"""Source origin and operator launch guardrails without loading model libraries."""
from dataclasses import replace
from types import SimpleNamespace
import json

import pytest

from trex import backend_extensions
from trex.methods import adapters
from trex.methods.catalog import definition_for
from trex.tests.fixtures.backend_manifest import context
from trex.tests.fixtures.evidence_methods import candidate


def test_native_entrypoint_uses_same_checkout_resolver_as_explicit_provider(monkeypatch):
    def wrong_load():
        pytest.fail("Installed entrypoint bypassed source-checkout resolution")
    monkeypatch.setattr(backend_extensions, "_entry_points", lambda: [SimpleNamespace(
        name="esmfold2_full", value="trex_esmfold2.adapter:full", load=wrong_load)])
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", "")
    backend_extensions.clear_backend_adapter_cache()
    try:
        loaded = backend_extensions.load_backend_adapters(refresh=True)
        assert set(loaded) == {"esmfold2_full"}
        assert loaded["esmfold2_full"].native_definition.manifest == definition_for("esmfold2_full").manifest
    finally:
        backend_extensions.clear_backend_adapter_cache()


@pytest.mark.parametrize("bounds", [(25.5, 80), (30, 80.1), (True, 80)])
def test_operator_launch_rejects_noninteger_length_before_writes(tmp_path, monkeypatch, bounds):
    monkeypatch.setattr(adapters, "check_runtime", lambda *a, **k: ({}, "unused"))
    ctx = replace(context(tmp_path), candidate=candidate("esmfold2_design"), length_range=bounds)
    with pytest.raises(ValueError, match="integer bounds"):
        adapters.build_launch(ctx, qualification_smoke=True)
    assert not ctx.output_root.exists()


def test_operator_launch_obeys_manifest_work_cap(tmp_path, monkeypatch):
    definition = definition_for("esmfold2_design")
    data = definition.spec
    data["work_budget"]["cap"] = 1
    path = tmp_path / "method.json"
    path.write_text(json.dumps(data))
    definition = replace(definition, manifest=path)
    monkeypatch.setattr(adapters, "check_runtime", lambda *a, **k: ({}, "unused"))
    ctx = replace(context(tmp_path), candidate=candidate("esmfold2_design", config_delta={"num_designs": 2}))
    with pytest.raises(ValueError, match="work budget cap"):
        adapters.build_launch(ctx, qualification_smoke=True, definition=definition)
    assert not ctx.output_root.exists()


def test_campaign_seed_changes_native_seed_and_preserves_legacy_zero(tmp_path, monkeypatch):
    import hashlib
    from trex.backend_extensions import BackendLaunchContext
    from trex.schemas import TargetConstraint
    from trex.tests.fixtures.evidence_methods import pdb_file
    runtime = {"python": "/env/python", "repo": "/upstream/esm", "revision": "pinned",
               "hf_hub_cache": "/cache", "ccd_path": "/cache/ccd.pkl"}
    monkeypatch.setattr(adapters, "check_runtime", lambda *a, **k: (runtime, "assets"))
    monkeypatch.setattr(adapters, "environment_hash", lambda _: "fixture")
    target = pdb_file(tmp_path / "target.pdb", False)
    parent = pdb_file(tmp_path / "parent.pdb")
    base = BackendLaunchContext(candidate(), tmp_path / "out", TargetConstraint(
        "toy", "protein", chain_ids=["A"], hotspots=["A370"]), target, "0", (60, 120),
        parent, "parent1", "A", "B")
    seeds = []
    for index, run_seed in enumerate((0, 7, 8, 7)):
        command = adapters.build_launch(replace(base, output_root=tmp_path / str(index),
            campaign_seed=run_seed), qualification_smoke=True)
        launch = json.loads((command.output_dir / "launch.json").read_text())
        assert launch["campaign_seed"] == run_seed
        seeds.append(launch["seed"])
    assert seeds[0] == int(hashlib.sha256(base.candidate.candidate_id.encode()).hexdigest()[:8], 16) % 2**31
    assert len(set(seeds[:3])) == 3 and seeds[1] == seeds[3]
    with pytest.raises(ValueError, match="Campaign seed"):
        adapters.build_launch(replace(base, campaign_seed=True), qualification_smoke=True)
    assert not base.output_root.exists()

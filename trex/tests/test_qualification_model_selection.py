import importlib.util
from pathlib import Path

import pytest

spec=importlib.util.spec_from_file_location('qualification_helper',Path(__file__).resolve().parents[2]/'scripts/qualify_denovo_loop.py')
helper=importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


@pytest.mark.parametrize('model',['claude-cli/claude-sonnet-5-5','claude-cli/claude-opus-5'])
def test_helper_binds_both_roles_without_mutating_existing_config(model):
    cfg=helper.LiveTickConfig()
    previous=(cfg.planner.model,cfg.supervisor.model)
    updated=helper.with_role_model(cfg,model)
    assert (updated.planner.model,updated.supervisor.model)==(model,model)
    assert (cfg.planner.model,cfg.supervisor.model)==previous


def test_local_qualification_requires_explicit_loopback_for_both_roles():
    from trex.llm.registry import LOCAL_QWEN_MODEL
    cfg = helper.LiveTickConfig()
    endpoint = 'http://127.0.0.1:13814/v1'
    updated = helper.with_role_model(cfg, LOCAL_QWEN_MODEL, base_url=endpoint)
    assert updated.planner.base_url == updated.supervisor.base_url == endpoint
    assert updated.planner.model == updated.supervisor.model == LOCAL_QWEN_MODEL
    for invalid in (None, 'http://remote:1234/v1'):
        with pytest.raises(ValueError, match='Local Qwen'):
            helper.with_role_model(cfg, LOCAL_QWEN_MODEL, base_url=invalid)
    with pytest.raises(ValueError, match='API endpoint'):
        helper.with_role_model(cfg, 'claude-cli/claude-sonnet-5-5', base_url=endpoint)
    with pytest.raises(ValueError, match='Choose'):
        helper.with_role_model(cfg, 'qwen-local-test')


def test_native_qwen_qualification_never_shares_scientific_gpu():
    from trex.llm.registry import LOCAL_QWEN_MODEL
    assert helper.qualification_gpu_layout(LOCAL_QWEN_MODEL, 2, {"gpu": "1"}) == {
        "scientific_worker_gpus": 1, "serving_gpus": 1}
    for n, server in [(1, {"gpu": "1"}), (2, {"gpu": "0"}), (2, None), (3, {"gpu": "1"})]:
        with pytest.raises(ValueError, match="owned serving"):
            helper.qualification_gpu_layout(LOCAL_QWEN_MODEL, n, server)
    assert helper.qualification_gpu_layout('claude-cli/claude-opus-5', 1)['serving_gpus'] == 0
    with pytest.raises(ValueError, match="exactly one"):
        helper.qualification_gpu_layout('claude-cli/claude-opus-5', 2)


@pytest.mark.parametrize('model',[None,'',' ','bad model',3])
def test_invalid_explicit_model_does_not_inherit_default(model):
    with pytest.raises(ValueError,match='identifier'):
        helper.with_role_model(helper.LiveTickConfig(),model)


@pytest.fixture
def native_plugins(monkeypatch):
    """The helper reads the registered plugin manifests (the qualification job loads them)."""
    from trex.backend_extensions import clear_backend_adapter_cache
    root = Path(__file__).resolve().parents[2]
    for src in sorted((root / "plugins").glob("*/src")):
        monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TREX_BACKEND_PLUGINS",
                       "trex_pxdesign.adapter:create_adapter,trex_rfdiffusion3.adapter:create_adapter")
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    clear_backend_adapter_cache()
    yield root
    clear_backend_adapter_cache()


def _manifest(root, family):
    import json
    name = {"pxdesign": "plugins/trex-pxdesign/src/trex_pxdesign/pxdesign.json",
            "rfdiffusion3": "plugins/trex-rfdiffusion3/src/trex_rfdiffusion3/method.json"}[family]
    return json.loads((root / name).read_text())


def test_pxdesign_qualification_never_inherits_rfd_sampler(native_plugins):
    px, px_bound, description = helper.qualification_method("pxdesign", length_range=(50, 120))
    rf, rf_bound, _ = helper.qualification_method("rfdiffusion3")
    assert set(px) == {"num_samples", "return_topk", "nsteps", "binder_length"}  # no sampler_preset
    assert "extended" in description
    assert rf["sampler_preset"]["enum"][0] == "binder_recommended" and "sampler_preset" not in px
    # Each family keeps its own native count domain and its own output bound (RFD3 8 x 1).
    assert px["num_samples"] != rf["num_samples"]
    assert px_bound == {"kind": "qualified_exact_parameter_bound", "parameter": "return_topk", "default": 5}
    assert rf_bound == {"kind": "qualified_exact_parameter_bound", "parameter": "num_samples", "default": 8}
    px["num_samples"]["maximum"] = 99  # a caller's mutation never leaks into the next receipt
    assert helper.qualification_method("pxdesign", length_range=(50, 120))[0]["num_samples"]["maximum"] == 500


@pytest.mark.parametrize("family", [None, "", "unreviewed"])
def test_unreviewed_method_cannot_enter_qualification(family):
    with pytest.raises(ValueError, match="Unsupported"):
        helper.qualification_method(family)


@pytest.mark.parametrize("family", ["pxdesign", "rfdiffusion3"])
def test_qualification_domain_is_the_native_domain_without_smoke_caps_or_required_counts(native_plugins, family):
    """The qualified domain is the method's native-API domain (no smoke cap such as 1..2 or
    1..16, no `required` count) and it contains the official and initial defaults."""
    from trex.methods.official_defaults import containment_problems
    params, _, _ = helper.qualification_method(family, length_range=(50, 120))
    manifest = _manifest(native_plugins, family)
    for name, rule in manifest["parameters"].items():
        expected = ({"enum": rule["values"]} if rule["type"] == "enum" else
                    {"type": "integer", "minimum": rule["min"], "maximum": rule["max"]})
        assert params[name] == expected, name
    assert all(rule.get("required") is not True for name, rule in params.items() if name != "binder_length")
    assert containment_problems(family, params, qualified_length=(50, 120) if family == "pxdesign" else None,
                                initial_length=(50, 120)) == []
    with pytest.raises(TypeError):
        helper.qualification_method(family, sample_cap=2)  # a smoke cap is not a parameter; it is never silently accepted


@pytest.mark.parametrize("length_range", [None, (80,), (120, 50), (True, 80), (80.0, 120), (5, 120), (50, 300)])
def test_exact_length_qualification_rejects_invalid_or_non_native_length_ranges(native_plugins, length_range):
    with pytest.raises(ValueError, match="length range"):
        helper.qualification_method("pxdesign", length_range=length_range)
    params, _, _ = helper.qualification_method("pxdesign", length_range=(50, 120))
    assert params["binder_length"] == {"type": "integer", "minimum": 50, "maximum": 120, "required": True}


def scale_evidence():
    return ({"method_family": "pxdesign", "initial_native_samples": 16},
            {"native_family": "pxdesign", "ledger": {"batches": {"native": {
                "unique_sequences": 16, "valid_canonical_evaluation_complete": 16,
                "pool_evaluation_complete": True}}}},
            {"native_family": "pxdesign", "native_output_count": 16})


def test_native16_qualification_domain_requires_complete_distinct_scale_evidence(native_plugins):
    spec, prior, manifest = scale_evidence()
    # Complete distinct full16 scale evidence authorizes an explicit 16-sample first launch ...
    assert helper.qualification_sample_cap(spec, prior, manifest) == 16
    # ... and nothing else is an implicit smoke cap: the first launch is the Planner's
    # choice inside the native domain, whose omitted count runs the official default.
    assert helper.qualification_sample_cap({}, {}, {}) is None
    params, _, _ = helper.qualification_method("pxdesign", length_range=(50, 120))
    assert params["num_samples"] == {"type": "integer", "minimum": 1, "maximum": 500}


@pytest.mark.parametrize("damage", ["family", "manifest_family", "count", "duplicates",
                                    "missing_L", "incomplete", "extra_batch"])
def test_scale_evidence_does_not_promote_wrong_or_incomplete_prior(damage):
    spec, prior, manifest = scale_evidence()
    batch = prior["ledger"]["batches"]["native"]
    if damage == "family":
        prior["native_family"] = "rfdiffusion3"
    elif damage == "manifest_family":
        manifest["native_family"] = "rfdiffusion3"
    elif damage == "count":
        manifest["native_output_count"] = 8
    elif damage == "duplicates":
        batch["unique_sequences"] = 15
    elif damage == "missing_L":
        batch["valid_canonical_evaluation_complete"] = 15
    elif damage == "incomplete":
        batch["pool_evaluation_complete"] = False
    else:
        prior["ledger"]["batches"]["other"] = dict(batch)
    with pytest.raises(ValueError, match="distinct canonical L"):
        helper.qualification_sample_cap(spec, prior, manifest)


@pytest.mark.parametrize("count", [True, 8, 17, "16", 16.0])
def test_explicit_scale_count_is_not_silently_coerced(count):
    spec, prior, manifest = scale_evidence()
    spec["initial_native_samples"] = count
    with pytest.raises(ValueError, match="initial_native_samples=16"):
        helper.qualification_sample_cap(spec, prior, manifest)

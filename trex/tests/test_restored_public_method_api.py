"""The original public method APIs are available without decoders for old campaign records."""
from dataclasses import dataclass, fields, replace
import importlib
import sys

import pytest

from trex.backend_extensions import BackendAdapter, clear_backend_adapter_cache
from trex.methods import adapters, catalog, contracts
from trex.methods.registry import MethodRegistry
from trex.methods.spec import MethodCollisionError, ParameterDomain, UnknownMethodError

ROUTES = [
    ("esmfold2_full", "esmfold2_full", "trex_esmfold2.adapter:full_definition"),
    ("esmfold2_fast", "esmfold2_fast", "trex_esmfold2.adapter:fast_definition"),
    ("esmfold2_design", "esmfold2_design", "trex_esmfold2.adapter:design_definition"),
    ("guideflip", "guideflip", "trex_guideflip.adapter:definition"),
    ("protenix_v2", "protenix_v2", "trex_protenix.adapter:definition"),
]


@pytest.fixture(autouse=True)
def isolated_discovery(monkeypatch):
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", "")
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_OFFICIAL_BINDER_DEFAULTS", "0")
    clear_backend_adapter_cache()
    yield
    clear_backend_adapter_cache()


@pytest.mark.parametrize("family,factory,provider", ROUTES)
def test_direct_definition_loading_is_independent_of_adapter_registration(monkeypatch, family, factory, provider):
    import trex.backend_extensions as extensions
    def forbidden(_family):
        raise AssertionError("Known family definitions must not recursively discover their adapter")
    monkeypatch.setattr(extensions, "get_backend_adapter", forbidden)
    definition = catalog.definition_for(family)
    assert definition.family == family
    assert definition.provider == provider
    assert definition.spec["family"] == family
    assert catalog.LEGACY_PROVIDERS[family] == provider


@pytest.mark.parametrize("family,factory,provider", ROUTES)
def test_original_public_factories_create_real_native_adapters_without_recursion(monkeypatch, family, factory, provider):
    import trex.backend_extensions as extensions
    monkeypatch.setattr(extensions, "get_backend_adapter", lambda _: pytest.fail("Recursive adapter discovery"))
    actual = getattr(adapters, factory)()
    assert isinstance(actual, BackendAdapter)
    assert actual.capability.family == actual.native_definition.family == family
    assert actual.native_definition.provider == provider
    assert actual.budget_parameters == tuple(actual.native_definition.spec["work_budget"]["parameters"])
    assert actual.eval_budget_cap == actual.native_definition.spec["work_budget"]["cap"]


@pytest.mark.parametrize("name,package", [
    ("ESM_REVISION", "esmfold2"), ("HERO_CRITICS", "esmfold2"),
    ("INVERSION_MODELS", "esmfold2"), ("SCALING_CRITICS", "esmfold2"),
    ("FOLD_PROTOCOL", "esmfold2"), ("GUIDEFLIP_REVISION", "guideflip"),
    ("PROTENIX_REVISION", "protenix"), ("PROTENIX_PROTOCOL", "protenix"),
])
def test_public_constant_exports_are_the_original_plugin_owned_objects(name, package):
    owner = catalog.import_plugin("trex_" + package + ".constants")
    assert getattr(contracts, name) is getattr(owner, name)
    assert contracts.FAMILIES == tuple(catalog.LEGACY_PROVIDERS)


def test_original_protenix_import_module_exposes_actual_optional_native_functions():
    before = set(sys.modules)
    public = importlib.import_module("trex.methods.protenix")
    native = catalog.import_plugin("trex_protenix.native")
    assert public.run_protenix is native.run_protenix
    assert public.PROTENIX_PROTOCOL is native.PROTENIX_PROTOCOL
    added = set(sys.modules) - before
    assert not any(name.split(".", 1)[0] in {"torch", "jax", "colabdesign"} for name in added)


def test_registry_preserves_alias_metadata_and_unloaded_family_discovery():
    registry = MethodRegistry.discover()
    assert dict(registry.legacy_aliases) == catalog.LEGACY_PROVIDERS
    for family, _, _ in ROUTES:
        assert registry.known(family)
        assert registry.get(family) is None
        with pytest.raises(UnknownMethodError, match="not loaded"):
            registry.require(family)


def test_current_resolution_keeps_the_original_known_provider_unavailable_reason():
    from trex.methods.resolve import CampaignMethods, resolve
    binding = {"qualification_receipt": "/fixture/receipt.json", "qualification_sha256": "0" * 64}
    campaign = CampaignMethods.from_tranche_config({"mode": "adaptive_qualification", "campaign": {
        "capabilities": {"esmfold2_full": binding}}}, goal_profile="target_frame_campaign")
    result = resolve(MethodRegistry.discover(), campaign)
    method = result.methods["esmfold2_full"]
    assert method.state == "unavailable"
    assert method.reasons == ("provider_not_discovered: legacy alias trex_esmfold2.adapter:full_definition is not registered",)


def test_original_registry_alias_collision_check_is_restored(monkeypatch):
    import trex.backend_extensions as extensions
    native = adapters.esmfold2_full()
    mismatched = replace(native, native_definition=None)
    monkeypatch.setattr(extensions, "load_backend_adapters", lambda: {"esmfold2_full": mismatched})
    monkeypatch.setattr(extensions, "backend_adapter_origins", lambda: {"esmfold2_full": "explicit:demo.adapter:factory"})
    with pytest.raises(MethodCollisionError, match="conflicts with legacy alias"):
        MethodRegistry.discover()


@pytest.mark.parametrize("domain,integer,value", [
    ((1, 8), True, 4), ([1, 2, 4], True, 2), ((0.05, 0.5), False, 0.1),
])
def test_original_parameter_domain_api_keeps_value_domains_exact(domain, integer, value):
    result = ParameterDomain.from_legacy(domain, integer=integer)
    assert result.to_legacy() == domain
    assert result.admits(value)
    assert not hasattr(result, "to_capability_domain")


def test_methodspec_original_capability_member_is_the_execution_object():
    spec = MethodRegistry.discover().require("complexa_beam")
    assert spec.legacy_capability is spec.capability_view()
    assert not hasattr(spec, "runtime_capability")
    assert replace(spec, legacy_capability=None).fingerprint == spec.fingerprint


def test_bindcraft2_original_feature_detection_supports_current_and_smaller_hosts(monkeypatch):
    module = catalog.import_plugin("trex_bindcraft2.adapter")
    current = module.create_adapter()
    assert current.capability.family == "bindcraft2"
    assert current.advisory_score_prefix == "bindcraft2_native_"
    assert current.target_support == module._METADATA["target_support"]
    assert current.incremental_parse_interval_seconds == 60.0
    assert current.emission_ordinal["source"] == catalog.import_plugin("trex_bindcraft2.parser").EMISSION_SOURCE
    @dataclass
    class SmallerHost:
        capability: object
        build_command: object
        parse_output: object
        budget_parameters: object
        budget_defaults: object
        eval_budget_cap: object
        hard_ceiling_seconds: object
    monkeypatch.setattr(module, "BackendAdapter", SmallerHost)
    smaller = module.create_adapter()
    assert smaller.capability.allowed_params == current.capability.allowed_params
    for field in fields(SmallerHost):
        if field.name != "capability":
            assert getattr(smaller, field.name) == getattr(current, field.name)


def test_public_method_api_restoration_does_not_restore_old_record_decoders():
    from trex import schemas
    assert not hasattr(schemas, "LegacyActionCandidate")
    assert not hasattr(schemas, "LegacyHypothesisCard")
    assert "hypothesis_refs" in schemas.ActionCandidate.__dataclass_fields__
    assert "method_family" in schemas.ResultRecord.__dataclass_fields__

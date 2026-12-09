"""One lane definition and registered observation protocols.

The core/optional lane is a MethodSpec attribute from one policy; the resolver, production
activation and the tranche controller read it. Advisory observation protocols are
role=observation MethodSpecs in the method registry, covered by the campaign evaluator
allowlist, the per-run freeze and the per-tick observation view. Fixture receipts only;
nothing is qualified here.
"""
from dataclasses import replace
from pathlib import Path

import pytest

from trex.execution import campaign_runtime as runtime
from trex.methods import spec as method_spec
from trex.methods.registry import MethodRegistry, observation_specs
from trex.methods.resolve import CampaignMethods, resolve
from trex.methods.spec import MethodSpecError
from trex.observations import protocols
from trex.tests.fixtures.methods_registry_and_resolver import clean_plugins  # noqa: F401 - pytest fixture

ROOT = Path(__file__).resolve().parents[2]
PROTON = runtime.PROTON_FAMILY
CORE = "proteinmpnn_redesign"
ADVISORY = {"mouse_af2_refold": ("mouse_refold", "structure_refilter", "observation_af2", "canonical_af2_binder_aligned"),
            "esmfold2_complex_prediction": ("complex_prediction", "esmfold2_full", "observation_esmfold2_r", "canonical_af2_binder_aligned"),
            "boltz2_complex_prediction": ("complex_prediction", "boltz2", "observation_boltz2", "canonical_af2_binder_aligned"),
            "protenix_complex_prediction": ("complex_prediction", "protenix", "observation_protenix", "canonical_af2_binder_aligned"),
            "protenix_target_comparison": ("complex_prediction", "protenix", "observation_protenix", "canonical_af2_binder_aligned"),
            "proton_energy_decomposition": ("energy_decomposition", "proton_pottsmpnn_redesign", None, None)}


def _campaign(goal="target_frame_campaign", **section):
    return CampaignMethods.from_tranche_config({"mode": "adaptive_qualification", "campaign": section},
                                               goal_profile=goal)


# ------------------------------------------------------------------- one lane definition

def test_lane_is_one_spec_attribute_read_by_every_consumer(clean_plugins):
    clean_plugins("trex.proton.adapter:backend,trex_proteinmpnn.adapter:create_adapter", entrypoints=False)
    registry = MethodRegistry.discover()
    assert runtime.OPTIONAL_LANE_FAMILIES is method_spec.OPTIONAL_LANE_FAMILIES
    for family, spec in registry.specs.items():
        assert spec.lane == method_spec.method_lane(family)
    assert registry.get(PROTON).lane == "optional" and registry.get(CORE).lane == "core"
    for profile in ("canonical_af2_target_aligned", "canonical_af2_binder_aligned"):
        assert registry.observations[profile].lane == "core"
    assert {pid for pid, s in registry.observations.items() if s.lane == "optional"} == set(ADVISORY)
    # A builder cannot state another lane than the policy (no second definition).
    with pytest.raises(MethodSpecError, match="lane 'core' differs from the lane policy"):
        replace(registry.get(PROTON), lane="core")
    with pytest.raises(MethodSpecError, match="lane 'optional' differs"):
        replace(registry.observations["canonical_af2_target_aligned"], lane="optional")
    binding = {"qualification_receipt": "/fixture/r.json", "qualification_sha256": "0" * 64}
    resolved = resolve(registry, _campaign(capabilities={CORE: binding, PROTON: {}}))
    assert [f for f, _ in resolved.core_methods()] == [CORE] and [f for f, _ in resolved.optional_lanes()] == [PROTON]
    assert resolved.methods[PROTON].lane_level and not resolved.methods[CORE].lane_level
    # An undiscovered optional provider keeps its lane: no plugin needed to know it.
    clean_plugins("", entrypoints=False)
    unloaded = resolve(MethodRegistry.discover(), _campaign(capabilities={CORE: binding, PROTON: {}}))
    assert unloaded.methods[PROTON].spec is None and unloaded.methods[PROTON].lane == "optional"
    assert unloaded.document()["methods"][PROTON]["lane_level"] is True


# ------------------------------------------------------- registered observation protocols

def test_advisory_observation_protocols_are_registered_method_specs(clean_plugins):
    clean_plugins("", entrypoints=False)
    specs = observation_specs()
    assert MethodRegistry.discover().observations == specs  # discovery and the cheap view agree
    assert protocols.registered() == set(ADVISORY) == set(protocols.bundle()["protocols"])
    for pid, (kind, family, execution, scope) in ADVISORY.items():
        spec = specs[pid]
        assert (spec.role, spec.lane, spec.evaluation.kind) == ("observation", "optional", kind)
        assert spec.evaluation.evaluator_family == family and spec.evaluation.execution_family == execution
        assert spec.evaluation.campaign_observation_profile == scope
        assert spec.evaluation.protocol_spec_sha256 == protocols.spec_sha256(pid)
        assert spec.evaluation.input_forms == ("input_ref",)
    assert specs["mouse_af2_refold"].evaluation.af2_protocol_id == "af2_refold"
    assert specs["mouse_af2_refold"].evaluation.rmsd_definition == "binder_cofold_self_aligned_CA_RMSD_A"
    # The per-tick view names the lane of registered advisory protocols.
    adapter = type("A", (), {"config": {"mode": "adaptive_qualification"}, "observation_profile": "canonical_af2_target_aligned"})()
    assert protocols.entry(adapter, "esmfold2_complex_prediction", {"kind": "complex_prediction"})["lane"] == "optional"

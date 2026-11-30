"""Capability registry: availability, overrides, feasibility filter."""

from __future__ import annotations


from trex.capability_registry import (
    Capability,
    CapabilityRegistry,
    default_registry,
    validate_config_delta,
)
from trex.diagnosis_outcome import STRICT_AXIS_REMEDIATION
from trex.backend_extensions import clear_backend_adapter_cache
from trex.evidence_reducer import DIAGNOSTIC_AXIS_REMEDIATION


def test_default_registry_includes_local_families():
    reg = default_registry()
    # Four Complexa search families, one redesign family and one evaluator
    # form the six-family built-in action space.
    for fam in (
        "complexa_beam",
        "complexa_best_of_n",
        "complexa_fk_steering",
        "complexa_mcts",
        "proteinmpnn_redesign",
        "structure_refilter",
    ):
        assert reg.is_available(fam), f"{fam} should be available"


def test_complexa_families_emit_canonical_af2_scores_directly():
    reg = default_registry()
    for fam in (
        "complexa_beam",
        "complexa_best_of_n",
        "complexa_fk_steering",
        "complexa_mcts",
    ):
        cap = reg.get(fam)
        assert cap is not None
        assert cap.role == "generator"
        assert cap.outputs_diagnostic_only is False


def test_feasible_families_filters_unavailable():
    reg = default_registry()
    fams = reg.feasible_families()
    assert "complexa_beam" in fams


def test_unknown_family_returns_none():
    reg = default_registry()
    assert reg.get("not_a_family") is None
    assert not reg.is_available("not_a_family")


def test_diagnostic_remediation_levers_name_registry_params():
    import re

    reg = default_registry()
    texts = list(x for x in DIAGNOSTIC_AXIS_REMEDIATION.values() if x) + list(STRICT_AXIS_REMEDIATION.values())
    forbidden = (
        "complexa_*",
        "target_length_min/max",
        "reward_i_pae_weight↓/",
        "sc_scale_noise/refinement_algorithm",
    )
    for text in texts:
        for bad in forbidden:
            assert bad not in text, text
        refs = re.findall(r"\b([a-z][a-z0-9_]+)\.([A-Za-z][A-Za-z0-9_]*)", text)
        assert refs, text
        for family, param in refs:
            cap = reg.get(family)
            assert cap is not None, (family, text)
            assert param in cap.allowed_params, (family, param, text)


def test_complexa_hard_target_knobs_are_exposed_and_validated():
    cap = default_registry().get("complexa_mcts")
    assert cap is not None
    for key in (
        "reward_plddt_weight",
        "reward_i_pae_weight",
        "reward_min_ipae_weight",
        "reward_min_ipsae_weight",
        "reward_avg_ipsae_weight",
        "reward_max_ipsae_weight",
        "reward_i_con_weight",
        "reward_i_ptm_weight",
        "filter_samples_limit",
        "greedy_percentage",
    ):
        assert key in cap.allowed_params
    ok, reasons = validate_config_delta(cap, {
        "n_simulations": 20,
        "exploration_prob": 0.5,
        "exploration_constant": 1.0,
        "reward_i_pae_weight": -1.0,
        "reward_plddt_weight": 1.0,
        "reward_min_ipae_weight": -0.5,
        "reward_avg_ipsae_weight": 0.7,
        "reward_i_con_weight": -0.2,
        "reward_i_ptm_weight": 0.6,
        "filter_samples_limit": 100,
        "refinement_algorithm": "sequence_hallucination",
        "greedy_percentage": 5,
    })
    assert ok and not reasons


def test_structure_refilter_ensemble_and_initial_guess_knobs_are_exposed():
    cap = default_registry().get("structure_refilter")
    assert cap is not None
    all_models = (
        "model_1_multimer_v3,model_2_multimer_v3,model_3_multimer_v3,"
        "model_4_multimer_v3,model_5_multimer_v3"
    )
    ok, reasons = validate_config_delta(cap, {
        "model_names": all_models,
        "num_recycles": 6,
        "use_initial_guess": 0,
    })
    assert ok and not reasons


def test_proteinmpnn_omit_aas_knob_is_exposed():
    cap = default_registry().get("proteinmpnn_redesign")
    assert cap is not None
    ok, reasons = validate_config_delta(cap, {"omit_AAs": "CP"})
    assert ok and not reasons


def test_target_frame_core4_search_profile_is_bounded_and_canonical(monkeypatch):
    monkeypatch.setenv("TREX_METHOD_SEARCH_PROFILE", "core_method_search")
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    monkeypatch.setenv("TREX_BACKEND_PLUGINS",
                       "trex_bindcraft2.adapter:create_adapter,trex_pxdesign.adapter:create_adapter,"
                       "trex_rfdiffusion3.adapter:create_adapter,trex_esmfold2.adapter:full")
    clear_backend_adapter_cache()
    registry = default_registry()
    af2 = registry.get("structure_refilter")
    beam = registry.get("complexa_beam")
    assert af2.allowed_params == {}
    assert not validate_config_delta(af2, {"num_recycles": 6})[0]
    assert validate_config_delta(af2, {})[0]
    assert beam.allowed_params["reward_plddt_weight"] == (0.0, 0.5)
    assert validate_config_delta(beam, {"reward_plddt_weight": 0.5})[0]
    assert not validate_config_delta(beam, {"reward_avg_ipsae_weight": 1.0})[0]
    assert not validate_config_delta(beam, {"beam_width": 16})[0]
    assert registry.get("bindcraft2").allowed_params["sequence_candidates"] == (10.0, 10.0)
    assert registry.get("pxdesign").allowed_params["num_samples"] == (4.0, 16.0)
    assert registry.get("rfdiffusion3").allowed_params["num_samples"] == (1.0, 4.0)
    assert registry.get("esmfold2_full").allowed_params["critic_usage"] == ["evaluation_only"]

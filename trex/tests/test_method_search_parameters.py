from pathlib import Path
from types import SimpleNamespace
import json
import pytest
from trex.campaign.execution_policy import ExecutionConfig

_COMMON_EXECUTION = {"tranche_config_path": str(Path(__file__).resolve().parents[2] / "config/campaigns/structural.template.json")}


def test_scoped_execution_policy_is_serializable_and_preserves_global_lock():
    config = ExecutionConfig.parse({**_COMMON_EXECUTION, "official_binder_defaults":True,"bindcraft2_settings_mode":"adaptive"})
    env = config.environment()
    assert env["TREX_OFFICIAL_BINDER_DEFAULTS"] == "1"
    assert env["TREX_BINDCRAFT2_SETTINGS_MODE"] == "adaptive"


@pytest.mark.parametrize("steps",[75,150,225])
def test_esm_design_worker_loop_and_temperature_schedule_share_steps(steps):
    from trex_esmfold2.native import configure_design_steps
    from types import ModuleType
    module = ModuleType("pinned")
    exec("STEPS=150\ndef loop():\n return [(i+1)/STEPS for i in range(STEPS)]", module.__dict__)
    assert configure_design_steps(module,{"search_parameters":{"optimization_steps":float(steps)}}) == steps
    values = module.loop()
    assert len(values)==steps and values[-1]==1
    with pytest.raises(ValueError):
        configure_design_steps(SimpleNamespace(STEPS=150),{"search_parameters":{"optimization_steps":True}})


def test_complexa_latent_noise_is_independent_of_backbone():
    from trex.backends.complexa import build_complexa_overrides
    overrides = build_complexa_overrides(family="complexa_best_of_n",target_id="toy",campaign_seed=1,
        candidate_id="fixture",run_name="fixture",
        config_delta={"latent_noise_scale":.2,"sc_scale_noise":.3},repo=Path("/unused"))
    assert "++generation.model.local_latents.simulation_step_params.sc_scale_noise=0.2" in overrides
    assert "++generation.model.bb_ca.simulation_step_params.sc_scale_noise=0.3" in overrides


@pytest.mark.parametrize("greedy", [{"greedy_percentage": 5}, {"n_greedy_iters": 2},
                                    {"enable_greedy_optimization": True}])
def test_complexa_explicit_disable_conflict_rejected_before_candidate_and_worker(greedy):
    from trex.backends.complexa import refinement_overrides
    from trex.campaign_contract import native_parameters
    name, value = next(iter(greedy.items()))
    cap = {"native_parameters": {"refinement_algorithm": {"enum": ["", "sequence_hallucination"]},
                                 name: {"enum": [value]}}}
    delta = {"refinement_algorithm": "", **greedy}
    with pytest.raises(ValueError, match="explicitly disabled"):
        native_parameters(cap, delta, "complexa_beam")
    with pytest.raises(ValueError, match="explicitly disabled"):
        refinement_overrides(delta)
    assert "++generation.refinement.algorithm=sequence_hallucination" in refinement_overrides(greedy)
    assert refinement_overrides({"refinement_algorithm": ""}) == ["++generation.refinement.algorithm=null"]


def test_bindcraft2_checks_paired_bounds_before_ranking_but_accepts_a_single_endpoint():
    from trex.campaign_contract import native_parameters
    rule = {"type": "integer", "minimum": 50, "maximum": 120}
    cap = {"native_parameters": {"target_length_min": rule, "target_length_max": rule}}
    with pytest.raises(ValueError, match="Invalid length domain"):
        native_parameters(cap, {"target_length_min": 110, "target_length_max": 70}, "bindcraft2")
    assert native_parameters(cap, {"target_length_max": 70}, "bindcraft2") == {"target_length_max": 70}

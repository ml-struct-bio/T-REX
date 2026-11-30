"""The integration does not replace native scientific defaults."""
import json
from dataclasses import replace

from test_plugin import case, candidate
from trex.backend_extensions import clear_backend_adapter_cache, load_backend_adapters
from trex.capability_registry import compute_eval_budget, default_registry, validate_config_delta
from trex_bindcraft2 import adapter


def test_default_launch_only_supplies_inputs_and_extra_artifact_retention(case):
    launch, _ = case
    command = adapter.build_command(launch)
    settings = json.loads((command.output_dir / "settings.json").read_text())
    assert set(settings) == {
        "modality", "targets", "binder_lengths", "campaign_seed", "project_folder",
        "save_design_trajectory", "forced_targeting",
    }
    assert settings["forced_targeting"] is True
    assert settings["modality"] == "binder"
    assert settings["save_design_trajectory"] is True


def test_explicit_work_request_is_preserved_without_old_smoke_caps(case):
    launch, _ = case
    delta = {"max_trajectories": 20, "sequence_candidates": 20,
             "number_of_final_designs": 10, "design_recycles": 4}
    command = adapter.build_command(replace(launch, candidate=candidate(delta)))
    settings = json.loads((command.output_dir / "settings.json").read_text())
    assert all(settings[key] == value for key, value in delta.items())


def test_requested_designs_do_not_create_an_implicit_attempt_limit(case):
    launch, _ = case
    command = adapter.build_command(replace(launch, candidate=candidate({"number_of_final_designs": 2})))
    settings = json.loads((command.output_dir / "settings.json").read_text())
    assert settings["number_of_final_designs"] == 2
    assert "max_trajectories" not in settings


def test_registry_budget_describes_per_trajectory_proposals_not_total_work(monkeypatch):
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", "trex_bindcraft2.adapter:create_adapter")
    clear_backend_adapter_cache()
    try:
        tool = load_backend_adapters(refresh=True)["bindcraft2"]
        default_registry()
        assert tool.budget_parameters == ("sequence_candidates",)
        assert tool.budget_defaults == {"sequence_candidates": 10}
        assert compute_eval_budget("bindcraft2", {}) == 10
        assert validate_config_delta(tool.capability, {
            "max_trajectories": 20, "sequence_candidates": 20,
            "number_of_final_designs": 10, "design_recycles": 4,
        })[0]
        assert tool.hard_ceiling_seconds == 7 * 24 * 3600
    finally:
        clear_backend_adapter_cache()

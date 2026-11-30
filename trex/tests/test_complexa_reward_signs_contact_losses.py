"""Complexa reward signs and contact-loss names.

CPU-only, launch-free (Hydra overrides and parsed rows only).
- One default reward contract, ``confidence_reward``: a semantic +weight raises
  pLDDT/ipTM because the pinned AF2 reward exposes 1-pLDDT and 1-ipTM losses. Explicit
  ``legacy_raw_v1`` keeps the raw weights (replay of older runs).
- af2folding ``con``/``i_con`` are contact losses (lower = more contacts): they are named so,
  current native keys preserve that meaning, and the ranking prefers lower loss.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.backends.complexa import build_complexa_overrides
from trex.campaign.execution_policy import ExecutionConfig

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ("complexa_beam", "complexa_best_of_n", "complexa_fk_steering", "complexa_mcts")
WEIGHTS = "++generation.reward_model.reward_models.af2folding.reward_weights."


def _overrides(family, delta):
    return build_complexa_overrides(family=family, candidate_id="c", config_delta=delta, target_id="T",
                                    run_name="r", repo=Path("/opt/complexa"), campaign_seed=1)


@pytest.mark.parametrize("family", FAMILIES)
def test_without_a_stated_contract_a_positive_confidence_weight_raises_confidence(monkeypatch, family):
    monkeypatch.delenv("TREX_COMPLEXA_REWARD_CONTRACT", raising=False)
    monkeypatch.delenv("TREX_COMPLEXA_MCTS_DEFAULT", raising=False)
    overrides = _overrides(family, {"reward_plddt_weight": 1.0, "reward_i_ptm_weight": 0.5,
                                    "reward_i_pae_weight": -1.0})
    # The native losses are 1-pLDDT and 1-ipTM, so a semantic +weight becomes a negative loss weight.
    assert WEIGHTS + "plddt=-1.0" in overrides and WEIGHTS + "i_ptm=-0.5" in overrides
    assert WEIGHTS + "i_pae=-1.0" in overrides  # a loss weight passes through unchanged


@pytest.mark.parametrize("family", FAMILIES)
def test_an_explicit_legacy_contract_keeps_the_raw_weights(monkeypatch, family):
    monkeypatch.setenv("TREX_COMPLEXA_REWARD_CONTRACT", "legacy_raw_v1")
    monkeypatch.delenv("TREX_COMPLEXA_MCTS_DEFAULT", raising=False)
    overrides = _overrides(family, {"reward_plddt_weight": 1.0, "reward_i_ptm_weight": 0.5})
    assert WEIGHTS + "plddt=1.0" in overrides and WEIGHTS + "i_ptm=0.5" in overrides


def test_the_campaign_default_and_the_backend_fallback_are_one_value(monkeypatch):
    from trex.methods.official_defaults import DEFAULT_COMPLEXA_REWARD_CONTRACT
    assert DEFAULT_COMPLEXA_REWARD_CONTRACT == "confidence_reward"
    base = {"tranche_config_path": str(ROOT / "config/campaigns/structural.template.json")}
    config = ExecutionConfig.parse(base)
    assert config.complexa_reward_contract == DEFAULT_COMPLEXA_REWARD_CONTRACT
    assert config.environment()["TREX_COMPLEXA_REWARD_CONTRACT"] == DEFAULT_COMPLEXA_REWARD_CONTRACT
    with pytest.raises(ValueError, match="requires complexa_reward_contract confidence_reward"):
        ExecutionConfig.parse({**base, "complexa_mcts_initial_default": "paper_app_i4_v1",
                               "complexa_reward_contract": "legacy_raw_v1"})


# --------------------------------------------------------------------------- contact losses

def _row(metrics, family="complexa_beam"):
    return SimpleNamespace(method_family=family, metrics=metrics)


def test_contact_losses_are_named_as_losses_and_use_current_native_keys():
    from trex.output_parsers.native_metrics import (COMPLEXA_DIAGNOSTIC_AXES, COMPLEXA_DIAGNOSTIC_KEYS,
                                                    native_diagnostic_value)
    assert {"contact_loss", "interface_contact_loss"} <= set(COMPLEXA_DIAGNOSTIC_AXES)
    assert not {"contact_density", "interface_contact_density"} & set(COMPLEXA_DIAGNOSTIC_AXES)
    assert COMPLEXA_DIAGNOSTIC_KEYS["interface_contact_loss"] == "complexa_native_interface_contact_loss"
    assert native_diagnostic_value(_row({"complexa_native_interface_contact_loss": 0.3}), "interface_contact_loss") == 0.3
    for key in ("complexa_native_interface_contact_density", "interface_contact_density", "interface_contact_loss"):
        assert native_diagnostic_value(_row({key: 0.3}), "interface_contact_loss") is None


def test_the_parser_writes_the_contact_losses(monkeypatch):
    from trex.output_parsers.native_metrics import native_diagnostics
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    written = native_diagnostics("complexa_beam", {"contact_loss": 1.2, "interface_contact_loss": 0.4})
    assert written == {"complexa_native_contact_loss": 1.2, "complexa_native_interface_contact_loss": 0.4}
    source = (ROOT / "trex" / "output_parsers" / "complexa.py").read_text()
    assert '"interface_contact_loss": _safe_float(row.get("af2folding_i_con"))' in source

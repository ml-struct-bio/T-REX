import hashlib
from pathlib import Path
import pytest
from trex.design_contracts import (length_range, validate_submission_chains,
                                   check_requested_lengths, check_generated_binder)
from trex.challenge_objectives import paired_objective, confidence_from_ipae
from trex.backends.complexa import reward_filter_overrides
from trex.campaign.execution_policy import ExecutionConfig


@pytest.mark.parametrize("bounds", [(9, 250), (10, 251), (150, 80), (True, 100), (10.0, 100)])
def test_bad_lengths(bounds):
    with pytest.raises(ValueError): length_range(bounds)


def test_final_submission_is_per_chain_not_target():
    assert validate_submission_chains({"binder": "A" * 250}) == {"binder": 250}
    with pytest.raises(ValueError): validate_submission_chains({"binder": "A" * 251})
    with pytest.raises(ValueError): validate_submission_chains({"binder": "A" * 9})
    with pytest.raises(ValueError): validate_submission_chains({"binder": "X" * 100})


def test_opt_in_limits(monkeypatch):
    monkeypatch.delenv("TREX_BINDER_LENGTH_LIMITS", raising=False)
    assert check_requested_lengths((10, 300)) == (10, 300)
    monkeypatch.setenv("TREX_BINDER_LENGTH_LIMITS", "10,250")
    assert check_requested_lengths((60, 200)) == (60, 200)
    with pytest.raises(ValueError): check_requested_lengths((10, 300))
    with pytest.raises(ValueError): check_generated_binder("A" * 251)


def test_execution_contract_and_reward_sign(monkeypatch):
    cfg = ExecutionConfig.parse({"tranche_config_path": str(Path(__file__).resolve().parents[2] / "config/campaigns/structural.template.json"), "binder_length_limits": [10, 250], "complexa_reward_contract": "confidence_reward"})
    env = cfg.environment()
    assert env["TREX_BINDER_LENGTH_LIMITS"] == "10,250"
    monkeypatch.setenv("TREX_COMPLEXA_REWARD_CONTRACT", env["TREX_COMPLEXA_REWARD_CONTRACT"])
    overrides = reward_filter_overrides({"reward_plddt_weight": 1, "reward_i_pae_weight": -1,
                                         "reward_i_ptm_weight": 1})
    assert any(s.endswith("plddt=-1.0") for s in overrides)
    assert any(s.endswith("i_pae=-1.0") for s in overrides)
    assert any(s.endswith("i_ptm=-1.0") for s in overrides)
    assert -(1-.9) > -(1-.6)
    monkeypatch.setenv("TREX_COMPLEXA_REWARD_CONTRACT", "legacy_raw_v1")
    assert reward_filter_overrides({"reward_plddt_weight": 1})[0].endswith("plddt=1.0")


def state(name, value=.2, **changes):
    return dict(name=name, sequence_sha256=hashlib.sha256(("A"*80).encode()).hexdigest(),
                target_sha256=name, protocol_id="fixture-af2-v1", ipae=value,
                ipae_unit="fraction_of_31_angstrom", **changes)


def test_paired_worst_state_and_units():
    result = paired_objective("A"*80, [state("human", .1), state("mouse", .7)], required_states=["human", "mouse"])
    assert result["reward"] == pytest.approx(.3)
    assert confidence_from_ipae(6.2, "angstrom") == confidence_from_ipae(.2, "fraction_of_31_angstrom")
    with pytest.raises(ValueError): confidence_from_ipae(.2, "guessed")


def test_missing_is_not_zero_or_success():
    result = paired_objective("A"*80, [state("human")], required_states=["human", "mouse"])
    assert result["reward"] is None and result["status"] == "incomplete"
    result = paired_objective("A"*80, [state("human", None), state("mouse")], required_states=["human", "mouse"])
    assert result["reward"] is None


def test_identity_protocol_ph_guards():
    for key, value in (("sequence_sha256", "wrong"), ("protocol_id", "other")):
        bad = state("mouse"); bad[key] = value
        with pytest.raises(ValueError): paired_objective("A"*80, [state("human"), bad], required_states=["human", "mouse"])
    with pytest.raises(ValueError, match="pH reward"):
        paired_objective("A"*80, [], required_states=["human"], weights={"binding": .5, "pH": .5, "epitope": 0, "liability": 0})


def test_panel_eligibility_does_not_change_structural_success(monkeypatch, tmp_path):
    from pathlib import Path
    from dataclasses import replace
    from trex.design_contracts import annotate_submission_eligibility
    from trex.output_identity import annotate_output_identity
    from trex.tests.fixtures.evidence_methods import record, pdb_file
    target = pdb_file(tmp_path / "target.pdb", False)
    parent = pdb_file(tmp_path / "complex.pdb")  # two-residue binder: ineligible
    row = record("toy",  artifacts={"pdb_path": str(parent)})
    row = annotate_output_identity(row, target_pdb=target, target_chains=["A"])
    monkeypatch.delenv("TREX_BINDER_LENGTH_LIMITS", raising=False)
    assert annotate_submission_eligibility(row) is row
    monkeypatch.setenv("TREX_BINDER_LENGTH_LIMITS", "10,250")
    checked = annotate_submission_eligibility(row)
    assert checked.bins["submission_length_eligible"] == "false" and not hasattr(checked, "panel_ready")
    assert checked.bins["output_chain_identity"] == "verified"
    assert checked.metrics == row.metrics and checked.result_id == row.result_id
    assert checked.gpu_h == row.gpu_h

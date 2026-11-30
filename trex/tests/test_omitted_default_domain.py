"""An omitted optional parameter uses a permitted initial default or the sole allowed value.
A receipt with several choices outside the default requires an explicit selection.

Omitted values are validated as well as stated ones: a PXDesign card under a num_samples 1..4
receipt that omits num_samples would otherwise launch the official 500.
"""
from __future__ import annotations
from trex.decision_rule_profiles import a5x_decision_rules

import time
from dataclasses import replace

import pytest

from trex import campaign_contract
from trex.campaign_contract import native_parameters, omitted_parameter_values
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.methods.official_defaults import view
from trex.planner import _materialize_cards, _validate_schema
from trex.tests.fixtures.planner_parsing import _empty_evidence
from trex.tests.fixtures.tranche_controller import add_final, bridge  # noqa: F401 - fixture

INT = lambda lo, hi: {"type": "integer", "minimum": lo, "maximum": hi}  # noqa: E731


def test_narrowed_px_receipt_requires_the_count_to_be_stated():
    narrowed = {"native_parameters": {"num_samples": INT(1, 4), "return_topk": {"enum": [1, 2, 3, 4, 5]},
                                      "binder_length": {**INT(80, 80), "required": True}},
                "omitted_parameter_defaults": view("pxdesign")}
    # A call without a family checks only stated values (the semantics older callers rely on).
    assert native_parameters(narrowed, {"binder_length": 80}) == {"binder_length": 80}
    with pytest.raises(ValueError, match=r"num_samples would run its default 500.*state it explicitly"):
        native_parameters(narrowed, {"binder_length": 80}, "pxdesign")
    assert native_parameters(narrowed, {"binder_length": 80, "num_samples": 4}, "pxdesign")["num_samples"] == 4
    # A domain that contains the defaults accepts omission.
    full = {**narrowed, "native_parameters": {**narrowed["native_parameters"], "num_samples": INT(1, 500)}}
    assert native_parameters(full, {"binder_length": 80}, "pxdesign") == {"binder_length": 80}
    # The view the Planner was shown is optional; the table is the fallback.
    bare = {"native_parameters": narrowed["native_parameters"]}
    with pytest.raises(ValueError, match="state it explicitly"):
        native_parameters(bare, {"binder_length": 80}, "pxdesign")


def test_refinement_unit_decides_which_default_an_omitted_setting_runs(monkeypatch):
    monkeypatch.setenv("TREX_COMPLEXA_MCTS_DEFAULT", "paper_app_i4_v1")
    monkeypatch.setenv("TREX_COMPLEXA_REWARD_CONTRACT", "confidence_reward")
    # Omitted: the paper MCTS recipe fills greedy_percentage 5.
    assert omitted_parameter_values("complexa_mcts", {})["greedy_percentage"] == 5
    # An explicitly disabled refinement unit runs no recipe value: native official 1.
    assert omitted_parameter_values("complexa_mcts", {"refinement_algorithm": ""})["greedy_percentage"] == 1
    # Any other stated refinement member keeps the recipe for the omitted ones.
    for stated in ({"n_greedy_iters": 20}, {"enable_greedy_optimization": True}):
        omitted = omitted_parameter_values("complexa_mcts", stated)
        assert omitted["greedy_percentage"] == 5 and omitted["refinement_algorithm"] == "sequence_hallucination"
    cap = {"native_parameters": {"greedy_percentage": INT(1, 4), "refinement_algorithm": {"enum": ["", "sequence_hallucination"]}}}
    with pytest.raises(ValueError, match="greedy_percentage would run its default 5"):
        native_parameters(cap, {}, "complexa_mcts")
    assert native_parameters(cap, {"refinement_algorithm": ""}, "complexa_mcts") == {"refinement_algorithm": ""}
    monkeypatch.setenv("TREX_COMPLEXA_MCTS_DEFAULT", "native_generic")
    assert omitted_parameter_values("complexa_mcts", {})["greedy_percentage"] == 1


@pytest.fixture
def narrowed_campaign(bridge, monkeypatch):  # noqa: F811
    """A campaign snapshot whose ProteinMPNN receipt domain excludes the initial default 8."""
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    adapter, candidate, pdb = bridge
    adapter.ledger.charge_generation("g", cumulative_gpu_h=0, final=True, full_launch_evaluation=a5x_decision_rules())
    add_final(bridge)
    cap = {"executable": True, "requires_parent_pdb": True, "operator_id": "proteinmpnn_redesign_default",
           "lane_id": "redesign", "resource_class": "low", "runtime_bucket_id": "fixture",
           "native_parameters": {"num_seq_per_target": INT(1, 4)},
           "output_bound_semantics": {"kind": "qualified_exact_parameter_bound", "parameter": "num_seq_per_target",
                                      "default": 2},
           "omitted_parameter_defaults": view("proteinmpnn_redesign")}
    monkeypatch.setattr(runtime, "capabilities", lambda adapter: {"proteinmpnn_redesign": cap})
    adapter.config["campaign"] = {"observation_protocols": {"canonical_af2_target_aligned": {"kind": "af2_refold", "qualified": True}}}
    evidence = replace(_empty_evidence(), target_id=adapter.target.target_id, tick_id="campaign_tick")
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence, slots=2))
    return adapter, evidence, cap


def _hypothesis(evidence, suggestion):
    from trex.tests.fixtures.campaign_control import card
    value = card(evidence)
    value["proposals"][0]["config_delta"] = suggestion
    obj = {"abstain": False, "confidence": .5, "cards": [value], "rationale": "fixture"}
    assert _validate_schema(obj, allowed_evidence_refs={"evidence"}) == (True, "")
    return _materialize_cards(obj, target_id=evidence.target_id, tick_id=1)[0]


def test_card_build_and_dispatch_reject_an_omitted_default_outside_the_receipt(narrowed_campaign):
    adapter, evidence, cap = narrowed_campaign
    built, rejected = campaign_contract.build_with_rejections([_hypothesis(evidence, {})], evidence)
    assert built == [] and rejected[0].code == "native_parameter_invalid"
    assert "num_seq_per_target would run its default 8" in rejected[0].reason
    assert "state it explicitly" in rejected[0].reason
    built, rejected = campaign_contract.build_with_rejections([_hypothesis(evidence, {"num_seq_per_target": 4})], evidence)
    assert rejected == [] and built[0].config_delta["num_seq_per_target"] == 4
    # The dispatch-time recheck (control_actions) applies the same rule to a candidate built elsewhere.
    from trex.execution.control_actions import ActionRejected
    from trex.schemas import LaunchDecision
    from trex.tests.fixtures.campaign_control import action
    candidate = replace(built[0], candidate_id="omitted_" + built[0].candidate_id, config_delta={})
    before = adapter.ledger.read()
    with pytest.raises(ActionRejected) as excinfo:
        apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate],
                      decision_id="omitted_default",
                      selected_launches=[LaunchDecision("l:" + candidate.candidate_id, "t", candidate.candidate_id,
                                                        'selected', None, "fixture")])
    codes = [r.code for r in excinfo.value.all()]
    assert "native_parameter_invalid" in codes
    assert any("state it explicitly" in r.reason for r in excinfo.value.all())
    assert adapter.ledger.read() == before  # nothing partially applied


@pytest.mark.parametrize("family", ["pxdesign", "esmfold2_design", "new_generator"])
def test_delegated_length_is_resolved_before_native_validation(monkeypatch, family):
    from trex.length_policy import materialize_exact_length, exact_length_proposal_rule

    native = INT(10, 250)
    config = {"require_qualification": False, "campaign": {"capabilities": {family: {"execution_contract": {
        "length_domain": {"minimum": 60, "maximum": 110}}}}}}
    monkeypatch.setenv("TREX_BINDER_LENGTH_REQUEST", "[50,120]")
    monkeypatch.setenv("TREX_BINDER_LENGTH_LIMITS", "55,105")
    rule = exact_length_proposal_rule(family, config, "example", {}, native)
    assert rule["proposal_sampling_range"] == [60, 105]
    cap = {"native_parameters": {"binder_length": rule}}
    def resolve(values):
        delta = materialize_exact_length(values, rule, seed=1, proposal_key=["tick1", "H1", values])
        return native_parameters(cap, delta)["binder_length"]

    assert 60 <= resolve({}) == resolve({}) <= 105
    assert 60 <= resolve({"binder_length": [50, 65]}) <= 65
    assert resolve({"binder_length": 71}) == 71
    assert resolve({"binder_length": [71, 71]}) == 71
    for invalid in (True, None, 106, [20, 50], [80, 70], [60.0, 80]):
        with pytest.raises(ValueError):
            resolve({"binder_length": invalid})


@pytest.mark.parametrize("fixed_rule", [{"enum": [40]}, INT(40, 40)])
def test_operator_fixed_setting_is_recorded_before_ranking_and_not_repaired_at_admission(fixed_rule):
    cap = {"native_parameters": {"nsteps": fixed_rule},
           "omitted_parameter_defaults": {"nsteps": {"initial": 60}}}
    def propose(delta):
        return native_parameters(cap, delta, "rfd4_proteina", build_candidate=True)
    assert propose({}) == {"nsteps": 40}
    assert native_parameters(cap, propose({}), "rfd4_proteina") == {"nsteps": 40}
    with pytest.raises(ValueError):
        propose({"nsteps": 60})
    with pytest.raises(ValueError, match="state it explicitly"):
        native_parameters(cap, {}, "rfd4_proteina")
    cap["native_parameters"]["nsteps"] = {"enum": [40, 80]}
    with pytest.raises(ValueError, match="state it explicitly"):
        propose({})
    assert propose({"nsteps": 80}) == {"nsteps": 80}
    cap["native_parameters"]["nsteps"] = {"enum": [40, 60, 80]}
    assert propose({}) == {}


def test_narrowing_an_optional_setting_without_a_declared_default():
    from trex.methods.spec import ParameterDomain

    name = "weights_iptm_loss"
    bounds = {name: ParameterDomain("range", low=0.0, high=0.1)}
    def capability(low, high):
        rules = {name: {"type": "number", "minimum": low, "maximum": high}}
        runtime._require_untabled_overrides(rules, bounds, {})
        return {"native_parameters": rules}

    full = capability(0.0, 0.1)
    assert native_parameters(full, {}, "bindcraft2", build_candidate=True) == {}
    fixed = capability(0.08, 0.08)
    chosen = native_parameters(fixed, {}, "bindcraft2", build_candidate=True)
    assert chosen == {name: 0.08}
    assert native_parameters(fixed, chosen, "bindcraft2") == chosen
    with pytest.raises(ValueError, match="Missing qualified native parameter"):
        native_parameters(fixed, {}, "bindcraft2")
    with pytest.raises(ValueError, match="Missing qualified native parameter"):
        native_parameters(capability(0.08, 0.1), {}, "bindcraft2", build_candidate=True)


def test_new_generator_obeys_campaign_bounds_without_a_family_name_registration(monkeypatch):
    from types import SimpleNamespace
    from trex.methods.spec import ParameterDomain

    family = "example_generator"
    bounds = {"count": ParameterDomain("range", low=1, high=8, integer=True)}
    parameters = SimpleNamespace(native_api_source="manifest:trex.native-method.v1", search_bounds=bounds,
                                 start_values={"count": 2})
    rule = {"enum": [4]}
    method = SimpleNamespace(spec=SimpleNamespace(role="generator", parameters=parameters), lane_level=False,
                             snapshot_entry=lambda: {"executable": True, "native_parameters": {"count": rule}})
    monkeypatch.setattr("trex.methods.resolve.resolve_campaign",
                        lambda adapter: SimpleNamespace(configured=lambda: [(family, method)]))
    adapter = SimpleNamespace(config={}, target=SimpleNamespace(target_id="example"))
    cap = runtime.capabilities(adapter)[family]
    assert cap["omitted_parameter_defaults"]["count"]["initial"] == 2
    assert native_parameters(cap, {}, family, build_candidate=True) == {"count": 4}
    rule["enum"] = [2, 4]
    assert native_parameters(runtime.capabilities(adapter)[family], {}, family, build_candidate=True) == {}

"""Unambiguous representation repair without manufacturing scientific choices."""
from copy import deepcopy
import json

import pytest

from trex.output_compaction import normalize_planner
from trex.schemas import to_jsonable
from trex.tests.fixtures.campaign_control import bridge, campaign, card  # noqa: F401
from trex.tests.fixtures.output_contract_v2 import profile, planner_call


@pytest.mark.parametrize("mixture", [{}, {"exploit": .5, "rescue": .5}])
def test_unused_campaign_mixture_neither_validated_nor_filled(monkeypatch, mixture):
    from trex import supervisor, decision_rule_profiles, campaign_contract
    from trex.tests.fixtures.output_compaction import compact_output
    monkeypatch.setattr(decision_rule_profiles, "a5x_decision_rules", lambda: True)
    obj = compact_output("candidate")
    obj["mode_mixture"] = mixture
    obj["candidate_decisions"] = []
    ok, why = supervisor._validate_schema(obj, set(), require_explicit_trace=True)
    assert ok and why == ""
    assert obj["mode_mixture"] == mixture









@pytest.mark.parametrize("axis", ["pae", "rmsd", "binder_rmsd", "scrmsd", "native_ipae"])
def test_ambiguous_scope_alias_does_not_acquire_canonical_meaning(axis):
    obj = {"cards": [{"predicted_metric_changes": [{"axis": axis, "min_absolute_delta": .1}]}]}
    assert normalize_planner(obj)[0] == obj


@pytest.mark.parametrize("modes", [{"exploit": 1}, {"exploit": 0, "rescue": 0, "explore": 0},
                                    {"exploit": 10 ** 400, "rescue": 1, "explore": 1},
                                    {"exploit": -1, "rescue": 1, "explore": 1}])
def test_bad_ratios_never_become_uniform_or_missing_zero_modes(modes):
    obj = {"cards": [{"mode_affinity": modes}]}
    assert normalize_planner(obj)[0] == obj


def test_current_planner_output_identity_never_invents_missing_policy_or_observations():
    obj={'cards':[{'description':'Test a supported setting using measured outcomes.',
        'proposals':[{'method_family':'proteinmpnn_redesign','config_delta':{'sampling_temp':.237}}]}]}
    original=deepcopy(obj);result,receipt=normalize_planner(obj)
    assert result==obj==original and result is not obj
    assert not {'intent','requested_observations','comparison_refs','mode_affinity'} & result['cards'][0].keys()
    assert receipt['policy_defaults_applied']==receipt['semantic_preserving_changes']==[]


@pytest.mark.parametrize('retired',['mode_affinity','preserve_constraints','predicted_metric_changes'])
def test_removed_choice_fields_are_rejected_without_silent_conversion(campaign,monkeypatch,retired):
    _,evidence=campaign;value=card(evidence);value[retired]=[]
    before=deepcopy(value);out,raw,_=planner_call(profile(evidence),[value],monkeypatch)
    assert not out.cards and value==before and raw['cards'][0]==before

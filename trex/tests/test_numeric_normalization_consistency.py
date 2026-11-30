"""Numeric enums agree across compiler/registry/API boundaries without rewriting stored records."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest

from trex import campaign_contract
from trex.capability_registry import Capability, validate_config_delta
from trex.identity import digest
from trex.methods.capability import normalize_category
from trex.methods import official_defaults
from trex.methods.spec import ParameterDomain
from trex.record_reconstruction import _reconstruct
from trex.schemas import ActionCandidate, HypothesisCard, to_jsonable
from trex.tests.fixtures.candidate_hypothesis_runtime import DESCRIPTION
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401


def enum_capability(choices):
    return Capability(
        family="structure_refilter", default_operator_id="unused", default_lane_id="unused",
        default_cost_class=None, runtime_bucket_id="fixture", availability="available",
        allowed_params={"choice": choices},
    )


@pytest.mark.parametrize("choices,value,expected", [
    ([40, 60, 80], 80, 80),
    ([40, 60, 80], 80.0, 80),
    ([.25, .5, 1.0], 1, 1.0),
    ([.25, .5, 1.0], .5, .5),
    ([False, True], True, True),
    ([False, True], False, False),
    (["low", "medium"], "medium", "medium"),
    ([2**53, 2**53+1], 2**53+1, 2**53+1),
])
def test_declared_choice_type_agrees_at_all_enum_boundaries(choices, value, expected):
    values = {"choice": value}
    before = deepcopy(values)
    compiled = campaign_contract.native_parameters({"native_parameters": {"choice": {"enum": choices}}}, values)
    cap = enum_capability(choices)
    assert validate_config_delta(cap, values) == (True, [])
    assert ParameterDomain("enum", values=tuple(choices)).admits(value)
    for actual in (compiled["choice"], normalize_category(value, choices)):
        assert actual == expected and type(actual) is type(expected)
    assert values == before and type(values["choice"]) is type(value)
    assert compiled is not values


@pytest.mark.parametrize("choices,value", [
    ([40, 60, 80], 80.5),
    ([40, 60, 80], True),
    ([40, 60, 80], "80"),
    ([40, 60, 80], float("nan")),
    ([40, 60, 80], float("inf")),
    ([40, 60, 80], float("-inf")),
    ([False, True], 0),
    ([False, True], 1.0),
    ([1, 2], False),
    ([2**53+1], float(2**53+1)),
])
def test_invalid_numeric_choices_are_not_rounded_or_treated_as_booleans(choices, value):
    values = {"choice": value}
    cap = enum_capability(choices)
    with pytest.raises(ValueError):
        campaign_contract.native_parameters({"native_parameters": {"choice": {"enum": choices}}}, values)
    with pytest.raises(ValueError):
        normalize_category(value, choices)
    ok, reasons = validate_config_delta(cap, values)
    assert not ok and reasons
    assert not ParameterDomain("enum", values=tuple(choices)).admits(value)
    assert values["choice"] is value


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_nonfinite_enum_entries_cannot_authorize_nonfinite_values(value):
    # This protects a shared validation boundary even if a malformed declaration arrives.
    with pytest.raises(ValueError):
        normalize_category(value, [value])
    with pytest.raises(ValueError):
        campaign_contract.native_parameters({"native_parameters": {"choice": {"enum": [value]}}}, {"choice": value})
    with pytest.raises(ValueError, match="non-finite"):
        ParameterDomain("enum", values=(value,))


@pytest.mark.parametrize("value", [80.0, 80.5, True, "80", float("nan"), float("inf")])
def test_integer_range_compiler_contract_stays_strict(value):
    capability = {"native_parameters": {"count": {"type": "integer", "minimum": 1, "maximum": 100}}}
    assert campaign_contract.native_parameters(capability, {"count": 80}) == {"count": 80}
    with pytest.raises(ValueError):
        campaign_contract.native_parameters(capability, {"count": value})


def test_omitted_default_uses_same_enum_rule_without_expanding_selected_config():
    capability = {
        "native_parameters": {"nsteps": {"enum": [40, 60, 80]}},
        "omitted_parameter_defaults": {"nsteps": {"initial": 80.0, "official": 80.0}},
    }
    before = deepcopy(capability)
    assert campaign_contract.native_parameters(capability, {}, "rfd4_proteina") == {}
    assert capability == before and type(capability["omitted_parameter_defaults"]["nsteps"]["initial"]) is float
    narrowed = {**capability, "native_parameters": {"nsteps": {"enum": [40, 60]}}}
    with pytest.raises(ValueError, match="state it explicitly"):
        campaign_contract.native_parameters(narrowed, {}, "rfd4_proteina")


def test_qualified_default_containment_uses_same_numeric_enum_semantics(monkeypatch):
    table = {"nsteps": {"initial": 80.0, "official": 80.0, "source": "fixture declared default"}}
    monkeypatch.setattr(official_defaults, "parameters", lambda *args, **kwargs: table)
    assert official_defaults.containment_problems("enum_boundary_probe", {"nsteps": {"enum": [40, 60, 80]}}) == []
    problems = official_defaults.containment_problems("enum_boundary_probe", {"nsteps": {"enum": [40, 60]}})
    assert problems and all("outside the qualified domain" in problem for problem in problems)
    assert type(table["nsteps"]["initial"]) is float


@pytest.fixture
def rfd4_compiler(campaign):
    """Pinned RFD4 enum in the real compiler; synthetic availability is not native qualification."""
    adapter, evidence = campaign
    context = deepcopy(evidence.task_context)
    spec = json.loads((Path(__file__).resolve().parents[2] /
                       "plugins/trex-rfd4-proteina/src/trex_rfd4_proteina/method.json").read_text())
    context["capabilities"] = {"rfd4_proteina": {
        "executable": True, "requires_parent_pdb": False, "runtime_bucket_id": "fixture",
        "native_parameters": {"nsteps": {"enum": spec["parameters"]["nsteps"]["values"]}},
        "omitted_parameter_defaults": {},
    }}
    context["context_sha256"] = digest({key: value for key, value in context.items() if key != "context_sha256"})
    return adapter, replace(evidence, task_context=context)


def card_for(steps):
    return HypothesisCard(
        hypothesis_id="same-scientific-choice", tick_created=2, description=DESCRIPTION,
        evidence_refs=["evidence"], intent="evidence_acquisition", comparison_refs=[],
        proposals=[{"method_family": "rfd4_proteina", "config_delta": {"nsteps": steps}}],
        requested_observations=[{"request_id": "enum-canonical-control", "kind": "af2_refold",
                                 "protocol_id": "canonical_af2_target_aligned", "input_role": "generated_descendants"}],
    )


def test_full_compiler_normalizes_before_candidate_identity_and_preserves_proposal(rfd4_compiler):
    _, evidence = rfd4_compiler
    source_cards = [card_for(80), card_for(80.0)]
    before = [json.dumps(to_jsonable(card), sort_keys=True) for card in source_cards]
    candidates = []
    for card in source_cards:
        built, rejected = campaign_contract.build_with_rejections([card], evidence)
        assert rejected == [] and len(built) == 1
        candidates.extend(built)
    assert candidates[0].candidate_id == candidates[1].candidate_id
    assert candidates[0].config_delta == candidates[1].config_delta == {"nsteps": 80}
    assert all(type(candidate.config_delta["nsteps"]) is int for candidate in candidates)
    assert [json.dumps(to_jsonable(card), sort_keys=True) for card in source_cards] == before
    assert type(source_cards[1].proposals[0]["config_delta"]["nsteps"]) is float


def test_equivalent_proposals_make_one_candidate_after_normalization(rfd4_compiler):
    _, evidence = rfd4_compiler
    card = card_for(80)
    card.proposals.append({"method_family": "rfd4_proteina", "config_delta": {"nsteps": 80.0}})
    before = deepcopy(to_jsonable(card))
    built, rejected = campaign_contract.build_with_rejections([card], evidence)
    assert rejected == [] and len(built) == 1
    assert built[0].config_delta == {"nsteps": 80} and type(built[0].config_delta["nsteps"]) is int
    assert to_jsonable(card) == before
    assert type(card.proposals[1]["config_delta"]["nsteps"]) is float


def test_stored_current_candidate_values_and_identity_are_never_normalized_on_read():
    raw=to_jsonable(ActionCandidate('stored-current-numeric',[],None,'rfd4_proteina',{'nsteps':80.0}))
    before=json.dumps(raw,sort_keys=True);original_id,original_digest=raw['candidate_id'],digest(raw)
    restored=_reconstruct(ActionCandidate,raw)
    assert json.dumps(to_jsonable(restored),sort_keys=True)==before
    assert restored.candidate_id==original_id and digest(to_jsonable(restored))==original_digest
    assert type(restored.config_delta['nsteps']) is float

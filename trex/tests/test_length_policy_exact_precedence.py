"""One binder-length precedence for exact-length methods.

Search request source (campaign declaration, the target's own entry, ``d28_search_domain``) x
qualified receipt (declared as ``length_domain`` or as the exact method's ``binder_length`` rule,
silent, absent) x the candidate's exact length (inside, outside the search request, outside the
qualified domain, missing), for both exact-length methods (PXDesign always; ESMFold2-design under
the campaign goal profiles), through the controller's dispatch hook ``length_policy.dispatch_request``.
The target-frame profile chooses the exact length inside search request ∩ native ∩ qualified ∩ limits;
the structural profile treats the request as the initial default range and chooses the exact length
inside native ∩ qualified ∩ limits, still never clipped.
CPU only; the capability registry and the native API layer are stubbed (no plugin import).
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from trex import length_policy
from trex.length_policy import (D28_SOURCE, RECEIPT_NAME, LengthDomain, LengthPolicyError, dispatch_request,
                                launch_config_delta)

TARGET = "trimer_unlisted_fixture"
NATIVE = LengthDomain(10, 250, "plugin_manifest")
LIMITS = "80,150"  # execution.binder_length_limits of the campaign
EXACT_FAMILIES = ("pxdesign", "esmfold2_design")
# search kind -> (TREX_BINDER_LENGTH_REQUEST, per-target table, search range, search source)
SEARCH = {
    "campaign_declaration": (json.dumps({"default": [90, 140]}), {}, [90, 140],
                             "execution.binder_length_request[default]"),
    "per_target_table": ("", {TARGET: (85, 130)}, [85, 130], f"controller.LENGTHS_PER_TARGET[{TARGET}]"),
    "d28_search_domain": ("", {}, [80, 150], D28_SOURCE),
}
QUALIFIED_HI = 125
DECLARED = {
    "length_domain": {"length_domain": {"minimum": 70, "maximum": QUALIFIED_HI}},
    "binder_length_rule": {"native_parameters": {"binder_length": {
        "type": "integer", "minimum": 70, "maximum": QUALIFIED_HI, "required": True}}},
}
UNDECLARED = {
    "undeclared_in_receipt": {"native_parameters": {"num_samples": {"minimum": 1, "maximum": 4}}},
    "no_qualification_receipt_configured": None,
}


@pytest.fixture
def stubbed(monkeypatch):
    for name in ("TREX_CAMPAIGN_GOAL_PROFILE", "TREX_BINDER_LENGTH_REQUEST", "TREX_BINDER_LENGTH_LIMITS"):
        monkeypatch.delenv(name, raising=False)
    generator = SimpleNamespace(role="generator", requires_parent_pdb=False)
    monkeypatch.setattr("trex.capability_registry.default_registry",
                        lambda: SimpleNamespace(get=lambda family: generator))
    monkeypatch.setattr(length_policy, "native_api_domain", lambda family, registry=None: NATIVE)
    return monkeypatch


def _setup(monkeypatch, tmp_path, *, profile, search, family, receipt):
    if profile is not None:
        monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", profile)
    monkeypatch.setenv("TREX_BINDER_LENGTH_LIMITS", LIMITS)
    declaration, table, _, _ = SEARCH[search]
    if declaration:
        monkeypatch.setenv("TREX_BINDER_LENGTH_REQUEST", declaration)
    config = None
    if receipt is not None:
        path = tmp_path / f"{family}_qualification.json"
        path.write_text(json.dumps(receipt))
        config = {"campaign": {"capabilities": {family: {"qualification_receipt": str(path)}}}}
    return table, config


def _dispatch(family, delta, *, table, config):
    return dispatch_request(SimpleNamespace(method_family=family, config_delta=dict(delta)),
                            target_id=TARGET, table=table, tranche_config=config)


@pytest.mark.parametrize("receipt_form", sorted(DECLARED))
@pytest.mark.parametrize("search", sorted(SEARCH))
@pytest.mark.parametrize("family", EXACT_FAMILIES)
def test_exact_length_is_chosen_inside_search_request_and_declared_qualified_domain(
        stubbed, tmp_path, family, search, receipt_form):
    """Target-frame profile: the exact length is chosen inside search request ∩ native ∩ qualified ∩ limits."""
    table, config = _setup(stubbed, tmp_path, profile="target_frame_campaign", search=search, family=family,
                           receipt=DECLARED[receipt_form])
    _, _, (search_lo, search_hi), search_source = SEARCH[search]
    # Effective domain = search request ∩ native ∩ qualified ∩ campaign limits.
    effective = [max(search_lo, 70, 80), min(search_hi, QUALIFIED_HI, 150)]

    request = _dispatch(family, {"num_samples": 2, "binder_length": 100}, table=table, config=config)
    assert request.mode == "exact" and request.requested == (100, 100)
    receipt = request.receipt
    assert receipt["request_source"] == "candidate_exact"
    assert receipt["exact_choice"] == {"rule": "candidate_exact_request", "parameter": "binder_length",
                                       "from": effective, "chosen": 100}
    assert receipt["search_request"] == {"range": [search_lo, search_hi], "source": search_source,
                                         "request_source": search}
    assert receipt["exact_choice_domain"]["range"] == effective
    assert receipt["qualified_domain"]["range"] == [70, QUALIFIED_HI]
    assert receipt["campaign_search_domain"]["range"] == [80, 150]
    assert receipt["effective"]["range"] == [100, 100] and receipt["profile"] == "campaign"
    # ``d28_search_domain`` is recorded exactly when it is the search request the length was chosen in.
    assert ("d28_search_domain" in receipt) is (search == "d28_search_domain")
    if search == "d28_search_domain":
        assert receipt["d28_search_domain"]["target_specific_entry"] is False
    # The consumed choice travels as (L, L), not as a method setting; all of it is on disk.
    assert launch_config_delta({"num_samples": 2, "binder_length": 100}, request) == {"num_samples": 2}
    assert json.loads(request.write(tmp_path / "launch").read_text()) == json.loads(json.dumps(receipt))
    assert (tmp_path / "launch" / RECEIPT_NAME).is_file()

    # Inside the qualified domain but below every search request: never clipped up.
    with pytest.raises(LengthPolicyError, match="never clipped") as below:
        _dispatch(family, {"binder_length": 75}, table=table, config=config)
    assert search_source in str(below.value)
    # Inside every search request but above the qualified domain: never clipped down.
    with pytest.raises(LengthPolicyError, match="never clipped") as above:
        _dispatch(family, {"binder_length": 130}, table=table, config=config)
    assert "qualification_receipt" in str(above.value)
    # Missing: required parameter, no midpoint/seeded choice; the domain names the search source.
    with pytest.raises(LengthPolicyError, match="exact_length_required") as missing:
        _dispatch(family, {"num_samples": 2}, table=table, config=config)
    assert search_source in str(missing.value) and "binder_length" in str(missing.value)
    with pytest.raises(LengthPolicyError, match="integer"):
        _dispatch(family, {"binder_length": 100.0}, table=table, config=config)


@pytest.mark.parametrize("receipt_form", sorted(DECLARED))
@pytest.mark.parametrize("search", sorted(SEARCH))
@pytest.mark.parametrize("family", EXACT_FAMILIES)
def test_modern_exact_length_is_chosen_inside_the_search_space_and_declared_qualified_domain(
        stubbed, tmp_path, family, search, receipt_form):
    """Structural profile: the search request is the initial default, not a bound on the exact choice."""
    table, config = _setup(stubbed, tmp_path, profile="structural_campaign", search=search, family=family,
                           receipt=DECLARED[receipt_form])
    _, _, (search_lo, search_hi), search_source = SEARCH[search]
    # Effective domain = native ∩ qualified ∩ campaign limits (the search request is not a layer).
    effective = [max(10, 70, 80), min(250, QUALIFIED_HI, 150)]
    layers = ("plugin_manifest", "qualification_receipt", "execution.binder_length_limits")

    request = _dispatch(family, {"num_samples": 2, "binder_length": 100}, table=table, config=config)
    assert request.mode == "exact" and request.requested == (100, 100)
    receipt = request.receipt
    assert receipt["request_source"] == "candidate_exact" and receipt["exact_choice_rule"] == "search_space"
    assert receipt["exact_choice"] == {"rule": "candidate_exact_request", "parameter": "binder_length",
                                       "from": effective, "chosen": 100}
    # The initial-default request the choice was made beside stays recorded.
    assert receipt["search_request"] == {"range": [search_lo, search_hi], "source": search_source,
                                         "request_source": search}
    assert receipt["exact_choice_domain"]["range"] == effective
    assert all(layer in receipt["exact_choice_domain"]["source"] for layer in layers)
    assert receipt["qualified_domain"]["range"] == [70, QUALIFIED_HI]
    assert receipt["campaign_search_domain"]["range"] == [80, 150]
    assert receipt["effective"]["range"] == [100, 100] and receipt["profile"] == "campaign"
    assert launch_config_delta({"num_samples": 2, "binder_length": 100}, request) == {"num_samples": 2}
    assert json.loads(request.write(tmp_path / "launch").read_text()) == json.loads(json.dumps(receipt))

    # Below the search request but inside native ∩ qualified ∩ limits: admissible for the structural profile.
    below_request = _dispatch(family, {"binder_length": 80}, table=table, config=config)
    assert below_request.requested == (80, 80) and below_request.receipt["exact_choice"]["from"] == effective
    # Outside the search space is still never clipped: below the campaign limits ...
    with pytest.raises(LengthPolicyError, match="never clipped") as below:
        _dispatch(family, {"binder_length": 75}, table=table, config=config)
    assert "execution.binder_length_limits" in str(below.value)
    # ... and above the qualified domain.
    with pytest.raises(LengthPolicyError, match="never clipped") as above:
        _dispatch(family, {"binder_length": 130}, table=table, config=config)
    assert "qualification_receipt" in str(above.value)
    # Missing: required parameter, no midpoint/seeded choice; the domain names every search-space layer.
    with pytest.raises(LengthPolicyError, match="exact_length_required") as missing:
        _dispatch(family, {"num_samples": 2}, table=table, config=config)
    assert all(layer in str(missing.value) for layer in layers) and "binder_length" in str(missing.value)
    with pytest.raises(LengthPolicyError, match="integer"):
        _dispatch(family, {"binder_length": 100.0}, table=table, config=config)


@pytest.mark.parametrize("status", sorted(UNDECLARED))
@pytest.mark.parametrize("search", sorted(SEARCH))
@pytest.mark.parametrize("family", EXACT_FAMILIES)
def test_undeclared_qualified_domain_fails_closed_before_search_or_exact_length(
        stubbed, tmp_path, family, search, status):
    """The qualified domain comes first: neither ``d28_search_domain``, a declared request nor a valid exact length widens a silent receipt."""
    table, config = _setup(stubbed, tmp_path, profile="structural_campaign", search=search, family=family,
                           receipt=UNDECLARED[status])
    for delta in ({"binder_length": 100}, {}, {"binder_length": 75}):
        with pytest.raises(LengthPolicyError, match=f"^qualified_length_domain_{status}: {family}"):
            _dispatch(family, delta, table=table, config=config)


def test_qualified_domain_disjoint_from_search_request_fails_with_every_layer_named(stubbed, tmp_path):
    """Target-frame profile: the search request is a layer of the exact-length domain."""
    table, config = _setup(stubbed, tmp_path, profile="target_frame_campaign", search="campaign_declaration",
                           family="pxdesign", receipt={"length_domain": {"minimum": 60, "maximum": 85}})
    with pytest.raises(LengthPolicyError, match="empty_length_intersection") as error:
        _dispatch("pxdesign", {"binder_length": 80}, table=table, config=config)
    assert "execution.binder_length_request[default]=90..140" in str(error.value)
    assert "qualification_receipt.length_domain=60..85" in str(error.value)


def test_modern_qualified_domain_disjoint_from_search_space_fails_with_every_layer_named(stubbed, tmp_path):
    """Structural profile: the request is not a layer, but an empty native ∩ qualified ∩ limits still fails."""
    table, config = _setup(stubbed, tmp_path, profile="structural_campaign", search="campaign_declaration",
                           family="pxdesign", receipt={"length_domain": {"minimum": 60, "maximum": 85}})
    # The target-frame case above is admissible for the structural profile: 80 lies in native ∩ qualified ∩ limits = 80..85.
    assert _dispatch("pxdesign", {"binder_length": 80}, table=table, config=config).requested == (80, 80)
    table, config = _setup(stubbed, tmp_path, profile="structural_campaign", search="campaign_declaration",
                           family="pxdesign", receipt={"length_domain": {"minimum": 60, "maximum": 75}})
    with pytest.raises(LengthPolicyError, match="empty_length_intersection") as error:
        _dispatch("pxdesign", {"binder_length": 70}, table=table, config=config)
    assert "execution.binder_length_limits=80..150" in str(error.value)
    assert "qualification_receipt.length_domain=60..75" in str(error.value)
    assert "plugin_manifest=10..250" in str(error.value)

"""Pure target display unification; raw sources and native contracts stay intact."""
from copy import deepcopy
import json

import pytest

from trex.identity import digest
from trex.target_context_view import STANDARD_MEANING, canonical_target, normalize_context


def sources():
    profile = {"target_id": "target-A", "target_chains": ["A", "C"], "scope": "prepared_two_chains",
               "structure_sha256": "a" * 64, "sequence_sha256": "b" * 64,
               "mapping_sha256": "c" * 64,
               "residue_mapping": [{"pdb": ["A", 1, "", "ALA"], "canonical": 10}],
               "future_physical_field": {"keep": [None, False, 1.0]}}
    constraint = {"target_id": "target-A", "target_class": "receptor", "chain_ids": ["A", "C"],
                  "hotspots": ["A1", "C2"], "forbidden_surfaces": ["A3"], "assay_geometry": None,
                  "developability_filters": {"note": "recorded"}, "panel_size_K": 8,
                  "future_constraint_field": {"keep": [None, 0, True]}}
    conditioning = {"target_constraint": constraint, "target_constraint_sha256": digest(constraint),
                    "meaning": "Custom recorded source note.",
                    "future_conditioning_field": {"keep": [None, "exact"]}}
    return profile, conditioning


def exact(left, right):
    assert json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def test_one_flat_target_preserves_source_fields_and_distinct_hashes():
    profile, conditioning = sources()
    before = deepcopy((profile, conditioning))
    shown = canonical_target(profile, conditioning)
    assert shown["target_id"] == "target-A"
    assert shown["chain_ids"] == ["A", "C"] and "target_chains" not in shown
    assert "target_constraint" not in shown
    assert shown["conditioning_status"] == "recorded"
    assert shown["conditioning_meaning"] == conditioning["meaning"]
    assert shown["target_constraint_sha256"] == digest(conditioning["target_constraint"])
    assert shown["target_constraint_sha256"] != digest(shown)
    for field in ("structure_sha256", "sequence_sha256", "mapping_sha256", "scope", "residue_mapping",
                  "future_physical_field"):
        exact(shown[field], profile[field])
    for field, value in conditioning["target_constraint"].items():
        exact(shown[field], value)
    exact(shown["future_conditioning_field"], conditioning["future_conditioning_field"])
    exact([profile, conditioning], list(before))
    shown["hotspots"].append("A4")
    shown["residue_mapping"][0]["canonical"] = 99
    shown["future_conditioning_field"]["keep"].append("modified")
    exact([profile, conditioning], list(before))


def test_hash_is_original_constraint_even_when_chain_alias_is_normalized():
    profile, conditioning = sources()
    constraint = conditioning["target_constraint"]
    constraint["target_chains"] = constraint.pop("chain_ids")
    conditioning["target_constraint_sha256"] = digest(constraint)
    shown = canonical_target(profile, conditioning)
    assert shown["chain_ids"] == ["A", "C"] and "target_chains" not in shown
    assert shown["target_constraint_sha256"] == digest(constraint)


@pytest.mark.parametrize("bad", [None, "0" * 64, True, 1, [], {"value": "bad"}])
def test_supplied_hash_must_match_original_dictionary(bad):
    profile, conditioning = sources()
    conditioning["target_constraint_sha256"] = bad
    with pytest.raises(ValueError, match="target_constraint_sha256"):
        canonical_target(profile, conditioning)


def test_absent_hash_is_derived_only_from_supplied_actual_constraint():
    profile, conditioning = sources()
    del conditioning["target_constraint_sha256"]
    shown = canonical_target(profile, conditioning)
    assert shown["target_constraint_sha256"] == digest(conditioning["target_constraint"])
    assert "target_constraint_sha256" not in conditioning


@pytest.mark.parametrize("key,value", [("target_id", "target-B"), ("chain_ids", ["C", "A"]),
                                        ("chain_ids", ["A"]), ("chain_ids", None)])
def test_physical_and_actual_id_or_ordered_chains_cannot_disagree(key, value):
    profile, conditioning = sources()
    conditioning["target_constraint"][key] = value
    conditioning["target_constraint_sha256"] = digest(conditioning["target_constraint"])
    with pytest.raises(ValueError, match=key):
        canonical_target(profile, conditioning)


@pytest.mark.parametrize("first,second", [(True, 1), (1, 1.0), (False, 0),
                                          ({"nested": [1]}, {"nested": [1.0]}),
                                          ({"x": None}, {}), (["A", "C"], ["C", "A"])])
def test_all_collisions_are_type_sensitive_including_unknown_fields(first, second):
    profile, conditioning = sources()
    profile["new_collision"] = first
    conditioning["target_constraint"]["new_collision"] = second
    conditioning["target_constraint_sha256"] = digest(conditioning["target_constraint"])
    with pytest.raises(ValueError, match="new_collision"):
        canonical_target(profile, conditioning)


def test_equal_unknown_fields_merge_once_without_losing_values():
    profile, conditioning = sources()
    value = {"nested": [None, False, 1, 1.0]}
    profile["shared_unknown"] = deepcopy(value)
    conditioning["target_constraint"]["shared_unknown"] = deepcopy(value)
    conditioning["shared_unknown"] = deepcopy(value)
    conditioning["target_constraint_sha256"] = digest(conditioning["target_constraint"])
    shown = canonical_target(profile, conditioning)
    exact(shown["shared_unknown"], value)


@pytest.mark.parametrize("conditioning", [None, {}, {"target_constraint": None}])
def test_missing_historical_conditioning_is_explicit_without_invented_hotspots(conditioning):
    profile, _ = sources()
    shown = canonical_target(profile, conditioning)
    assert shown["conditioning_status"] == "unavailable"
    assert shown["chain_ids"] == profile["target_chains"]
    for field in ("hotspots", "forbidden_surfaces", "target_class", "developability_filters", "panel_size_K",
                  "target_constraint_sha256"):
        assert field not in shown
    exact(canonical_target(shown), shown)


def test_unavailable_conditioning_keeps_recorded_metadata_without_claiming_verification():
    profile, _ = sources()
    conditioning = {"target_constraint_sha256": "a" * 64, "meaning": "Legacy receipt only",
                    "unknown": {"keep": 1}}
    shown = canonical_target(profile, conditioning)
    assert shown["conditioning_status"] == "unavailable"
    assert shown["target_constraint_sha256"] == "a" * 64
    assert shown["conditioning_meaning"] == "Legacy receipt only"
    assert shown["unknown"] == {"keep": 1}
    assert "hotspots" not in shown


def test_unified_target_is_idempotent_with_or_without_original_sibling():
    profile, conditioning = sources()
    shown = canonical_target(profile, conditioning)
    exact(canonical_target(shown), shown)
    exact(canonical_target(shown, {}), shown)
    exact(canonical_target(shown, conditioning), shown)
    assert canonical_target(shown) is not shown


@pytest.mark.parametrize("profile", [{"chain_ids": ["A"], "target_chains": ["B"]},
                                      {"chain_ids": [1], "target_chains": [True]}])
def test_conflicting_chain_aliases_inside_one_source_are_rejected(profile):
    with pytest.raises(ValueError, match="chain_ids"):
        canonical_target(profile)


def test_target_profile_meaning_and_conditioning_meaning_keep_distinct_owners():
    profile, conditioning = sources()
    profile["meaning"] = "Physical profile meaning"
    shown = canonical_target(profile, conditioning)
    assert shown["meaning"] == profile["meaning"]
    assert shown["conditioning_meaning"] == conditioning["meaning"]


@pytest.mark.parametrize("where", ["profile", "constraint", "wrapper"])
def test_reserved_conditioning_meaning_collision_does_not_overwrite(where):
    profile, conditioning = sources()
    destination = profile if where == "profile" else conditioning["target_constraint"] if where == "constraint" else conditioning
    destination["conditioning_meaning"] = "Different meaning"
    conditioning["target_constraint_sha256"] = digest(conditioning["target_constraint"])
    with pytest.raises(ValueError, match="conditioning_meaning"):
        canonical_target(profile, conditioning)


@pytest.mark.parametrize("profile,conditioning", [([], None), ("bad", None), ({}, []), ({}, "bad"),
                                                   ({}, {"target_constraint": []}), ({}, {"target_constraint": "bad"})])
def test_malformed_sources_do_not_turn_into_empty_constraints(profile, conditioning):
    with pytest.raises(ValueError):
        canonical_target(profile, conditioning)


def test_long_authoritative_lists_and_unknown_fields_are_not_bounded_here():
    profile, conditioning = sources()
    constraint = conditioning["target_constraint"]
    constraint["hotspots"] = [f"A{i}" for i in range(1, 501)]
    constraint["forbidden_surfaces"] = [f"C{i}" for i in range(1, 501)]
    constraint["developability_filters"] = {f"rule_{i}": "recorded" for i in range(100)}
    constraint["future_rule"] = {"long": "x" * 2000}
    conditioning["target_constraint_sha256"] = digest(constraint)
    shown = canonical_target(profile, conditioning)
    for field in ("hotspots", "forbidden_surfaces", "developability_filters", "future_rule"):
        exact(shown[field], constraint[field])


def test_missing_profile_uses_only_known_actual_constraint_without_fabricated_physical_hashes():
    _, conditioning = sources()
    shown = canonical_target(None, conditioning)
    assert shown["hotspots"] == conditioning["target_constraint"]["hotspots"]
    assert shown["conditioning_status"] == "recorded"
    for field in ("structure_sha256", "sequence_sha256", "mapping_sha256", "scope"):
        assert field not in shown


def test_only_the_standard_generated_meaning_is_omitted():
    profile, conditioning = sources()
    conditioning["meaning"] = STANDARD_MEANING
    shown = canonical_target(profile, conditioning)
    assert "conditioning_meaning" not in shown
    conditioning["meaning"] = STANDARD_MEANING + " Additional custom qualification."
    assert canonical_target(profile, conditioning)["conditioning_meaning"] == conditioning["meaning"]


def test_normalize_context_preserves_other_members_and_raw_sources():
    profile, conditioning = sources()
    context = {"target": profile, "generation_conditioning": conditioning,
               "snapshot_id": "snapshot", "reviewed_priors": {"claim": "retained"},
               "unknown": {"value": [False, 0, 1.0]}}
    before = deepcopy(context)
    shown = normalize_context(context)
    assert "generation_conditioning" not in shown
    exact(shown["target"], canonical_target(profile, conditioning))
    exact(normalize_context(shown), shown)
    exact(context, before)
    shown["unknown"]["value"].append(7)
    exact(context, before)


def test_normalize_context_does_not_create_target_for_unrelated_historical_context():
    context = {"historical": {"keep": None}}
    exact(normalize_context(context), context)
    assert normalize_context(context) is not context


@pytest.mark.parametrize("status", [None, [], {}, True])
def test_conflicting_unknown_status_is_explicit_error(status):
    with pytest.raises(ValueError, match="conditioning_status"):
        canonical_target({"conditioning_status": status})


def _method_card(**extra):
    from trex.methods.spec import FrozenMap, MethodCard
    body = {"method_family": "fixture", "inputs": "Configured site from generation_conditioning.target_constraint; Δ θ",
            "mechanism": "Keep this custom note: λ", **extra}
    body["card_sha256"] = MethodCard("fixture", FrozenMap(body)).computed_sha256()
    return body


def _verify_card(card):
    from trex.methods.spec import FrozenMap, MethodCard
    MethodCard(card["method_family"], FrozenMap(card)).verify()


def test_displayed_method_inputs_use_target_and_keep_frozen_source_hashes():
    card = _method_card()
    context = {"method_cards": [card], "method_cards_sha256": "frozen-source-aggregate"}
    original = deepcopy(context)
    shown = normalize_context(context)
    displayed = shown["method_cards"][0]
    assert displayed["inputs"] == "Configured site from task_context.target; Δ θ"
    assert displayed["source_card_sha256"] == card["card_sha256"]
    assert displayed["card_sha256"] != card["card_sha256"]
    assert displayed["mechanism"] == card["mechanism"]
    assert shown["method_cards_sha256"] == context["method_cards_sha256"]
    _verify_card(displayed)
    exact(context, original)
    exact(normalize_context(shown), shown)
    # Non-ASCII JSON must match MethodCard, not the generic ensure_ascii=True digest.
    assert displayed["card_sha256"] != digest({k: v for k, v in displayed.items() if k != "card_sha256"})


def test_displayed_method_card_keeps_existing_source_without_additional_history_fields():
    card = _method_card(source_card_sha256="original-upstream-card")
    shown = normalize_context({"method_cards": [card]})["method_cards"][0]
    assert shown["source_card_sha256"] == "original-upstream-card"
    assert set(shown) == set(card)
    _verify_card(shown)
    exact(normalize_context({"method_cards": [shown]})["method_cards"][0], shown)


@pytest.mark.parametrize("cards", [None, {"stub": True}, [], [None, "custom"],
                                    [{"inputs": None}], [{"inputs": ["generation_conditioning.target_constraint"]}],
                                    [{"inputs": "unrelated input", "mechanism": "generation_conditioning.target_constraint"}]])
def test_unrelated_or_nonstring_method_card_fields_are_unchanged(cards):
    context = {"method_cards": cards}
    exact(normalize_context(context), context)


def test_displayed_method_card_without_original_hash_does_not_invent_source_hash():
    card = _method_card()
    del card["card_sha256"]
    shown = normalize_context({"method_cards": [card]})["method_cards"][0]
    assert "source_card_sha256" not in shown
    _verify_card(shown)
    assert "card_sha256" not in card


def test_unified_method_input_alias_keeps_original_description_identity():
    from trex.method_view import merge_method_view
    card = _method_card()
    context = {"method_cards": [card], "capabilities": {
        "fixture": {"executable": False, "unavailable_reason": "backend not configured"}}}
    original = deepcopy(context)
    first_target = merge_method_view(normalize_context(context))
    first_methods = normalize_context(merge_method_view(context))
    exact(first_target, first_methods)
    entry = first_methods["methods"]["fixture"]
    assert entry["inputs"] == "Configured site from task_context.target; Δ θ"
    assert entry["source_card_sha256"] == card["card_sha256"]
    assert "card_sha256" not in entry
    assert entry["executable"] is False
    exact(normalize_context(first_methods), first_methods)
    exact(context, original)

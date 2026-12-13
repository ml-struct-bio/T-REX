"""Private method presentation preserves native authority and specific meanings."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from trex.method_view import METHOD_DESCRIPTION_KEYS, description_fields, merge_method_view, method_entries

ROOT = Path(__file__).resolve().parents[2]
CARDS = [
    (doc["family"], variant, row)
    for path in sorted((ROOT / "trex/data/config/methods").glob("*.json"))
    for doc in [json.loads(path.read_text())]
    for variant, row in doc.get("variants", {}).items()
]


def card(family, variant="structural"):
    return json.loads((ROOT / "trex/data/config/methods" / (family + ".json")).read_text())["variants"][variant]


@pytest.mark.parametrize("family,variant,body", CARDS, ids=[f"{f}-{v}" for f, v, _ in CARDS])
def test_authored_cards_project_idempotently_without_raw_changes(family, variant, body):
    source = {"method_cards": [deepcopy(body)], "capabilities": {family: {"executable": False}}}
    raw = deepcopy(source)
    view = merge_method_view(source)
    entry = view["methods"][family]
    assert merge_method_view(view) == view and source == raw
    assert "method_cards" not in view and "capabilities" not in view
    assert "interpretation_limit" not in entry and "method_family" not in entry
    assert entry["executable"] is False and "card_sha256" not in entry
    assert entry["source_card_sha256"] == body.get("source_card_sha256", body["card_sha256"])
    assert {"mechanism", "outputs", "source_card_sha256"} <= set(METHOD_DESCRIPTION_KEYS)


def test_native_domains_and_raw_hash_binding_metadata_are_preserved():
    source = {"snapshot_id": "S17", "method_cards_sha256": "cards",
        "capability_snapshot_sha256": "runtime", "method_cards": [card("rfd4_proteina")],
        "capabilities": {"rfd4_proteina": {"executable": True, "requires_parent_pdb": False,
            "native_parameters": {"nsteps": {"enum": [40, 60, 80]}, "num_samples": [1, 64]},
            "scope": {"target_ids": ["T"]}}}}
    raw = deepcopy(source)
    view = merge_method_view(source)
    entry = view["methods"]["rfd4_proteina"]
    assert entry["native_parameters"] == raw["capabilities"]["rfd4_proteina"]["native_parameters"]
    assert entry["executable"] is True and entry["requires_parent_pdb"] is False
    assert view["method_cards_sha256"] == "cards" and view["capability_snapshot_sha256"] == "runtime"
    assert "affinity" not in entry["outputs"]
    entry["native_parameters"]["nsteps"]["enum"].append(100)
    assert source == raw


@pytest.mark.parametrize("available", [True, False])
def test_card_cannot_override_execution_contract(available):
    source = {"method_cards": [{"method_family": "custom", "mechanism": "A method",
        "executable": not available, "native_parameters": {"fake": [1, 2]}, "requires_parent_pdb": False}],
        "capabilities": {"custom": {"executable": available, "requires_parent_pdb": True,
            "native_parameters": {"actual": [3, 4]}}}}
    entry = method_entries(source)["custom"]
    assert entry["executable"] is available and entry["requires_parent_pdb"] is True
    assert entry["native_parameters"] == {"actual": [3, 4]}


def test_card_only_never_invents_permission_or_native_domain():
    entry = method_entries({"method_cards": [{"method_family": "custom", "mechanism": "A prior",
        "executable": True, "native_parameters": {"fake": [1, 2]}}]})["custom"]
    assert entry == {"mechanism": "A prior"}


def test_unknown_custom_text_is_retained_verbatim_in_outputs():
    text = "Use the custom evaluator's exact chain pairing."
    source = {"method_cards": [{"method_family": "custom", "outputs": "Observations",
                              "interpretation_limit": text}]}
    view = merge_method_view(source)
    assert view["methods"]["custom"]["outputs"] == "Observations " + text
    assert merge_method_view(view) == view


@pytest.mark.parametrize("family", ["complexa_beam", "complexa_best_of_n", "complexa_fk_steering", "complexa_mcts"])
def test_complexa_noise_meaning_moves_without_altering_parameter_values(family):
    params = {"sc_scale_noise": {"minimum": .05, "maximum": .5, "description": "Authored meaning."},
              "latent_noise_scale": {"enum": [.1, .2]}, "nsteps": {"minimum": 100, "maximum": 500}}
    source = {"method_cards": [card(family)], "capabilities": {family: {
        "native_parameters": deepcopy(params), "refinement_cost_model": {"known": "unchanged"}}}}
    raw = deepcopy(source)
    entry = method_entries(source)[family]
    for name, rule in params.items():
        assert {k: v for k, v in entry["native_parameters"][name].items() if k != "description"} == {
            k: v for k, v in rule.items() if k != "description"}
    assert entry["native_parameters"]["sc_scale_noise"]["description"].startswith("Authored meaning.")
    assert "backbone noise only" in entry["native_parameters"]["sc_scale_noise"]["description"]
    assert "local-latent noise" in entry["native_parameters"]["latent_noise_scale"]["description"]
    assert "refinement costs" in entry["outputs"]
    assert entry["refinement_cost_model"] == {"known": "unchanged"} and source == raw


def test_non_mapping_noise_rules_keep_values_and_receive_meaning_in_outputs():
    source = {"method_cards": [card("complexa_beam")], "capabilities": {
        "complexa_beam": {"native_parameters": {"sc_scale_noise": [.05, .5]}}}}
    entry = method_entries(source)["complexa_beam"]
    assert entry["native_parameters"] == {"sc_scale_noise": [.05, .5]}
    assert "sc_scale_noise: Changes backbone noise only." in entry["outputs"]
    assert "latent_noise_scale: Changes local-latent noise independently" in entry["outputs"]


def test_pxdesign_preserves_distinct_iptm_and_output_count_scopes():
    entry = method_entries({"method_cards": [card("pxdesign")]})["pxdesign"]
    assert "Raw diffusion samples differ from returned binders" in entry["outputs"]
    assert "ptx_iptm includes target-target interfaces" in entry["outputs"]
    assert "ptx_iptm_binder" in entry["outputs"] and "binder-chain pair ipTMs" in entry["outputs"]
    assert "affinity" not in entry["outputs"]


def test_bindcraft2_count_prose_does_not_replace_output_contract():
    source = {"method_cards": [card("bindcraft2")], "capabilities": {
        "bindcraft2": {"output_bound_semantics": {"native_goal": "accepted-count"}}}}
    entry = method_entries(source)["bindcraft2"]
    assert "Accepted-count goals are not output bounds" in entry["outputs"]
    assert entry["output_bound_semantics"] == {"native_goal": "accepted-count"}


def test_current_contract_replaces_stale_merged_availability():
    source = {"methods": {"custom": {"executable": True, "mechanism": "Prior", "native_parameters": {"old": [1, 2]}}},
        "capabilities": {"custom": {"executable": False, "unavailable_reason": "backend_missing", "native_parameters": {}}}}
    assert method_entries(source)["custom"] == {"executable": False, "mechanism": "Prior",
        "unavailable_reason": "backend_missing", "native_parameters": {}}


def test_exact_known_limit_and_unknown_addition():
    row = deepcopy(card("rfd4_proteina", "structural"))
    assert "canonical" not in method_entries({"method_cards": [row]})["rfd4_proteina"]["outputs"]
    row["interpretation_limit"] += " Keep the custom chain constraint."
    assert row["interpretation_limit"] in method_entries({"method_cards": [row]})["rfd4_proteina"]["outputs"]


@pytest.mark.parametrize("source", [None, [], "historical", {"other": ["retained"]}])
def test_unrelated_input_is_not_given_an_empty_collection(source):
    assert merge_method_view(source) == source


def test_unknown_descriptive_metadata_survives_without_execution_authority():
    source = {"method_cards": [{
        "method_family": "custom", "custom_fact": {"assumption": "Exact novel setup"},
        "runtime_evidence": {"invented": True}, "executable": True,
    }]}
    raw = deepcopy(source)
    view = merge_method_view(source)
    assert view["methods"]["custom"] == {"custom_fact": {"assumption": "Exact novel setup"}}
    view["methods"]["custom"]["custom_fact"]["assumption"] = "changed private view"
    assert source == raw


def test_description_projection_preserves_custom_facts_without_runtime_fields():
    entry = {"custom_fact": {"why": "important"}, "mechanism": "A method",
             "executable": False, "native_parameters": {"n": [1, 3]},
             "source_card_sha256": "source", "card_sha256": "not-a-combined-hash"}
    projected = description_fields(entry)
    assert projected == {"custom_fact": {"why": "important"}, "mechanism": "A method",
                         "source_card_sha256": "source"}
    projected["custom_fact"]["why"] = "changed"
    assert entry["custom_fact"]["why"] == "important"


def test_method_mechanisms_survive_compact_static_for_both_roles(monkeypatch):
    from trex import campaign_contract
    from trex.llm.context_packing import _compact_static
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    cards = campaign_contract.method_cards(['proteinmpnn_redesign', 'pxdesign'])
    context = merge_method_view({'method_cards': cards})
    for supervisor in (False, True):
        static = _compact_static({'task_context': context}, supervisor=supervisor)
        mpnn = static['task_context']['methods']['proteinmpnn_redesign']
        assert 'fixed parent backbone' in mpnn['mechanism']
        assert 'binder sequence variants' in mpnn['outputs']
        assert 'interpretation_limit' not in mpnn

"""Exact current names preserve native settings and evidence/source associations."""
from pathlib import Path
from copy import deepcopy
import json

_COMMON_EXECUTION = {"tranche_config_path": str(Path(__file__).resolve().parents[2] / "config/campaigns/structural.template.json")}

import pytest

from trex.backends.complexa import reward_filter_overrides
from trex.campaign.execution_policy import ExecutionConfig
from trex.diversity_profile import active_profile, thresholds
from trex.evidence.route_ledger import COLUMNS
from trex.identity import digest
from trex.llm.context_packing import pack_request
from trex.method_lookup_view import verified_lookup_row
from trex.observations.memory import _entry

ORIGIN = "10000000-0000-0000-0000-000000000001"
ROUTE_FIELDS = {
    "canonical_evaluation_admitted": "canonical_evaluation_admitted",
    "canonical_evaluation_complete_valid": "canonical_evaluation_complete_valid",
    "canonical_evaluation_incomplete": "canonical_evaluation_incomplete",
    "canonical_evaluation_failed_axes": "canonical_evaluation_failed_axes",
}


def ref(local_id):
    return {"archive_id": ORIGIN, "kind": "result", "local_id": local_id,
            "row_sha256": digest(local_id)}


def test_direct_current_diversity_matches_prepared_value_and_preserves_all_thresholds(monkeypatch):
    monkeypatch.setenv("TREX_STRUCTURAL_DIVERSITY_PROFILE", "tm_score_0_6")
    expected = (active_profile(), thresholds())
    monkeypatch.setenv("TREX_STRUCTURAL_DIVERSITY_PROFILE", "tm_score_0_6")
    assert (active_profile(), thresholds()) == expected
    assert expected == ("tm_score_0_6", {"su": .6, "collapse": .6, "near_miss_pool": .6,
                                         "structural_root": .6})
    authored = ExecutionConfig.parse({**_COMMON_EXECUTION, "structural_diversity_profile": "tm_score_0_6"})
    assert authored.environment()["TREX_STRUCTURAL_DIVERSITY_PROFILE"] == expected[0]


@pytest.mark.parametrize("value", ["tm_score_0_6_extra", "confidence_reward", "structural_campaign",
                                   "protenix_complex_prediction", "random_v1"])
def test_diversity_names_do_not_strip_suffixes_or_accept_other_contracts(monkeypatch, value):
    monkeypatch.setenv("TREX_STRUCTURAL_DIVERSITY_PROFILE", value)
    with pytest.raises(ValueError, match="Unknown structural diversity profile"):
        active_profile()


def test_direct_current_reward_matches_prepared_native_overrides_without_changing_signs(monkeypatch):
    delta = {"filter_samples_limit": 6, "reward_plddt_weight": .5, "reward_i_ptm_weight": .2,
             "reward_i_pae_weight": .3, "reward_avg_ipsae_weight": .4}
    original = deepcopy(delta)
    monkeypatch.setenv("TREX_COMPLEXA_REWARD_CONTRACT", "confidence_reward")
    expected = reward_filter_overrides(delta)
    monkeypatch.setenv("TREX_COMPLEXA_REWARD_CONTRACT", "confidence_reward")
    assert reward_filter_overrides(delta) == expected
    assert "++generation.filter.filter_samples_limit=6" in expected
    assert any(item.endswith("reward_weights.plddt=-0.5") for item in expected)
    assert any(item.endswith("reward_weights.i_ptm=-0.2") for item in expected)
    assert any(item.endswith("reward_weights.i_pae=0.3") for item in expected)
    assert any(item.endswith("reward_weights.avg_ipsae=0.4") for item in expected)
    assert delta == original
    authored = ExecutionConfig.parse({**_COMMON_EXECUTION, "complexa_reward_contract": "confidence_reward"})
    assert authored.environment()["TREX_COMPLEXA_REWARD_CONTRACT"] == "confidence_reward"


def test_legacy_raw_reward_contract_retains_its_original_weight_signs(monkeypatch):
    monkeypatch.setenv("TREX_COMPLEXA_REWARD_CONTRACT", "legacy_raw_v1")
    overrides = reward_filter_overrides({"reward_plddt_weight": .5, "reward_i_ptm_weight": .2})
    assert any(item.endswith("reward_weights.plddt=0.5") for item in overrides)
    assert any(item.endswith("reward_weights.i_ptm=0.2") for item in overrides)


@pytest.mark.parametrize("value", ["confidence_reward_extra", "tm_score_0_6", "structural_campaign",
                                   "protenix_complex_prediction", "random_v1"])
def test_reward_names_do_not_strip_suffixes_or_accept_other_contracts(monkeypatch, value):
    monkeypatch.setenv("TREX_COMPLEXA_REWARD_CONTRACT", value)
    with pytest.raises(ValueError, match="Unknown Complexa reward contract"):
        reward_filter_overrides({"reward_plddt_weight": .5})


def test_real_route_columns_are_readable_and_roundtrip_without_value_or_position_loss():
    row = list(range(len(COLUMNS)))
    source = {"evidence": {"route_ledger": {"columns": list(COLUMNS), "routes": {"route": row}}}}
    original, sha = deepcopy(source), digest(source)
    shown = json.loads(pack_request(source, "Review current facts.", max_bytes=270000)["validation_payload"])
    table = shown["evidence"]["route_ledger"]
    assert len(table["columns"]) == len(COLUMNS) and table["routes"]["route"] == row
    for field in ROUTE_FIELDS:
        assert field in table["columns"]
        assert table["routes"]["route"][table["columns"].index(field)] == row[COLUMNS.index(field)]
    assert deepcopy(shown) == source
    assert source == original and digest(source) == sha




def actual_observation_entry():
    source = ref("native-result")
    canonical = ref("canonical-result")
    record = {"observation_id": "path-observation", "kind": "af2_refold",
              "protocol_id": "canonical_af2_binder_aligned", "status": "complete", "input_ref": canonical,
              "frozen_input": {"source_ref": source}, "requests": []}
    linked = {digest(source): {"receipt_ref": canonical, "evaluation_key": "frozen-evaluation"}}
    inputs = (record, linked)
    original = deepcopy(inputs)
    entry = _entry(ORIGIN, record, None, {}, linked)
    assert inputs == original
    return entry, canonical


def test_real_observation_memory_path_names_the_same_exact_canonical_result():
    entry, canonical = actual_observation_entry()
    original, sha = deepcopy(entry), digest(entry)
    assert entry["requested_input"] == "af2_refold.result_ref"
    shown = deepcopy(entry)
    assert shown["requested_input"] == "af2_refold.result_ref"
    assert shown["af2_refold"]["result_ref"] == canonical
    assert shown["detail_ref"] == entry["detail_ref"]
    assert deepcopy(shown) == entry
    assert entry == original and digest(entry) == sha


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_actual_lookup_packing_keeps_path_and_source_binding(role):
    row, canonical = actual_observation_entry()
    lookup_ref = {"archive_id": ORIGIN, "kind": "receipt", "local_id": "lookup:path-observation",
                  "row_sha256": digest(row)}
    body = {"task_context": {"profile": "structural_campaign",
                "context_efficiency_profile": "shared_evidence", "snapshot_id": digest("snapshot"),
                "detail_refs": [lookup_ref]}, "context_expansions": [{"ref": lookup_ref, "row": row}]}
    original = deepcopy(body)
    packed = pack_request(body, "Review the exact requested input.", role=role, max_bytes=270000)
    shown = json.loads(packed["validation_payload"])["context_expansions"][0]
    assert shown["row"]["requested_input"] == "af2_refold.result_ref"
    assert shown["row"]["af2_refold"]["result_ref"] == canonical
    assert shown["ref"] == lookup_ref
    assert verified_lookup_row(shown, body["context_expansions"]) == shown["row"]
    assert packed["evidence_exposure"]["inventory_valid"]
    assert body == original


@pytest.mark.parametrize("value", ["af2_refold.result_ref.extra", "task_context.af2_refold.result_ref",
                                   "/source/canonical_L.result_ref", "af2_refold.metrics",
                                   "https://example.test/canonical_L.result_ref", "design_ref"])
def test_current_wire_does_not_rewrite_opaque_source_paths(value):
    source = {"observation_id": "O", "kind": "af2_refold", "requested_input": value}
    from trex.llm.context_packing import encode
    assert json.loads(encode(source))["requested_input"] == value


def test_unrecognized_context_raw_payloads_paths_and_typed_refs_are_unchanged():
    exact = {**ref("af2_refold.result_ref"), "requested_input": "af2_refold.result_ref"}
    unknown = {"requested_input": "af2_refold.result_ref", "kind": "custom_kind"}
    raw = {"observation_id": "O", "kind": "af2_refold", "requested_input": "af2_refold.result_ref"}
    source = {"target": {"chains": {"L": "AAAA", "R": "GGGG"}}, "raw_blob": raw,
              "unknown": unknown, "ref": exact}
    from trex.llm.context_packing import encode
    assert json.loads(encode(source)) == source



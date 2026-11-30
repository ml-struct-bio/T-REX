"""Exact presentation sharing; no archive/runtime/provider work."""
from copy import deepcopy
import json

import pytest

from trex.llm.decision_sharing import LEGEND, SHARED, expand, present

SEMANTICS = "Recorded executions retain their own measured settings, outcomes, cost and source. " * 12


def config():
    return {"requested_config": {f"setting_{i}": i for i in range(20)},
            "effective_config": {f"setting_{i}": i for i in range(20)},
            "scope": "recorded native overrides", "missing_is_unknown": None}


def history_row(*, parent="parent-A", amount=1):
    return {"family": "complexa_beam", "config": config(), "owned_su": amount,
            "native_gpu_h": 1.5, "canonical_evaluation_gpu_h": .2,
            "execution_scope": {"parent_ref": {"archive_id": "archive-A", "kind": "result",
                "local_id": parent, "row_sha256": "a" * 64}, "frozen_parent_sha256": "b" * 64},
            "new_field": {"keep": [None, False, 0, 1.0]}}


def sample():
    value = config()
    item = {"configuration": {"status": "recorded", "value": deepcopy(value)},
            "execution": {"worker_launch_key": "native-worker"},
            "outcomes": {"owned_su": 2}, "costs": {"native_gpu_h": 1.5},
            "failure": {"category": "oom", "execution": {
                "configuration_status": "recorded", "configuration": deepcopy(value),
                "launch_key": "failure-worker", "extra": None}}}
    row = history_row()
    columns = list(row) + ["operator_id"]
    return {"task_context": {"profile": "structural_campaign"},
            "evidence": {"execution_realization": {"work_records": {
                "selection_by_family": {"complexa_beam": {"semantics": SEMANTICS,
                    "counts": {"recent": 4, "failure": 4, "su": 4}},
                    "rfd4_proteina": {"semantics": SEMANTICS}}, "entries": [item]}},
                "route_ledger": {"columns": columns,
                    "routes": {"route::same": [*row.values(), None]}}},
            "candidates": [{"candidate_id": "C1", "config_delta": {"number": 1},
                "recorded_setup_history": {"route_id": "route::same", "status": "recorded",
                    "row": deepcopy(row), "source": "EvidenceSummary.route_ledger", "extra": None}}]}


def item(body):
    return body["evidence"]["execution_realization"]["work_records"]["entries"][0]


def history(body, index=0):
    return body["candidates"][index]["recorded_setup_history"]


def wire_size(body):
    return len(json.dumps(json.dumps(body, sort_keys=True, separators=(",", ":"))).encode())


def assert_exact(left, right):
    assert json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def test_all_three_share_exactly_and_preserve_inputs_metadata_and_identities():
    original = sample()
    before = deepcopy(original)
    shown, metadata = present(original)
    assert_exact(original, before)
    assert metadata["changed"] and len(metadata["changes"]) == 4
    assert metadata["saved_transmitted_bytes"] == wire_size(original) - wire_size(shown) > 0
    assert SHARED in shown and shown[SHARED]["meaning"] == LEGEND
    assert "semantics" not in shown["evidence"]["execution_realization"]["work_records"]["selection_by_family"]["complexa_beam"]
    assert "configuration" not in item(shown)["failure"]["execution"]
    assert item(shown)["failure"]["execution"]["launch_key"] == "failure-worker"
    assert "row" not in history(shown)
    assert history(shown)["row_ref"].startswith("input:evidence.route_ledger.routes.")
    assert "route_rows" not in shown[SHARED]
    assert_exact(expand(shown), before)
    assert_exact(shown, present(shown)[0])
    assert present(shown)[1]["changed"] is False
    restored = expand(shown)
    item(restored)["failure"]["execution"]["configuration"]["scope"] = "changed"
    assert item(original)["configuration"]["value"]["scope"] == "recorded native overrides"
    assert item(shown)["configuration"]["value"]["scope"] == "recorded native overrides"


@pytest.mark.parametrize("other", [True, 1.0, None, "1", {"other": 1}])
def test_numeric_types_missing_and_different_values_never_alias(other):
    original = sample()
    item(original)["configuration"]["value"]["typed"] = 1
    item(original)["failure"]["execution"]["configuration"]["typed"] = other
    shown, _ = present(original)
    assert "configuration" in item(shown)["failure"]["execution"]
    assert_exact(expand(shown), original)


@pytest.mark.parametrize("which,status", [("native", "missing"), ("native", "invalid"),
                                          ("failure", "missing"), ("failure", "conflicting")])
def test_only_both_recorded_configurations_share(which, status):
    original = sample()
    if which == "native":
        item(original)["configuration"]["status"] = status
    else:
        item(original)["failure"]["execution"]["configuration_status"] = status
    shown, _ = present(original)
    assert "configuration" in item(shown)["failure"]["execution"]
    assert_exact(expand(shown), original)


@pytest.mark.parametrize("value", [None, [], {}, False])
def test_unknown_or_short_configuration_keeps_original_literal(value):
    original = sample()
    item(original)["configuration"]["value"] = deepcopy(value)
    item(original)["failure"]["execution"]["configuration"] = deepcopy(value)
    shown, _ = present(original)
    assert "configuration" in item(shown)["failure"]["execution"]
    assert_exact(expand(shown), original)


def test_semantics_not_assumed_common_and_unknown_fields_are_preserved():
    original = sample()
    original["evidence"]["execution_realization"]["work_records"]["selection_by_family"]["other"] = {
        "semantics": SEMANTICS + "Different scope.", "new_metadata": {"keep": None}}
    shown, _ = present(original)
    assert shown["evidence"]["execution_realization"]["work_records"]["selection_by_family"]["other"]["semantics"].endswith("Different scope.")
    assert_exact(expand(shown), original)


def test_same_candidate_routes_share_one_off_ledger_mapping():
    original = sample()
    original["evidence"]["route_ledger"]["routes"] = {}
    original["candidates"].append(deepcopy(original["candidates"][0]))
    original["candidates"][1]["candidate_id"] = "C2"
    shown, _ = present(original)
    assert len(shown[SHARED]["route_rows"]) == 1
    assert history(shown)["row_ref"] == history(shown, 1)["row_ref"]
    assert_exact(expand(shown), original)


def test_single_off_ledger_history_stays_inline():
    original = sample()
    original["evidence"]["route_ledger"]["routes"] = {}
    shown, _ = present(original)
    assert "row" in history(shown) and "route_rows" not in shown[SHARED]
    assert_exact(expand(shown), original)


@pytest.mark.parametrize("difference", ["route_id", "parent_id", "parent_hash", "config", "number_type", "new_field"])
def test_route_sharing_requires_same_id_and_entire_typed_mapping(difference):
    original = sample()
    candidate = history(original)
    if difference == "route_id":
        candidate["route_id"] = "route::different"
    elif difference == "parent_id":
        candidate["row"]["execution_scope"]["parent_ref"]["local_id"] = "parent-B"
    elif difference == "parent_hash":
        candidate["row"]["execution_scope"]["parent_ref"]["row_sha256"] = "c" * 64
    elif difference == "config":
        candidate["row"]["config"]["effective_config"]["setting_1"] = 9
    elif difference == "number_type":
        candidate["row"]["owned_su"] = 1.0
    else:
        del candidate["row"]["new_field"]
    shown, _ = present(original)
    assert "row" in history(shown)
    assert_exact(expand(shown), original)


def test_same_id_conflicting_parent_histories_never_collapse_into_one_pool_entry():
    original = sample()
    original["evidence"]["route_ledger"]["routes"] = {}
    other = deepcopy(original["candidates"][0])
    other["recorded_setup_history"]["row"] = history_row(parent="parent-B")
    original["candidates"] += [deepcopy(original["candidates"][0]), other, deepcopy(other)]
    shown, _ = present(original)
    assert len(shown[SHARED]["route_rows"]) == 2
    assert history(shown)["row_ref"] == history(shown, 1)["row_ref"]
    assert history(shown, 2)["row_ref"] == history(shown, 3)["row_ref"]
    assert history(shown)["row_ref"] != history(shown, 2)["row_ref"]
    assert_exact(expand(shown), original)


@pytest.mark.parametrize("operator", [None, "historical-operator"])
def test_legacy_operator_presence_remains_exact(operator):
    original = sample()
    history(original)["row"]["operator_id"] = operator
    shown, _ = present(original)
    assert "row" in history(shown)  # Shown ledger normalizes empty operator only.
    assert_exact(expand(shown), original)


def test_column_reordering_and_retained_nonempty_operator_are_decoded_exactly():
    original = sample()
    history(original)["row"]["operator_id"] = "op"
    row = history(original)["row"]
    columns = list(reversed(row))
    original["evidence"]["route_ledger"] = {"columns": columns,
        "routes": {"route::same": [row[k] for k in columns]}}
    shown, _ = present(original)
    assert "row_ref" in history(shown)
    assert_exact(expand(shown), original)


def test_punctuation_in_real_family_and_route_keys_roundtrips_without_eval():
    original = sample()
    health = original["evidence"]["execution_realization"]["work_records"]["selection_by_family"]
    health['family.with[brackets]"'] = health.pop("complexa_beam")
    routes = original["evidence"]["route_ledger"]["routes"]
    rid = 'route::dot.["quoted"]'
    routes[rid] = routes.pop("route::same")
    history(original)["route_id"] = rid
    shown, _ = present(original)
    assert "row_ref" in history(shown)
    assert_exact(expand(shown), original)


@pytest.mark.parametrize("collision", ["shared", "semantics", "configuration", "route"])
def test_existing_reserved_fields_are_not_reinterpreted(collision):
    original = sample()
    if collision == "shared":
        original[SHARED] = {"historical": "unrelated"}
    elif collision == "semantics":
        original["evidence"]["execution_realization"]["work_records"]["selection_by_family"]["complexa_beam"]["semantics_ref"] = None
    elif collision == "configuration":
        item(original)["failure"]["execution"]["configuration_ref"] = "historical-reference"
    else:
        history(original)["row_ref"] = None
    shown, metadata = present(original)
    assert not metadata["changed"]
    assert_exact(shown, original)
    assert_exact(expand(shown), original)


def test_empty_historical_fields_and_raw_lookup_data_never_acquire_sharing():
    original = sample()
    original["context_expansions"] = [{"row": {"decision_shared": {"meaning": LEGEND},
        "semantics_ref": "unrelated", "recorded_setup_history": deepcopy(history(original))}}]
    original["candidates"].append({"candidate_id": "new", "recorded_setup_history": {"row": None}})
    original["evidence"]["execution_realization"].setdefault("by_family", {})["historical"] = {"recent_failures": []}
    shown, _ = present(original)
    assert shown["context_expansions"] == original["context_expansions"]
    assert_exact(expand(shown), original)


def test_noop_when_legend_cost_outweighs_savings():
    original = {"evidence": {"execution_realization": {"work_records": {"selection_by_family": {
        "a": {"semantics": "word" * 50}, "b": {"semantics": "word" * 50}}}}}}
    shown, metadata = present(original)
    assert not metadata["changed"] and SHARED not in shown
    assert_exact(shown, original)


@pytest.mark.parametrize("mutation", ["missing_semantics", "conflicting_semantics", "foreign_config",
                                      "conflicting_config", "unrecorded_config", "missing_route",
                                      "foreign_route", "conflicting_row", "bad_path"])
def test_generated_link_corruption_fails_instead_of_substituting_another_source(mutation):
    shown, _ = present(sample())
    if mutation == "missing_semantics":
        shown[SHARED]["execution_semantics"].clear()
    elif mutation == "conflicting_semantics":
        shown["evidence"]["execution_realization"]["work_records"]["selection_by_family"]["complexa_beam"]["semantics"] = "conflict"
    elif mutation == "foreign_config":
        item(shown)["failure"]["execution"]["configuration_ref"] = "input:evidence.route_ledger"
    elif mutation == "conflicting_config":
        item(shown)["failure"]["execution"]["configuration"] = {}
    elif mutation == "unrecorded_config":
        item(shown)["configuration"]["status"] = "missing"
    elif mutation == "missing_route":
        shown["evidence"]["route_ledger"]["routes"].clear()
    elif mutation == "foreign_route":
        history(shown)["route_id"] = "other-route"
    elif mutation == "conflicting_row":
        history(shown)["row"] = {}
    else:
        history(shown)["row_ref"] = "input:evidence.route_ledger.routes[true]"
    with pytest.raises(ValueError):
        expand(shown)


def test_packer_dict_subclass_keeps_side_metadata_and_shares_json_members():
    class Packed(dict):
        pass
    original = Packed(sample())
    original.static = {"sent_elsewhere": "preserved"}
    shown, metadata = present(original)
    assert metadata["changed"]
    assert isinstance(shown, Packed) and shown.static == original.static
    restored = expand(shown)
    assert isinstance(restored, Packed) and restored.static == original.static
    assert_exact(restored, original)


def parent_sample():
    from trex.identity import digest
    body=sample()
    ref={'archive_id':'parent-origin','kind':'result','local_id':'P1','row_sha256':'f'*64}
    metrics={'pLDDT':95.123456789,'iPAE':.16789012345,'binder_scRMSD':1.0123456789,'ipTM':.80123456789}
    parent={'ref':ref,'status':'recorded','family':'complexa_beam','metrics':metrics,
        'generating_setup':{'requested_config':{'beam_width':4}},'recorded_result_gpu_h':2.}
    body['evidence']['execution_realization']['work_records']['parents']={digest(ref):parent}
    body['task_context']['input_rows']=[{'ref':deepcopy(ref),'family':parent['family'],'metrics':deepcopy(metrics),
        'bins':{'root_generator_family':'complexa_beam'},'structural_progress':{'dominant_axis':'iPAE'},
        'display_reason':'protected_exact_parent'}]
    return body,digest(ref)


def test_parent_facts_have_one_wire_owner_and_exact_roundtrip():
    original,key=parent_sample();before=deepcopy(original)
    shown,metadata=present(original)
    row=shown['task_context']['input_rows'][0]
    assert row['parent_facts_ref']==key and 'family' not in row and 'metrics' not in row
    assert row['bins']==before['task_context']['input_rows'][0]['bins']
    assert row['structural_progress']==before['task_context']['input_rows'][0]['structural_progress']
    assert shown['evidence']['execution_realization']['work_records']['parents']==before['evidence']['execution_realization']['work_records']['parents']
    assert metadata['saved_transmitted_bytes']>0
    assert_exact(expand(shown),before);assert_exact(original,before)


@pytest.mark.parametrize('difference',['hash','archive','family','metric_type'])
def test_parent_sharing_never_conflates_revisions_or_measurement_types(difference):
    original,key=parent_sample();row=original['task_context']['input_rows'][0]
    if difference=='hash':row['ref']['row_sha256']='e'*64
    elif difference=='archive':row['ref']['archive_id']='other-origin'
    elif difference=='family':row['family']='other-family'
    else:row['metrics']['pLDDT']=True
    shown,_=present(original)
    assert 'parent_facts_ref' not in shown['task_context']['input_rows'][0]
    assert_exact(expand(shown),original)


@pytest.mark.parametrize('corruption',['missing_parent','foreign_ref','conflicting_value'])
def test_parent_wire_link_corruption_is_rejected(corruption):
    original,key=parent_sample();shown,_=present(original)
    if corruption=='missing_parent':shown['evidence']['execution_realization']['work_records']['parents'].clear()
    elif corruption=='foreign_ref':shown['task_context']['input_rows'][0]['ref']['archive_id']='other'
    else:shown['task_context']['input_rows'][0]['metrics']={}
    with pytest.raises(ValueError,match='parent facts'):expand(shown)

"""Unified method paths preserve static descriptions and current execution state."""
from copy import deepcopy
import json

import pytest

from trex.llm import context_packing as packing
from trex.method_view import merge_method_view

FAMILY = "rfd4_proteina"


def body(role="planner", *, executable=True):
    value = {"task_context": {
        "profile": "structural_campaign",
        "summary_ref": {"archive_id": "a", "kind": "evidence", "local_id": "E1", "row_sha256": "s" * 64},
        "method_cards": [{"method_family": FAMILY, "role": "generator",
            "inputs": "Mapped target and hotspots", "outputs": "Complexes and sequences",
            "mechanism": "Co-design structure and sequence.", "card_sha256": "c" * 64,
            "interpretation_limit": "Preserve target identity; native geometry is not confidence or affinity and requires canonical L."}],
        "capabilities": {FAMILY: {"executable": executable, "requires_parent_pdb": False,
            "native_parameters": {"nsteps": {"enum": [40, 60, 80]}},
            "output_bound_semantics": {"kind": "requested_outputs", "parameter": "num_samples"},
            "scope": {"conditioning": "mapped_target"}, "limitations": ["Synthetic limitation."]}}}}
    if role == "supervisor":
        value["candidates"] = []
    return value


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("executable", [True, False])
@pytest.mark.parametrize("compact", [False, True])
def test_static_live_fields_reconstruct_without_duplicates(role, executable, compact):
    source = body(role, executable=executable)
    original = deepcopy(source)
    expected = merge_method_view(source["task_context"])["methods"][FAMILY]
    out = packing._fresh(source, "system", role)
    live, static = out["task_context"], out.static["task_context"]
    assert "method_cards" not in live and "capabilities" not in live
    assert "method_cards" not in static and "capabilities" not in static
    assert not set(live["methods"][FAMILY]).intersection(static["methods"][FAMILY])
    assert live["methods"][FAMILY]["executable"] is executable
    assert "executable" not in static["methods"][FAMILY]
    assert "native_parameters" not in static["methods"][FAMILY]
    if compact:
        assert packing._static_compact(out)
    shown = json.loads(packing.effective_payload(out))["task_context"]["methods"][FAMILY]
    for key in ("role", "mechanism", "inputs", "outputs", "executable", "requires_parent_pdb",
                "native_parameters", "output_bound_semantics"):
        assert shown[key] == expected[key]
    if not compact:
        assert shown["scope"] == expected["scope"]
    assert "interpretation_limit" not in shown
    assert source == original


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_availability_and_domains_are_not_cached_in_static(role):
    first, later = body(role, executable=False), body(role)
    later["task_context"]["capabilities"][FAMILY]["native_parameters"]["nsteps"]["enum"] = [60]
    a, b = packing._fresh(first, "system", role), packing._fresh(later, "system", role)
    assert a.static == b.static
    assert a["task_context"]["methods"][FAMILY]["executable"] is False
    assert b["task_context"]["methods"][FAMILY]["executable"] is True
    assert a["task_context"]["methods"][FAMILY]["native_parameters"]["nsteps"]["enum"] == [40, 60, 80]
    assert b["task_context"]["methods"][FAMILY]["native_parameters"]["nsteps"]["enum"] == [60]


@pytest.mark.parametrize("executable", [True, False])
def test_description_stubs_preserve_contract_and_output_meanings(executable):
    context = merge_method_view(body(executable=executable)["task_context"])
    out = {"task_context": context}
    before = deepcopy(context["methods"][FAMILY])
    assert packing._card_stubs(False)(out)
    shown = context["methods"][FAMILY]
    for key in ("executable", "native_parameters", "requires_parent_pdb", "inputs",
                "outputs", "output_bound_semantics", "source_card_sha256"):
        assert shown[key] == before[key]


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_emergency_keeps_method_contract_and_required_meanings(role):
    out = packing._fresh(body(role), "system", role)
    packing._static_compact(out)
    out["task_context"]["presentation"] = {"form": "packed_core"}
    out["task_context"]["oversized_unknown_member"] = {"text": "x" * 4096}
    before = deepcopy(out["task_context"]["methods"])
    assert packing._core_emergency(out)
    assert out["task_context"]["methods"] == before
    assert out["task_context"]["oversized_unknown_member"]["omitted_by_packing"]
    shown = json.loads(packing.effective_payload(out))["task_context"]
    assert shown["methods"][FAMILY]["outputs"] == "Complexes and sequences"
    assert shown["methods"][FAMILY]["native_parameters"]["nsteps"]["enum"] == [40, 60, 80]
    assert "method_cards" not in shown and "capabilities" not in shown


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_actual_request_uses_unified_paths(role):
    request = packing.pack_request(body(role), "system", max_bytes=10 ** 7, role=role)
    shown = json.loads(request["validation_payload"])["task_context"]
    assert shown["methods"][FAMILY]["executable"] is True
    assert shown["methods"][FAMILY]["native_parameters"]["nsteps"]["enum"] == [40, 60, 80]
    assert "method_cards" not in shown and "capabilities" not in shown
    assert request["receipt"].get("unclassified_paths", []) == []


def leaf_paths(value, prefix=()):
    if not isinstance(value, dict):
        return {prefix}
    return {path for key, item in value.items() for path in leaf_paths(item, (*prefix, key))}


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("tier", ["full", "compact", "core", "emergency"])
def test_parameter_description_has_one_owner_and_rejoins_exact_rule(role, tier):
    source = body(role)
    meaning = "Number of integration steps."
    source["task_context"]["capabilities"][FAMILY]["native_parameters"]["nsteps"]["description"] = meaning
    original = deepcopy(source)
    out = packing._fresh(source, "system", role)
    live = out["task_context"]["methods"][FAMILY]["native_parameters"]["nsteps"]
    fixed = out.static["task_context"]["methods"][FAMILY]["native_parameters"]["nsteps"]
    assert "description" not in live and fixed == {"description": meaning}
    assert live["enum"] == [40, 60, 80] and "enum" not in fixed
    if tier in {"compact", "core", "emergency"}:
        packing._static_compact(out)
    if tier in {"core", "emergency"}:
        packing._core_task_context(out)
    if tier == "emergency":
        out["task_context"]["oversized_unknown_member"] = {"text": "x" * 4096}
        packing._core_emergency(out)
    live_fields = leaf_paths(out["task_context"]["methods"][FAMILY])
    fixed_fields = leaf_paths(out.static["task_context"]["methods"][FAMILY])
    assert live_fields.isdisjoint(fixed_fields)
    effective = json.loads(packing.effective_payload(out))["task_context"]["methods"][FAMILY]
    assert effective["native_parameters"]["nsteps"]["description"] == meaning
    if role == "planner" or tier in {"full", "compact"}:
        assert effective["native_parameters"]["nsteps"]["enum"] == [40, 60, 80]
    wire = packing.system_prompt_of(out) + packing.encode(out)
    assert wire.count(meaning) == 1
    assert source == original


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_hashless_legacy_card_alias_is_not_mislabeled_as_original_hash(role):
    source = body(role)
    card = source["task_context"]["method_cards"][0]
    card.pop("card_sha256")
    card["inputs"] = "mapped generation_conditioning.target_constraint"
    original = deepcopy(source)
    out = packing._fresh(source, "system", role)
    shown = json.loads(packing.effective_payload(out))["task_context"]["methods"][FAMILY]
    assert shown["inputs"] == "mapped task_context.target"
    assert "source_card_sha256" not in shown
    assert "card_sha256" not in shown
    assert source == original

"""Public observation labels preserve source identities and quantitative evidence."""
from copy import deepcopy
import json

import pytest

from trex.identity import digest
from trex.method_lookup_view import project_expansions
from trex.llm import context_packing as packing

ORIGIN = "10000000-0000-0000-0000-000000000001"
PROTOCOL = "protenix_complex_prediction"
PUBLIC_PROTOCOL = "protenix_complex_prediction"


def exact_ref(kind="result"):
    return {"archive_id": ORIGIN, "kind": kind, "local_id": "canonical_evaluation_ref:source", "row_sha256": "b" * 64}


def observation():
    return {"observation_id": "O1", "kind": "complex_prediction", "protocol_id": PROTOCOL,
        "canonical_evaluation_ref": exact_ref(), "canonical_evaluation_class": "strict", "pose_support": "support", "pose_label": "raw",
        "af2_refold": {"status": "complete", "result_ref": exact_ref(), "canonical_evaluation_class": "strict",
                        "metrics": {"pLDDT": 92.123456789}},
        "complex_prediction": {"samples": [{"seed": 0, "binder_ca_rmsd_after_target_fit_A": 1.23456789}],
              "per_chain_confidence": {"L": 91.25, "R": 82.5},
              "models": {"canonical_af2": "support", "esmfold2_full": "support"}},
        "chain_map": {"target_chains": ["L"], "binder_chain": "R"},
        "receipt": {"path": "/source/structural_R_protenix_v1.json", "sha256": "a" * 64}}


def test_observation_fields_and_values_are_public_without_changing_source():
    source = observation(); original = deepcopy(source)
    shown = json.loads(packing.encode(source))
    assert shown["kind"] == "complex_prediction" and shown["protocol_id"] == PUBLIC_PROTOCOL
    assert shown["canonical_evaluation_ref"] == source["canonical_evaluation_ref"]
    assert shown["canonical_evaluation_class"] == "strict" and shown["pose_support"] == "support"
    assert shown["af2_refold"]["metrics"] == source["af2_refold"]["metrics"]
    assert shown["complex_prediction"]["samples"] == source["complex_prediction"]["samples"]
    assert shown["complex_prediction"]["per_chain_confidence"] == {"L": 91.25, "R": 82.5}
    assert shown["complex_prediction"]["models"]["canonical_af2"] == "support"
    assert shown["chain_map"] == source["chain_map"] and shown["receipt"] == source["receipt"]
    assert deepcopy(shown) == source
    assert deepcopy(shown) == shown and source == original


def test_target_species_chains_and_record_ids_are_never_relabelled():
    source = {"target": {"kind": 'mouse_refold', "chain_sequences": {"L": "AAAA", "R": "GGGG"}},
              "other": {"kind": 'mouse_refold', "L": 1, "R": 2}, "ref": exact_ref()}
    assert json.loads(packing.encode(source)) == source


@pytest.mark.parametrize("executable", [True, False])
def test_single_protocol_map_retains_available_and_unavailable_metadata(executable):
    source = {PROTOCOL: {"protocol_id": PROTOCOL, "kind": "complex_prediction", "executable": executable,
                         "input_forms": ["existing_design"], "reason": None if executable else "missing_backend",
                         "observation_card": {"sample_count": 4, "seed": 0}}}
    shown = json.loads(packing.encode(source))
    row = shown[PUBLIC_PROTOCOL]
    assert row["executable"] is executable
    assert row["reason"] == source[PROTOCOL]["reason"]
    assert row["input_forms"] == ["existing_design"]
    assert row["observation_card"] == source[PROTOCOL]["observation_card"]
    assert deepcopy(shown) == source




def test_summary_kind_counts_and_design_collection_keep_exact_numbers():
    source = {"advisory_observation_summary": {"kinds": {"complex_prediction": {"observations": 7},
              "mouse_refold": {"observations": 3}}}, "advisory_prediction_designs": {"total": 12, "items": [observation()]}}
    shown = json.loads(packing.encode(source))
    assert shown["advisory_observation_summary"]["kinds"]["complex_prediction"]["observations"] == 7
    assert shown["advisory_observation_summary"]["kinds"]["mouse_refold"]["observations"] == 3
    assert shown["advisory_prediction_designs"]["total"] == 12
    assert deepcopy(shown) == source


def test_unknown_blobs_and_raw_lookup_rows_are_not_rewritten_by_encoder():
    unknown = {"protocol_id": PROTOCOL, "pose_support": "support", "profile": "structural_campaign"}
    assert json.loads(packing.encode(unknown)) == unknown
    source = {"task_context": {"profile": "structural_campaign"}, "context_expansions": [unknown]}
    shown = json.loads(packing.encode(source))
    assert shown["task_context"]["profile"] == "structural_campaign"
    assert shown["context_expansions"] == [unknown]


def test_hash_verified_late_observation_display_preserves_raw_reference_and_hash():
    row = observation(); ref = {**exact_ref("receipt"), "row_sha256": digest(row)}
    source = {"context_expansions": [{"ref": ref, "row": row}]}; original = deepcopy(source)
    shown = project_expansions(source)
    entry = shown["context_expansions"][0]
    assert entry["ref"] == ref
    assert entry["row"]["protocol_id"] == PUBLIC_PROTOCOL
    assert entry["row"]["canonical_evaluation_ref"] == row["canonical_evaluation_ref"]
    assert entry["row_projection"]["source_row_sha256"] == digest(row)
    assert source == original and project_expansions(shown) == shown


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_public_profile_does_not_change_private_packing_or_numeric_refs(role):
    source = {"task_context": {"profile": "structural_campaign", "summary_ref": exact_ref("evidence"),
              "observation_protocols": {PROTOCOL: {"kind": "complex_prediction", "executable": False,
                 "reason": "missing_backend", "input_forms": ["existing_design"]}},
              "input_rows": [{"ref": exact_ref(), "bins": {"canonical_evaluation_class": "strict"},
                              "metrics": {"pLDDT": 92.123456789}}]}}
    if role == "supervisor":
        source["candidates"] = []
    original = deepcopy(source)
    out = packing._fresh(source, "system", role)
    assert out["task_context"]["profile"] == "structural_campaign"
    assert out["task_context"]["input_rows"][0]["bins"]["canonical_evaluation_class"] == "strict"
    shown = json.loads(packing.effective_payload(out))["task_context"]
    assert shown["profile"] == "structural_campaign"
    assert shown["input_rows"][0]["bins"]["canonical_evaluation_class"] == "strict"
    assert shown["input_rows"][0]["metrics"] == source["task_context"]["input_rows"][0]["metrics"]
    assert shown["input_rows"][0]["ref"] == exact_ref()
    assert shown["observation_protocols"][PUBLIC_PROTOCOL]["reason"] == "missing_backend"
    assert source == original



def test_static_hash_and_transmitted_hash_bind_exact_public_json():
    source = {"task_context": {"profile": "structural_campaign", "summary_ref": exact_ref("evidence"),
              "methods": {"rfd4_proteina": {"role": "generator", "mechanism": "Generate structures.",
                "inputs": "mapped target", "outputs": "complexes", "executable": True,
                "scope": {"observation_profile": "canonical_af2_binder_aligned"},
                "native_parameters": {"nsteps": {"enum": [40, 60, 80]}}}}},
              "evidence": {"recent_ticks_history": {"items": ["x" * 5000] * 10, "total": 10}}}
    request = packing.pack_request(source, "system", max_bytes=10000)
    shown = json.loads(request["payload"])
    marker = shown["task_context"][packing.STATIC_KEY]
    static = json.loads(request["system"].rsplit("\n", 1)[-1])
    assert marker["sha256"] == digest(static) == request["receipt"]["layout"]["static"]["sha256"]
    assert marker["sha256"] in request["system"]
    assert request["receipt"]["transmitted_sha256"] == digest(shown)
    assert packing.request_bytes(request["system"], request["payload"]) == request["receipt"]["request_bytes"]
    assert "unavailable_observation_protocols" not in json.loads(request["validation_payload"])["task_context"]


@pytest.mark.parametrize("valid", [True, False])
def test_observation_protocol_page_binds_source_page_and_preserves_state(valid):
    from trex.evidence_pages import project_page, verify_page
    row = {"observation_protocols": {PROTOCOL: {"kind": "complex_prediction", "executable": False,
                                               "reason": "missing_backend"}}}
    request = {"ref": {**exact_ref("receipt"), "row_sha256": digest(row)},
               "field": "observation_protocols", "offset": 0, "limit": 1}
    snapshot = digest("current snapshot")
    page = project_page(snapshot, request, row)
    original = deepcopy((row, request))
    if not valid:
        page["data"][PROTOCOL]["executable"] = True
        with pytest.raises(ValueError, match="payload hash"):
            verify_page(page, snapshot, request)
    else:
        verify_page(page, snapshot, request)
        assert page["data"] == row["observation_protocols"]
        assert page["request"] == request and page["complete_record"] is False
        assert page["page_sha256"] == digest({k: v for k, v in page.items() if k != "page_sha256"})
    assert (row, request) == original




def test_af2_scoring_preset_namespace_is_distinct_from_observation_kind():
    source = {"scoring_protocol_id": "af2_refold", "observation_kind": "af2_refold",
              "by_scoring_protocol": {"af2_refold": {"count": 3}}}
    shown = json.loads(packing.encode(source))
    assert shown["scoring_protocol_id"] == "af2_refold"
    assert shown["observation_kind"] == "af2_refold"
    assert shown["by_scoring_protocol"]["af2_refold"]["count"] == 3
    assert deepcopy(shown) == source
    assert deepcopy({"meaning": "af2_refold is ambiguous without a field namespace."})["meaning"] == "af2_refold is ambiguous without a field namespace."


def test_prose_path_spans_markdown_filenames_and_official_versions_stay_exact():
    paths = ("config/llm_profiles/opus5_32k_medium_v1.json",
             "https://example.org/opus5_32k_medium_v1.json",
             "[opus5_32k_medium_v1.json](../config/opus5_32k_medium_v1.json)")
    source = {"meaning": "Source " + "; ".join(paths) + "; plain opus5_32k_medium; model_1_multimer_v3; RFD4 v0.0.3; chain L and chain R."}
    text = json.loads(packing.encode(source))["meaning"]
    for path in paths:
        assert path in text
    assert "plain opus5_32k_medium;" in text
    assert "model_1_multimer_v3" in text and "RFD4 v0.0.3" in text
    assert "chain L and chain R" in text


def test_recorded_setup_aliases_do_not_change_original_identity_or_native_numbers():
    source = {"recorded_setup_history": {"meaning": "Actual recorded setup.",
        "recorded_setup_id": "setup-A", "recorded_setup_sha256": "f" * 64,
        "source_ref": exact_ref("candidate"),
        "config_delta": {"af2_protocol": "af2_refold", "num_recycles": 3,
                         "raw_blob": {"protocol_id": PROTOCOL}}}}
    shown = json.loads(packing.encode(source))["recorded_setup_history"]
    assert shown["recorded_setup_id"] == "setup-A" and shown["recorded_setup_sha256"] == "f" * 64
    assert shown["source_ref"] == source["recorded_setup_history"]["source_ref"]
    assert shown["config_delta"]["af2_protocol"] == "af2_refold"
    assert shown["config_delta"]["num_recycles"] == 3
    assert shown["config_delta"]["raw_blob"] == {"protocol_id": PROTOCOL}
    assert shown["meaning"] == source["recorded_setup_history"]["meaning"]






@pytest.mark.parametrize("profile", ["target_frame_campaign", "structural_campaign"])
@pytest.mark.parametrize("wrong_hash", [False, True])
def test_current_typed_citation_does_not_weaken_hash_checks(profile, wrong_hash):
    from trex.evidence_refs import normalize_input_references
    from trex.identity import RecordRef
    ref = exact_ref()
    payload = {"task_context": {"profile": profile, "detail_refs": [ref]}}
    supplied = {**ref, "row_sha256": "c" * 64} if wrong_hash else ref
    response, repairs, invalid = normalize_input_references(
        {"evidence_refs": [supplied]}, json.dumps(payload), {RecordRef(**ref).key})
    if wrong_hash:
        assert invalid and any("unresolved_typed_evidence_ref" in reason for reason in invalid)
    else:
        assert invalid == []
        assert response["evidence_refs"] == [RecordRef(**ref).key]
        assert repairs[0]["kind"] == "verified_typed_citation"


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("tier", ["full", "core", "minimum", "emergency"])
def test_every_packing_tier_keeps_frozen_working_progress_and_public_wire(role, tier):
    from trex.structural_progress import progress
    row = {"ref": exact_ref(), "display_reason": "active_question_dependency",
           "metrics": {"pLDDT": 92.123456789, "iPAE": .1, "binder_scRMSD": .5},
           "bins": {"canonical_evaluation_class": "strict", "evaluation_status": "complete", "canonical_primary": "true",
                    "observation_profile": "canonical_af2_binder_aligned"}}
    row["structural_progress"] = progress(row)
    source = {"task_context": {"profile": "structural_campaign", "summary_ref": exact_ref("evidence"),
                              "input_rows": [row]}}
    if role == "supervisor":
        source["candidates"] = []
    original = deepcopy(source)
    out = packing._fresh(source, "system", role)
    if tier != "full":
        packing._core_task_context(out)
    if tier in {"minimum", "emergency"}:
        packing._core_minimum(out)
    if tier == "emergency":
        out["task_context"]["oversized_unknown_member"] = {"text": "x" * 4096}
        packing._core_emergency(out)
    private = out["task_context"]
    assert private["profile"] == "structural_campaign"
    private_row = private["input_rows"][0]
    assert (private_row["bins"]["canonical_evaluation_class"] if tier == "full" else private_row["canonical_evaluation_class"]) == "strict"
    shown = json.loads(packing.effective_payload(out))["task_context"]
    assert shown["profile"] == "structural_campaign"
    public_row = shown["input_rows"][0]
    assert (public_row["bins"]["canonical_evaluation_class"] if tier == "full"
            else public_row["canonical_evaluation_class"]) == "strict"
    assert shown["input_rows"][0]["metrics"] == row["metrics"]
    assert shown["input_rows"][0]["ref"] == row["ref"]
    assert source == original


def test_unknown_protocol_chain_object_does_not_become_an_observation():
    source = {"protocol_id": "custom", "L": 1, "R": 2}
    assert json.loads(packing.encode(source)) == source
    assert json.loads(packing.encode(source)) == source


def test_protocol_pose_support_default_uses_the_same_public_field_family():
    # Explicit metadata makes exact round-trip equality meaningful. If omitted,
    # protocol_map deliberately derives protocol_id from this authoritative key.
    source = {"observation_protocols": {PROTOCOL: {
        "protocol_id": PROTOCOL, "kind": "complex_prediction", "executable": True, "pose_support_default": False}}}
    original = deepcopy(source)
    shown = json.loads(packing.encode(source))
    assert shown["observation_protocols"][PUBLIC_PROTOCOL]["pose_support_default"] is False
    assert deepcopy(shown) == source
    assert source == original


@pytest.mark.parametrize("root", ["hypotheses", "active_hypotheses", "observation_proposals", "observation_inputs"])
def test_known_top_level_decision_containers_project_requests_and_keep_refs(root):
    request = {"request_id": "L_request_1", "kind": "complex_prediction", "protocol_id": PROTOCOL,
               "input_ref": exact_ref(), "raw_blob": {"kind": "complex_prediction", "protocol_id": PROTOCOL},
               "chain_map": {"target_chains": ["L"], "binder_chain": "R"}}
    source = {root: [{"requested_observations": [request]}]}
    original = deepcopy(source)
    shown = json.loads(packing.encode(source))[root][0]["requested_observations"][0]
    assert shown["kind"] == "complex_prediction" and shown["protocol_id"] == PUBLIC_PROTOCOL
    assert shown["request_id"] == request["request_id"] and shown["input_ref"] == request["input_ref"]
    assert shown["raw_blob"] == request["raw_blob"] and shown["chain_map"] == request["chain_map"]
    private = packing._fresh(deepcopy(source), "system", "supervisor")
    assert private[root][0]["requested_observations"][0] == request
    assert source == original


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_actual_role_builders_transmit_public_hypothesis_labels_and_exact_references(monkeypatch, role):
    from trex.tests.fixtures.context_restructure import role_body, SMALL
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)
    body, system = role_body(role, SMALL)
    original = deepcopy(body)
    request = packing.pack_request(body, system, max_bytes=10 ** 7, role=role)
    shown = json.loads(request["validation_payload"])
    if role == "planner":
        before = body["active_hypotheses"]["items"][0]
        after = shown["active_hypotheses"]["items"][0]
        assert after.get("detail_ref") == before.get("detail_ref")
        assert after["hypothesis_id"] == before["hypothesis_id"]
    else:
        before = body["hypotheses"][0]["requested_observations"][0]
        after = shown["hypotheses"][0]["requested_observations"][0]
        assert after["kind"] == "af2_refold"
        assert after["protocol_id"] == (before["protocol_id"])
        assert after["request_id"] == before["request_id"] == "L_new_1"
        assert shown["hypotheses"][0]["comparison_refs"] == body["hypotheses"][0]["comparison_refs"]
    assert body == original










def test_protocol_tool_lists_are_public_only_in_their_declared_context():
    source = {"task_context": {"post_only_observations": [PROTOCOL],
        "goal": {"id": "selectivity", "tools": [PROTOCOL, "proteinmpnn_redesign"]},
        "unrelated": {"tools": [PROTOCOL]}}}
    original = deepcopy(source)
    shown = json.loads(packing.encode(source))
    context = shown["task_context"]
    assert context["post_only_observations"] == [PUBLIC_PROTOCOL]
    assert context["goal"]["tools"] == [PUBLIC_PROTOCOL, "proteinmpnn_redesign"]
    assert context["unrelated"]["tools"] == [PROTOCOL]
    assert deepcopy(context) == source["task_context"]
    assert source == original





@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_alias_rebuilt_static_hash_binds_the_actual_public_static_bytes(monkeypatch, role):
    from trex.context_profiles import REFERENCE_ALIASES
    from trex.reference_transport import AliasDialogue, INSTRUCTION
    from trex.tests.fixtures import prompt_growth as growth
    from trex.tests.fixtures.context_restructure import role_body, SMALL
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)
    body, system = role_body(role, SMALL)
    context = growth.build_context(**SMALL)
    context["reference_profile"] = REFERENCE_ALIASES
    body["task_context"]["reference_profile"] = REFERENCE_ALIASES
    request = packing.pack_request(body, system, max_bytes=10 ** 7, role=role)
    assert "static_components" in request
    encoded = AliasDialogue(context, role, call_id="static-display-hash").encode(request)
    base = request["static_components"]["base_system"]
    added = encoded["system"][len(base):].removesuffix("\n\n" + INSTRUCTION)
    header, text = added.rsplit("\n", 1)
    static_sha = digest(json.loads(text))
    marker = json.loads(encoded["payload"])["task_context"]["static_context"]
    assert marker["sha256"] == static_sha and "sha256 " + static_sha in header
    canonical = json.loads(encoded["validation_payload"])
    assert canonical["task_context"]["static_context"]["sha256"] == static_sha
    assert encoded["reference_transport"]["manifest"]["canonical_effective_view_sha256"] == digest(canonical)
    assert all(ref["row_sha256"] for ref in encoded["reference_transport"]["manifest"]["aliases"].values())



def test_generated_dependency_evidence_root_projects_names_without_rebinding_sources():
    source = {"context_dependency_evidence": {"source_context_sha256": "f" * 64,
        "rows": [{"ref": exact_ref(), "facts": {"canonical_evaluation_class": "strict",
            "advisory": [{"observation_id": "O-generated", "kind": "complex_prediction",
                "protocol_id": PROTOCOL, "pose_support": "support"}],
            "chain_map": {"target_chains": ["L"], "binder_chain": "R"},
            "raw_blob": {"protocol_id": PROTOCOL}}}]}}
    original = deepcopy(source)
    shown = json.loads(packing.encode(source))["context_dependency_evidence"]
    assert shown["source_context_sha256"] == "f" * 64 and shown["rows"][0]["ref"] == exact_ref()
    facts = shown["rows"][0]["facts"]
    assert facts["canonical_evaluation_class"] == "strict"
    assert facts["advisory"][0]["kind"] == "complex_prediction"
    assert facts["advisory"][0]["protocol_id"] == PUBLIC_PROTOCOL
    assert facts["advisory"][0]["pose_support"] == "support"
    assert facts["chain_map"] == source["context_dependency_evidence"]["rows"][0]["facts"]["chain_map"]
    assert facts["raw_blob"] == {"protocol_id": PROTOCOL}
    assert source == original



def test_actual_secondary_goal_tools_use_protocol_aliases_without_changing_goal_data():
    source = {"task_context": {"goal": {"primary": "su_per_worker_gpu_hour", "secondary_goals": [
        {"id": "target_selectivity", "description": "Compare the same binder across target states.",
         "tools": [PROTOCOL, "proteinmpnn_redesign"], "custom_threshold": 1.23456789,
         "baseline_ref": exact_ref()},
        {"id": "custom_goal", "description": "User-authored goal.", "tools": ["user_custom_tool"]}]},
        "unrelated": {"tools": [PROTOCOL]}}}
    original = deepcopy(source)
    shown = json.loads(packing.encode(source))
    expected = deepcopy(source)
    expected["task_context"]["goal"]["secondary_goals"][0]["tools"][0] = PUBLIC_PROTOCOL
    assert shown == expected
    assert deepcopy(shown["task_context"]) == source["task_context"]
    assert source == original


def test_current_wire_preserves_boolean_integer_float_and_null_facts():
    source = {"evidence": {"measurement_available": False, "observations": 1,
                           "native_metric": 1.0, "unmeasured": None}}
    shown = json.loads(packing.encode(source))["evidence"]
    assert type(shown["measurement_available"]) is bool
    assert type(shown["observations"]) is int
    assert type(shown["native_metric"]) is float
    assert shown["unmeasured"] is None

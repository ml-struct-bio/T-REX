"""Unified observation metadata and public aliases retain their frozen meaning."""
from copy import deepcopy
from trex import campaign_contract


def _context():
    return {"capabilities": {"generator": {"executable": True}},
            "observation_protocols": {
                "canonical_af2_binder_aligned": {"kind": "af2_refold", "qualified": True,
                                  "unavailable_reason": "stale display reason"},
                "protenix_complex_prediction": {"kind": "complex_prediction", "registered": True,
                    "qualified": True, "executable": False,
                    "unavailable_reason": "predictor_runtime: missing checkpoint",
                    "sample_models": ["protenix-v2"], "sample_seeds": [0, 1]}}}


def test_single_table_keeps_unavailable_recipe_source_and_is_idempotent():
    context = _context()
    before = deepcopy(context)
    entries = campaign_contract.observation_protocol_view(context)
    assert isinstance(entries, dict)
    assert entries["canonical_af2_binder_aligned"]["executable"] is True
    assert "unavailable_reason" not in entries["canonical_af2_binder_aligned"]
    row = entries["protenix_complex_prediction"]
    assert row["executable"] is False and "missing checkpoint" in row["unavailable_reason"]
    assert row["sample_models"] == ["protenix-v2"] and row["sample_seeds"] == [0, 1]
    assert context == before
    assert campaign_contract.observation_protocol_view({**context, "observation_protocols": entries}) == entries


def test_public_protocol_and_kind_resolve_to_the_same_frozen_recipe():
    context = {"methods": {"generator": {"executable": True}},
               "observation_protocols": {"canonical_af2_binder_aligned": {
                   "kind": "af2_refold", "qualified": True}}}
    entries = campaign_contract.observation_protocol_view(context)
    assert set(entries) == {"canonical_af2_binder_aligned"}
    assert entries["canonical_af2_binder_aligned"]["kind"] == "af2_refold"
    assert entries["canonical_af2_binder_aligned"]["executable"] is True


def test_current_single_table_keeps_unavailable_and_executable_entries_separate():
    context = _context()
    context["observation_protocols"]["mouse_af2_refold"] = {
        "kind": "mouse_refold", "executable": False,
        "unavailable_reason": "mouse structure missing"}
    before = deepcopy(context)
    entries = campaign_contract.observation_protocol_view(context)
    assert entries["mouse_af2_refold"]["executable"] is False
    assert "mouse structure missing" in entries["mouse_af2_refold"]["unavailable_reason"]
    assert entries["canonical_af2_binder_aligned"]["executable"] is True
    assert context == before
    assert campaign_contract.observation_protocol_view({**context, "observation_protocols": entries}) == entries


def test_profile_aliases_keep_exact_existing_axes_and_af2_settings(monkeypatch):
    from trex.campaign_profiles import goal_profile, modern_reasoning, rmsd_definition
    from trex.af2_protocol import refilter_protocol
    from trex.campaign_objective import allocation
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    assert goal_profile() == "structural_campaign"
    assert modern_reasoning("structural_campaign")
    assert rmsd_definition("canonical_af2_binder_aligned") == rmsd_definition("canonical_af2_binder_aligned")
    args = dict(model_names=["model_1_multimer_v3"], num_recycles=3, use_initial_guess=True)
    assert refilter_protocol("af2_refold", **args) == refilter_protocol("af2_refold", **args)
    source = {"objectives": {"allocation": {"profile": "su_per_worker_gpu_hour"}}}
    before = deepcopy(source)
    assert allocation(source) == {"profile": "su_per_worker_gpu_hour"}
    assert source == before


def test_public_field_page_alias_reuses_exact_source_and_request_identity():
    import copy
    import uuid
    from trex.evidence_pages import project_page, validate_request, verify_page
    from trex.identity import RecordRef, digest
    from trex.llm.lookup_dialogue import _lookup_identity
    row = {"advisory_prediction_designs": [{"molecule_key": "unchanged"}],
           "target": {"chains": {"L": "SEQUENCE", "R": "SEQUENCE"}}}
    original = copy.deepcopy(row)
    ref = RecordRef(str(uuid.uuid4()), "evidence", "tick-3", digest(row)).to_dict()
    old = {"ref": ref, "field": "advisory_prediction_designs", "offset": 0, "limit": 16}
    new = {**old, "field": "advisory_prediction_designs"}
    snapshot_id = digest("immutable snapshot")
    page = project_page(snapshot_id, new, row)
    assert page == project_page(snapshot_id, old, row)
    verify_page(page, snapshot_id, new)
    from trex.method_lookup_view import project_expansions
    shown = project_expansions({"context_pages": [page]})["context_pages"][0]
    assert shown["request"]["field"] == new["field"]
    assert shown["row_projection"]["source_page_sha256"] == page["page_sha256"]
    verify_page(shown, snapshot_id, new)
    import pytest
    damaged = deepcopy(shown)
    damaged["data"] = ["changed"]
    with pytest.raises(ValueError):
        verify_page(damaged, snapshot_id, new)
    assert validate_request(new) == old
    assert _lookup_identity("needs_context_pages", new) == _lookup_identity("needs_context_pages", old)
    assert new["field"] == "advisory_prediction_designs"
    assert row == original
    for field in ("L", "R", "target"):
        assert validate_request({**new, "field": field})["field"] == field


def test_unrecognized_receipt_field_names_are_not_guessed():
    import uuid
    from trex.evidence_pages import validate_request
    from trex.identity import RecordRef, digest
    ref = RecordRef(str(uuid.uuid4()), "receipt", "external-source", digest({})).to_dict()
    request = {"ref": ref, "field": "canonical_evaluation_metrics", "offset": 0, "limit": 1}
    assert validate_request(request) == request

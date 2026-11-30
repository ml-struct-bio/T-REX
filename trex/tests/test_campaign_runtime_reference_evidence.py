"""Reference runtime evidence: methods without receipt runtime_evidence show measured launches of
earlier campaigns in the receipt runtime-evidence format, under the campaign decision rules only."""
import json

from trex.execution.campaign_runtime import RUNTIME_REFERENCE_FILE, output_timing, runtime_reference


def families():
    return json.loads(RUNTIME_REFERENCE_FILE.read_text())["families"]


def test_every_reference_entry_is_valid_runtime_evidence():
    assert set(families()) >= {"rfd4_proteina", "complexa_beam", "bindcraft2", "esmfold2_design", "pxdesign"}
    from trex.campaign_entry import runtime_evidence_document
    for family in families():
        evidence = runtime_reference(family)
        assert runtime_evidence_document(evidence) == evidence
        assert evidence["observations"] and evidence["summary"]
        assert "not this campaign's measurement" in evidence["source"]
        assert output_timing(family) in {"end_only", "incremental"}


def test_every_summary_states_when_finals_appear_within_the_shown_prefix():
    from trex.decision_context import MODERN_CORE_CAPS, core_receipt_notes
    for family, entry in families().items():
        evidence = entry["runtime_evidence"]
        shown = core_receipt_notes({"runtime_evidence": evidence}, limitations=False)["runtime"]
        assert len(evidence["summary"].split(". ")[0]) <= MODERN_CORE_CAPS["note_chars"], family
        prefix = {"end_only": "End-only", "incremental": "Incremental"}[entry["output_timing"]]
        assert shown.startswith(prefix), family


def test_family_without_reference_has_none():
    assert runtime_reference("complexa_mcts") is None and output_timing("complexa_mcts") is None


def test_no_reference_outside_shared_rules(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    assert runtime_reference("pxdesign") is None and output_timing("pxdesign") is None

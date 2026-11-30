from types import SimpleNamespace

from trex.execution.control_actions import ActionRejected, rejection_rows


def test_missing_cards_gets_format_only_feedback():
    adapter = SimpleNamespace(origin="00000000-0000-4000-8000-000000000001",
                              target=SimpleNamespace(target_id="TRIMER_SITE_UPPER"))
    error = ActionRejected("planner_output_invalid", "schema_fail:missing_top:cards")
    rows = rejection_rows(adapter, {}, [error], role="planner", stage="schema",
                          decision_id="plan:test", attempt=0)
    assert "one complete JSON object" in rows[0]["next_step"]
    assert "Preserve your scientific choices" in rows[0]["next_step"]
    assert rows[0]["dispatch_authorized"] is False
    assert rows[0]["reason"] == error.reason


def test_other_rejections_keep_existing_feedback():
    adapter = SimpleNamespace(origin="00000000-0000-4000-8000-000000000001",
                              target=SimpleNamespace(target_id="TRIMER_SITE_UPPER"))
    error = ActionRejected("stale_snapshot", "Snapshot differs")
    rows = rejection_rows(adapter, {}, [error], role="supervisor", stage="transaction",
                          decision_id="control:test", attempt=0)
    assert rows[0]["next_step"].startswith("Choose another supported action")


def test_planner_comparison_feedback_distinguishes_parent_and_baseline():
    adapter = SimpleNamespace(origin="archive", target=SimpleNamespace(target_id="target"))
    for code, stage, reason in (
        ("planner_output_invalid", "schema", "card[0]:intent:Primary comparison must be a result ref"),
        ("planner_output_invalid", "schema", "card[0]:intent:comparison_refs[0].ref: Expected a lowercase SHA256 digest"),
        ("card_contract_invalid", "build", "Comparison is not a measured result row: comparison_refs[0] has kind 'evidence'"),
    ):
        [receipt] = rejection_rows(adapter, {}, [ActionRejected(code, reason)], role="planner",
                                   stage=stage, decision_id="plan:test", attempt=0)
        assert "exact result ref from task_context.input_rows" in receipt["next_step"]
        assert "comparison_refs=[]" in receipt["next_step"]
        assert "required execution parent" in receipt["next_step"]
        assert receipt["reason"] == reason and not receipt["dispatch_authorized"]

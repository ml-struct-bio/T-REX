"""Fixtures and helpers that ``test_simple_controller_batch_conditions.py`` shares with other test modules."""

from dataclasses import replace
from trex.execution import campaign_runtime as runtime
from trex.schemas import ResultRecord
from trex.tests.fixtures.campaign_control import campaign


CONDITIONS = {"B1": [{"decision_id": "d1", "expected_information": "If ipTM stays below 0.6, stop this route."}],
              "B2": [{"decision_id": "d2", "expected_information": "Test the mouse ortholog first."}]}


def _context(campaign):
    adapter, evidence = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id="second_row"))
    context = runtime.project(adapter, evidence)
    rows = context["input_rows"]
    assert len(rows) >= 2, "two archived rows are projected"
    for i, row in enumerate(rows):
        row["batch_id"] = "B1" if i < len(rows) - 1 else "B2"
        row["requested_interpretation"] = CONDITIONS[row["batch_id"]]
    return context

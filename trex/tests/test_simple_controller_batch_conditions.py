"""A batch's original decision conditions are stated once, not once per row of the batch.

Every row of an approved batch carries the same ``requested_interpretation`` (the
expected_information and decision rationale of the launch), so sending it per row would
repeat the same text n times. The internal rows keep it; the views send ``batch_conditions``
(batch_id -> conditions) for the batches of the rows actually shown, rows cite their
``batch_id``, and packing removes a batch's conditions with the last of its rows.
"""
import copy
from dataclasses import replace

from trex import decision_dependencies
from trex.decision_context import BATCH_CONDITIONS, core_view, prompt_view
from trex.execution import campaign_runtime as runtime
from trex.llm import context_packing as cp
from trex.schemas import ResultRecord
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401

from trex.tests.fixtures.simple_controller_batch_conditions import CONDITIONS, _context  # noqa: F401


def _restored(body):
    return {ref["local_id"]: facts.get("requested_interpretation")
            for ref, facts in decision_dependencies._visible_rows(body)}


def test_views_state_each_batch_once_and_rows_cite_it(campaign):
    view = prompt_view(_context(campaign))
    assert all("requested_interpretation" not in row for row in view["input_rows"])
    shown = {row["batch_id"] for row in view["input_rows"]}
    assert view[BATCH_CONDITIONS] == {b: CONDITIONS[b] for b in shown}
    assert list(view[BATCH_CONDITIONS]) == list(dict.fromkeys(r["batch_id"] for r in view["input_rows"]))
    core = core_view(view, supervisor=True)
    assert all("requested_interpretation" not in row for row in core["input_rows"])
    assert core[BATCH_CONDITIONS] == {b: CONDITIONS[b] for b in {r["batch_id"] for r in core["input_rows"]}}
    # The dependency check still reads each shown row's conditions (no needless lookup).
    restored = _restored({"task_context": view})
    assert restored and all(restored[row["ref"]["local_id"]] == CONDITIONS[row["batch_id"]]
                            for row in view["input_rows"])


def test_packing_removes_a_batch_with_its_last_row(campaign):
    body = {"task_context": prompt_view(_context(campaign))}
    context = body["task_context"]
    shown = copy.deepcopy(context[BATCH_CONDITIONS])
    assert "B1" in shown
    cp._recount_transmitted(body)
    assert list(context[BATCH_CONDITIONS].items()) == list(shown.items()), "no row removed: not rewritten or reordered"
    context["input_rows"] = [row for row in context["input_rows"] if row["batch_id"] == "B1"][:1]
    cp._recount_transmitted(body)
    assert context[BATCH_CONDITIONS] == {"B1": shown["B1"]}, "kept literally, the other batch leaves"
    context["input_rows"] = []
    cp._recount_transmitted(body)
    assert BATCH_CONDITIONS not in context


def test_emergency_step_keeps_the_conditions_with_the_rows():
    assert BATCH_CONDITIONS in cp.EMERGENCY_CONTRACT

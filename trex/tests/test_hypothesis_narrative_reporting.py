"""Read-only reports retain modern hypothesis rationale without reinterpreting it."""
from copy import deepcopy
import json

from trex.reporting.decisions import decision_view
from trex.reporting import view
from trex.tests.fixtures.live_campaign_view import archive, rows
from trex.tests.fixtures.decision_report_projection import example


RATIONALE = ("The current observation is inconclusive. Try another supported native setting; "
             "if distinct strict clusters do not increase, reconsider this route. "
             "<script>source text is data</script>")


def test_modern_card_rationale_survives_decision_projection_without_execution_inference():
    card = {"description": "Would another sampling setting improve diversity?\n" + RATIONALE, "evidence_refs": ["evidence"], "recommended_action_families": ["rfd4_proteina"]}
    call = {"tick_id": "middle", "role": "planner", "call_id": "modern",
            "response_text": json.dumps({"cards": [card], "rationale": "Compare routes."})}
    before = deepcopy(call)
    proposal = decision_view(call, {}, [])["proposals"][0]
    assert proposal["description"] == card["description"]
    assert proposal["stated_reason"] == card["description"]
    assert not {"claim", "rationale"} & proposal.keys()
    assert proposal["reasoning_trace"] is None
    assert proposal["eventual_outcome"]["status"] == "unavailable"
    assert not proposal["launch_records"] and not proposal["dispatch_records"]
    assert call == before


def test_legacy_report_projection_keeps_existing_trace_and_reason():
    call, actions, batches = example()
    before = deepcopy((call, actions, batches))
    proposal = decision_view(call, actions, batches)["proposals"][0]
    assert "rationale" not in proposal
    trace = json.loads(call["response_text"])["candidate_decisions"][0]["reasoning_trace"]
    assert proposal["reasoning_trace"] == trace
    assert proposal["stated_reason"] == trace
    assert "sequence change may help" in trace
    assert (call, actions, batches) == before


def test_modern_rationale_reaches_json_and_html_report_readonly(archive, tmp_path):
    rows(archive, "llm_call_records.jsonl", [{
        "tick_id": "middle", "role": "planner", "call_id": "modern",
        "response_text": json.dumps({"cards": [{
            "description": "Would another sampling setting improve diversity?\n" + RATIONALE}]})}])
    before = view.read_files(archive)
    result = view.write_view(archive, tmp_path/"narrative-report", "middle")
    proposal = result["decision_explanations"][0]["proposals"][0]
    assert RATIONALE in proposal["description"]
    assert view.read_files(archive) == before
    page = (tmp_path/"narrative-report/index.html").read_text()
    assert "The current observation is inconclusive." in page
    assert "reconsider this route" in page
    assert "<script>source text" not in page and "&lt;script&gt;" in page
    assert "Reason (as written by the LLM)" in page


def test_supervisor_rows_show_mode_rank_and_action_reason_with_its_launch():
    response = {"candidate_decisions": [{"candidate_id": "c1", "mode": "explore", "global_rank": 1,
                                          "reasoning_trace": "cheapest first"}],
                "actions": [{"action": "continue", "reason": "start the cheapest generator",
                             "subject_ref": {"kind": "candidate", "local_id": "c1"}}]}
    call = {"tick_id": "tick001", "role": "supervisor", "call_id": "s", "response_text": json.dumps(response)}
    launch = {"tick_id": "tick001", "candidate_id": "c1", "launch_id": "L1"}
    candidate, act = decision_view(call, {"launch_decisions.jsonl": [launch]}, [])["proposals"]
    assert candidate["proposed_action"] == "explore, rank 1"
    assert act["proposed_action"] == "continue" and act["stated_reason"] == "start the cheapest generator"
    assert act["candidate_id"] == "c1" and act["launch_records"] == [launch]
    setup = [{"method_family": "rfd4_proteina", "config_delta": {"num_samples": 8}}]
    with_setup = decision_view(call, {"launch_decisions.jsonl": [launch]}, [],
                               candidates={"c1": {"candidate_id": "c1", **setup[0]}})["proposals"]
    assert [row["proposed_setup"] for row in with_setup] == [setup, setup]
    assert view._setup_label(setup) == "rfd4_proteina: num_samples=8" and view._setup_label([]) == "no method (control action)"

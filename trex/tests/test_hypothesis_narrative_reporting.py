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
    assert "Model explanation" in page

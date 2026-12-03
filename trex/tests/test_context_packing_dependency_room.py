"""Bounded structural prompts with room for a maximal dependency re-decision evidence block.

Synthetic large-scale fixtures (trex.tests.fixtures.prompt_growth); they are
not measurements of a production campaign, a provider token window or model quality.
"""
import copy
import json

import pytest

from trex import campaign_contract, planner, supervisor
from trex.llm.context_blocks import CAPS as BLOCK_CAPS
from trex.decision_context import CAPS, LIMITS, prompt_view
from trex.identity import digest
from trex.llm.context_packing import MAX_REQUEST_BYTES as DEFAULT_MAX_REQUEST_BYTES
# Every fixture here is structural, so the structural ceiling and core are the bounds.
from trex.llm.context_limits import context_limits as _structural_limits
from trex.decision_dependencies import KEY as DEPENDENCY_KEY, MAX_BYTES as DEPENDENCY_MAX_BYTES
from trex.llm.context_packing import encode, fixed_cost, pack, request_bytes
MAX_REQUEST_BYTES = _structural_limits("structural_campaign")["max_request_bytes"]
#: The room the rest of a re-decision request keeps next to a maximal dependency evidence block.
REDECISION_ROOM_BYTES = MAX_REQUEST_BYTES - DEPENDENCY_MAX_BYTES
from trex.tests.fixtures import prompt_growth as growth

SCALES = {
    "early": dict(n_rows=120, n_decisions=10, n_failing=2, n_open=2, n_cards=8, n_groups=2, n_plans=4),
    "mid": dict(n_rows=600, n_decisions=40, n_failing=10, n_open=6, n_cards=12, n_groups=6, n_plans=12),
    "late": dict(n_rows=2000, n_decisions=120, n_failing=30, n_open=10, n_cards=20, n_groups=12, n_plans=16),
    # A 4-day production-scale archive (3000 rows, 300 roots, 30 open batches, 40 plans,
    # 4 admitted parents with the PH-P1 receipt, receipt notes on every method).
    "production_4day": dict(n_rows=3000, n_decisions=50, n_failing=15, n_open=30, n_cards=50, n_groups=12,
                            n_plans=40, n_admitted=4),
}


@pytest.fixture
def modern(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)


def role_body(role, scale, *, families_per_card=2):
    context = growth.build_context(**SCALES[scale])
    evidence = growth.evidence(context)
    if role == "planner":
        body = json.loads(planner.build_user_prompt(evidence, growth.active_cards(SCALES[scale]["n_cards"]), []))
    else:
        hypotheses, candidates = growth.supervisor_inputs(context, families_per_card=families_per_card)
        body = json.loads(supervisor.build_user_prompt(evidence, hypotheses, candidates))
    return context, body, campaign_contract.system_prompt(role)


def max_dependency_evidence(body, system):
    """A dependency evidence block whose transmitted cost is just inside its byte bound."""
    trial = {**body, DEPENDENCY_KEY: {"rows": [{"ref": {"archive_id": growth.ARCHIVE, "kind": "result",
                                                        "local_id": "big", "row_sha256": "0" * 64},
                                                "facts": {"log": "x" * 60000}}]}}
    shortfall = DEPENDENCY_MAX_BYTES - 8 - fixed_cost(trial, system)
    trial[DEPENDENCY_KEY]["rows"][0]["facts"]["log"] = "x" * (60000 + shortfall)
    assert DEPENDENCY_MAX_BYTES - 16 <= fixed_cost(trial, system) <= DEPENDENCY_MAX_BYTES
    return trial


@pytest.mark.slow
@pytest.mark.parametrize("scale", sorted(SCALES))
@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_modern_growth_fits_ceiling_with_room_for_maximal_dependency_evidence(modern, scale, role):
    context, body, system = role_body(role, scale)
    raw = request_bytes(system, encode(body))
    payload, receipt = pack(body, system)
    # the fixture really exercises packing (the early scale fits after the block pass alone)
    assert raw > MAX_REQUEST_BYTES or (scale == "early" and receipt["blocks"]["reductions"])
    assert receipt["request_bytes"] <= MAX_REQUEST_BYTES
    # The fully packed core leaves room for a maximal dependency evidence block.
    _, core = pack(body, system, max_bytes=REDECISION_ROOM_BYTES)
    assert core["request_bytes"] <= REDECISION_ROOM_BYTES
    # Maximal dependency evidence is carried unchanged; the presentation shrinks around it.
    expanded = max_dependency_evidence(body, system)
    payload, receipt = pack(expanded, system)
    sent = json.loads(payload)
    assert receipt["request_bytes"] <= MAX_REQUEST_BYTES
    assert sent[DEPENDENCY_KEY] == expanded[DEPENDENCY_KEY]
    assert sent["task_context"]["snapshot_id"] == context["snapshot_id"]
    assert sent["task_context"]["summary_ref"] == context["summary_ref"]


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_packed_core_keeps_exact_numbers_refs_and_counts(modern, role):
    context, body, system = role_body(role, "late")
    by_ref = {digest(r["ref"]): r for r in context["input_rows"]}
    # Force the ordinary core with room for the current required Supervisor inputs.
    # This synthetic forcing budget does not alter production transport limits.
    forcing_bytes = DEFAULT_MAX_REQUEST_BYTES + (16384 if role == "supervisor" else 0)
    payload, receipt = pack(max_dependency_evidence(body, system), system, max_bytes=forcing_bytes)
    core = json.loads(payload)["task_context"]
    assert core["presentation"]["form"] == "packed_core"
    assert not core["presentation"].get("emergency")
    assert core["snapshot_id"] == context["snapshot_id"] and core["context_sha256"] == context["context_sha256"]
    for row in core["input_rows"]:  # metrics are never rounded or truncated
        assert row["metrics"] == by_ref[digest(row["ref"])]["metrics"]
    for name in ("input_rows", "decision_episodes", "active_questions", "paired_proton_groups"):
        assert core["presentation"]["context_indexes"][name] == context["context_indexes"][name]
    assert core["decision_episode_memory"]["total"] == len(context["decision_episode_memory"])
    assert core["input_row_coverage"]["total"] == len(context["input_rows"])
    assert all(e["detail_ref"] for e in core["decision_episode_memory"]["items"])
    assert all(q["detail_ref"] for q in core["active_question_memory"])
    assert core["success_hierarchy"] == context["success_hierarchy"]
    if role == "supervisor":
        assert core["action_schema"]["action_enum"] == context["action_schema"]["action_enum"]
        sent = json.loads(payload)
        assert {c["candidate_id"] for c in sent["candidates"]} == {
            c.candidate_id for c in growth.supervisor_inputs(context)[1]}
    assert receipt["omissions"] and json.loads(payload)["context_packing"]["steps_applied"] == len(
        {o["step"] for o in receipt["omissions"]})


def test_supervisor_with_many_candidates_still_fits_with_dependency_room(modern):
    _, body, system = role_body("supervisor", "late", families_per_card=4)
    assert len(body["candidates"]) == 16
    _, core = pack(body, system, max_bytes=REDECISION_ROOM_BYTES)
    assert core["request_bytes"] <= REDECISION_ROOM_BYTES


def test_failure_episode_protects_only_its_failing_obligation(modern):
    context = growth.build_context(**SCALES["mid"])
    view = prompt_view(context)
    failing = [c for c in context["decision_episode_memory"] if c["has_execution_or_measurement_failure"]]
    failure_refs = {digest(r) for c in failing for r in c["failure_refs"]}
    dependencies = {digest(r) for c in context["decision_episode_memory"] for r in c["dependencies"]}
    dependencies |= {digest(r) for q in context["active_question_memory"] for r in q["dependencies"]}
    outcome_only = {digest(r) for c in failing for r in c["outcome_refs"]} - failure_refs - dependencies
    shown = {digest(r["ref"]): r for r in view["input_rows"]}
    protected = {k for k, r in shown.items() if r["display_reason"] == "active_question_dependency"}
    assert protected & failure_refs  # the failing obligations' receipts are protected
    assert not (protected & outcome_only)  # successful outcomes of the same episodes are not
    assert view["input_row_coverage"]["protected_shown"] <= CAPS["protected_input_rows"]
    assert len(view["input_rows"]) <= max(LIMITS["input_rows"], CAPS["protected_input_rows"])
    assert view["decision_episode_memory"]["shown"] <= CAPS["episodes"]


def test_planner_active_cards_are_bounded_stubs_with_detail_refs(modern):
    context = growth.build_context(**SCALES["mid"])
    body = json.loads(planner.build_user_prompt(growth.evidence(context), growth.active_cards(30), []))
    active = body["active_hypotheses"]
    # At most 8 open hypotheses in the campaign view (CAPS["active_hypotheses"] elsewhere)
    assert active["total"] == 30 and active["shown"] == BLOCK_CAPS["open_questions"] == 8 and active["omitted"] == 22
    detail = {q["hypothesis_id"]: q["detail_ref"] for q in context["active_question_memory"]}
    for stub in active["items"]:
        assert "reasoning_trace" not in stub and "outcomes" not in stub
        assert stub["detail_ref"] == detail.get(stub["hypothesis_id"])
        assert len(stub["description"]) <= CAPS["short_text_chars"] + 80


def test_unknown_mandatory_context_still_fails_closed(modern):
    _, body, system = role_body("planner", "early")
    body["task_context"]["mandatory_blob"] = "x" * MAX_REQUEST_BYTES
    with pytest.raises(ValueError, match="Mandatory context exceeds byte ceiling"):
        pack(body, system)


@pytest.mark.parametrize("scale", ["mid", "late"])
def test_a_maximal_redecision_block_is_counted_in_transmitted_bytes(modern, monkeypatch, tmp_path, scale):
    """A real dependency re-decision through the role dialogue: the second request carries a
    dependency evidence block at its maximal size, unchanged, and stays within the request ceiling.

    Modelled on the removed lookup-reserve test: the bundle's one row carries a padded ``log``
    fact so the block reaches its bound (as the removed test used a 50 kB row)."""
    from unittest.mock import MagicMock
    from trex import decision_dependencies
    from trex.context_profiles import SHARED_EVIDENCE
    from trex.llm.base import LLMResponse
    from trex.llm.role_dialogue import chat
    from trex.tests.fixtures.campaign_control import card
    monkeypatch.setenv("TREX_LLM_AUDIT_DIR", str(tmp_path / "inputs"))
    assert MAX_REQUEST_BYTES == 270000 and DEPENDENCY_MAX_BYTES == 65536
    context = growth.build_context(**SCALES[scale])
    context["context_efficiency_profile"] = SHARED_EVIDENCE
    context["input_rows"][0]["execution_history"] = {"dispatched_batches": 3,
                                                     "observation_status_counts": {"incomplete": 2, "pending": 1}}
    context["parent_history_coverage"] = {"status": "partial", "missing_obligations": 1}
    context.pop("context_sha256", None)
    context["context_sha256"] = digest(context)
    evidence = growth.evidence(context)
    system = campaign_contract.system_prompt("planner")
    body = json.loads(planner.build_user_prompt(evidence, growth.active_cards(SCALES[scale]["n_cards"]), []))
    body["task_context"]["input_rows"] = []  # the cited parent's history is not in the first view
    body["task_context"].pop("input_row_index", None)
    bundles = []
    real_enrich = decision_dependencies.enrich

    def enrich(*args, **kwargs):
        enriched = real_enrich(*args, **kwargs)
        bundle = enriched[DEPENDENCY_KEY]
        bundle["rows"][0]["facts"]["log"] = ""
        size = len(json.dumps(bundle, sort_keys=True).encode())  # the bound role_dialogue checks
        bundle["rows"][0]["facts"]["log"] = "x" * (DEPENDENCY_MAX_BYTES - 8 - size)
        bundles.append(copy.deepcopy(bundle))
        return enriched

    monkeypatch.setattr(decision_dependencies, "enrich", enrich)
    usage = {"resolved_model_status": "verified", "resolved_models": ["fixture"], "input_tokens": 1, "output_tokens": 1}
    first = {"abstain": False, "confidence": 0.8, "cards": [card(evidence)], "rationale": ""}
    final = {"abstain": True, "confidence": 0.1, "cards": [], "rationale": "insufficient"}
    client = MagicMock()
    client.chat.side_effect = [LLMResponse(text=json.dumps(first), usage=dict(usage)),
                               LLMResponse(text=json.dumps(final), usage=dict(usage))]
    response, _ = chat(evidence=evidence, user_payload=json.dumps(body), system_prompt=system,
                       cfg=planner.PlannerCallConfig(), create_client=lambda *a, **k: client,
                       parse_json=planner._extract_json, role="planner")
    assert client.chat.call_count == 2 and len(bundles) == 1
    assert response.usage["context_calls"][0]["dependency_redecision_required"]
    second = client.chat.call_args_list[1]
    assert request_bytes(second.kwargs["system"], second.args[0][0]["content"]) <= MAX_REQUEST_BYTES
    shown = json.loads(second.args[0][0]["content"])[DEPENDENCY_KEY]
    assert shown == bundles[0], "the dependency block arrives unchanged"
    assert DEPENDENCY_MAX_BYTES - 16 <= len(json.dumps(shown, sort_keys=True).encode()) <= DEPENDENCY_MAX_BYTES

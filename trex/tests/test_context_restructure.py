"""Context layout: whole-request accounting, the system-prompt STATIC CONTEXT block,
static-before-evidence tiers and the evidence-first row priority. Synthetic fixtures
(``prompt_growth``); not campaign measurements.
"""
import copy
import json

import pytest

from trex import campaign_contract, planner, supervisor
from trex.decision_context import LIMITS
from trex.evidence_refs import normalize_input_references
from trex.identity import digest
from trex.llm import retention_policy as rp
from trex.llm import row_priority as prio
from trex.llm.context_packing import (CORE_REQUEST_BYTES, MAX_REQUEST_BYTES, STATIC_KEY, STEPS, pack, pack_request,
                                      request_bytes)
from trex.structural_progress import progress
from trex.tests.fixtures import prompt_growth as growth

from trex.tests.fixtures.context_restructure import (  # noqa: F401
    PRODUCTION,
    SMALL,
    role_body,
    static_block,
    _row,
    _native,
)


@pytest.fixture
def modern(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)


@pytest.fixture
def full_static(monkeypatch):
    """The S block keeps the FULL static form only while S is within its budget; these
    tests check FULL-form properties, so S gets room (the default budget selects COMPACT)."""
    from trex.llm import context_blocks
    monkeypatch.setattr(context_blocks, "BUDGETS", {role: {**limits, "S": 10 ** 7}
                                                    for role, limits in context_blocks.BUDGETS.items()})


# --------------------------------------------------------------------------- accounting

@pytest.mark.slow
@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_the_ceiling_counts_system_and_body_together(modern, role):
    body, base = role_body(role, PRODUCTION)
    for budget in (MAX_REQUEST_BYTES, 150000, growth.forcing_bytes(role)):
        request = pack_request(body, base, max_bytes=budget)
        sent = request_bytes(request["system"], request["payload"])
        assert sent == request["receipt"]["request_bytes"] <= budget
        layout = request["receipt"]["layout"]
        assert layout["request_bytes"] == sent and layout["system_bytes"] > len(base.encode())
        assert request["system"].startswith(base) and layout["static"]["sha256"]
    # pack() reports the same whole-request size as pack_request (it never counts the body alone).
    payload, receipt = pack(body, base)
    assert receipt["request_bytes"] == pack_request(body, base)["receipt"]["request_bytes"]
    assert len(base.encode()) + len(payload.encode()) < receipt["request_bytes"]


# --------------------------------------------------------------------------- the static block

@pytest.mark.slow
@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_static_block_is_byte_identical_across_calls_and_carries_no_dynamic_value(modern, full_static, role):
    def later(context):
        context["current_time_unix"] = context.get("current_time_unix", 0) + 3600
        context["allocation_remaining_wall_s"] = 1234.5
    small, base = role_body(role, SMALL)
    now, _ = role_body(role, PRODUCTION)
    big, _ = role_body(role, PRODUCTION, mutate=later)
    for first, second, budget in ((small, big, 10 ** 7), (now, big, growth.forcing_bytes(role))):
        first, second = pack_request(first, base, max_bytes=budget), pack_request(second, base, max_bytes=budget)
        assert first["receipt"]["layout"]["static"]["form"] == second["receipt"]["layout"]["static"]["form"]
        assert first["system"] == second["system"]  # the cacheable prefix does not move
    full = pack_request(big, base, max_bytes=10 ** 7)
    text = full["system"][len(base):]
    context = big["task_context"]
    for dynamic in (context["snapshot_id"], context["ledger_sha256"], str(context["current_time_unix"]),
                    json.dumps(context["summary_ref"]["local_id"])):
        assert dynamic not in text
    marker = json.loads(full["payload"])["task_context"][STATIC_KEY]
    assert marker["form"] == "full" and marker["sha256"] == digest(static_block(full["system"], base))


@pytest.mark.slow
@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_default_s_budget_sends_the_compact_static_block_identically_across_calls(modern, role):
    """Above the S budget the declared COMPACT static form is sent; it is the same bytes on
    every call of a role whatever the dynamic blocks hold, so the provider can cache it."""
    small, base = role_body(role, SMALL)
    big, _ = role_body(role, PRODUCTION)
    first, second = pack_request(small, base, max_bytes=10 ** 7), pack_request(big, base, max_bytes=10 ** 7)
    for request in (first, second):
        assert request["receipt"]["layout"]["static"]["form"] == "compact"
        blocks = request["receipt"]["blocks"]
        assert ("S" in blocks["over_budget"]) == (blocks["after"]["S"]["bytes"] > blocks["budgets"]["S"])
    assert first["system"] == second["system"]  # the cacheable prefix does not move


def test_static_members_leave_the_body_and_come_back_at_their_paths_for_validation(modern, full_static):
    body, base = role_body("planner", SMALL)
    request = pack_request(body, base, max_bytes=10 ** 7)
    sent = json.loads(request["payload"])["task_context"]
    methods = body["task_context"]["methods"]
    assert "method_cards" not in sent and "capabilities" not in sent
    assert "row_legend" not in sent["input_row_coverage"]
    assert all("limitations" not in method for method in sent["methods"].values())
    assert all("mechanism" not in method for method in sent["methods"].values())
    effective = json.loads(request["validation_payload"])
    assert effective["task_context"]["methods"] == methods
    assert effective["task_context"]["reviewed_priors"] == body["task_context"]["reviewed_priors"]
    # A citation of a member the model read in the STATIC CONTEXT block resolves exactly at its body path.
    family = next(family for family, method in methods.items() if "role" in method)
    path = f"task_context.methods.{family}.role"
    card = {"evidence_refs": [path]}
    _, _, invalid = normalize_input_references(card, request["validation_payload"], set())
    assert invalid == []
    _, _, invalid = normalize_input_references(card, request["payload"], set())
    assert invalid == [path]


@pytest.mark.slow
@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_pack_request_is_deterministic(modern, role):
    body, base = role_body(role, PRODUCTION)
    for budget in (MAX_REQUEST_BYTES, growth.forcing_bytes(role)):
        first = pack_request(body, base, max_bytes=budget)
        second = pack_request(copy.deepcopy(body), base, max_bytes=budget)
        assert first == second


# --------------------------------------------------------------------------- tier order

def test_declared_tiers_reduce_static_content_before_any_row(modern):
    tier = {step: index for index, (step, _) in enumerate(STEPS)}
    rows = rp.classify("task_context.input_rows")
    structural_row_steps = [s for s in rows.steps() if s not in ("stream_rows_8", "stream_rows_0")]
    assert tier["static_compact"] < min(tier[s] for s in structural_row_steps)
    static_rows = [rp.classify(p) for p in ("task_context.methods", "task_context.reviewed_priors",
                                            "task_context.action_schema")]
    assert all("static_compact" in rule.steps() for rule in static_rows)
    assert tier["priority_rows_8"] < tier["priority_rows_0"] < tier["row_stubs_12"]


@pytest.mark.slow
@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_the_ladder_compacts_the_static_block_before_it_reduces_a_row(modern, role):
    body, base = role_body(role, PRODUCTION)
    row_steps = {"priority_rows_8", "priority_rows_0", "row_stubs_12", "row_stubs_8", "core_task_context"}
    for budget in (MAX_REQUEST_BYTES, 150000, growth.forcing_bytes(role)):
        steps = [o["step"] for o in pack(body, base, max_bytes=budget)[1].get("omissions", [])]
        touched = [i for i, s in enumerate(steps) if s in row_steps]
        if touched:
            assert "static_compact" in steps[:touched[0]], (budget, steps)


# --------------------------------------------------------------------------- row priority

@pytest.mark.usefixtures('structural_campaign_profile')
def test_priority_order_is_protected_strict_near_miss_family_newest_with_stable_ties(modern):
    rows = [_row("dep", 60.0, 0.9, 9.0, family="complexa_beam"),
            _row("s2", 95.0, 0.1, 0.5), _row("s1", 92.0, 0.2, 1.0, family="complexa_mcts"),
            _row("nmA_far", 86.0, 0.24, 1.6, cluster="c/A"), _row("nmA_close", 89.0, 0.23, 1.55, cluster="c/A"),
            _row("nmB", 88.0, 0.25, 1.4, cluster="c/B"),
            _row("fam_rfd", 70.0, 0.6, 5.0, family="rfdiffusion3"),
            _native("new1"), _native("new2")]
    order = prio.priority_order(rows, {digest(rows[0]["ref"])})
    classes = [(row["ref"]["local_id"], cls) for row, cls, _ in order]
    assert classes[0] == ("dep", "protected")
    # Strict rows newest first (archive order), not by ref digest.
    assert [local for local, cls in classes if cls == "strict"] == ["s1", "s2"]
    near = [(local, info) for (row, cls, info), (local, _) in zip(order, classes) if cls == "near_miss"]
    assert {local for local, _ in near} == {"nmA_close", "nmB"}  # one per cluster, the closest member
    assert dict(near)["nmA_close"]["near_miss_cluster_members"] == 2
    assert ("fam_rfd", "family") in classes  # the rfdiffusion3 frontier
    # newest first over every row not yet taken (nmA_far is not its cluster's representative)
    assert [local for local, cls in classes if cls == "newest"] == ["new2", "new1", "nmA_far"]
    assert len({local for local, _ in classes}) == len(rows) == len(classes)  # each row exactly once


@pytest.mark.usefixtures('structural_campaign_profile')
def test_closeness_compares_the_worst_normalised_axis_first_and_never_sums(modern):
    # One large miss (normalised gaps 0, 0, 1.9; sum 1.9) vs. three moderate ones (0.7 each; sum 2.1):
    # a sum would rank `one_large` first; the worst-axis-first comparison ranks `three` first.
    one_large = _row("one_large", 90.0, 0.2258, 1.5 + 0.3 * 1.9)   # gaps (0, 0, 1.9)
    three_moderate = _row("three", 90.0 - 5.0 * 0.7, 0.2258 + 0.05 * 0.7, 1.5 + 0.3 * 0.7)  # (0.7, 0.7, 0.7)
    assert prio.closeness_key(three_moderate) < prio.closeness_key(one_large)
    assert prio.closeness_key(_native("n")) is None


@pytest.mark.usefixtures('structural_campaign_profile')
def test_index_entries_are_exact_and_carry_canonical_metrics_only(modern):
    entry = prio.index_entry(_row("x", 88.123456789, 0.2345678, 1.6789), "near_miss")
    assert entry == ["x", digest("x"), "pxdesign", "near_miss", 88.123456789, 0.2345678, 1.6789, None]
    assert prio.index_entry(_native("n"), "newest")[4:] == [None, None, None, None]
    legend = prio.index_legend("a")
    assert str(LIMITS["max_refs_per_lookup"]) in legend["lookup"] and "no other key" in legend["lookup"]


@pytest.mark.slow
def test_demoted_rows_become_exact_index_entries_and_coverage_is_restated(modern):
    body, base = role_body("supervisor", PRODUCTION)
    view = body["task_context"]
    full_before = [r for r in view["input_rows"] if r["display_reason"] != prio.PROTECTED]
    for budget in (MAX_REQUEST_BYTES, 150000):
        sent = json.loads(pack(body, base, max_bytes=budget)[0])["task_context"]
        shown = {r["ref"]["local_id"] for r in sent["input_rows"]}
        index = sent["input_row_index"]["rows"]
        indexed = {e[0] for e in index}
        for row in full_before:
            local = row["ref"]["local_id"]
            assert local in shown or local in indexed or sent["input_row_index"]["not_listed"] > 0
        assert not shown & indexed  # each row once
        coverage = sent["input_row_coverage"]
        assert coverage["shown"] == len(sent["input_rows"])
        transmitted = coverage["priority"]["transmitted"]
        assert sum(c["full"] for c in transmitted.values()) == len(sent["input_rows"])
        assert sum(c["indexed"] for c in transmitted.values()) == len(index) == coverage["priority"]["index_entries"]


def test_near_miss_cluster_of_the_live_pool_orders_representatives():
    row = _row("r", 88.0, 0.25, 1.4, cluster="tm06_only_v1:near_miss/abc")
    assert prio.near_miss_cluster(row) == "tm06_only_v1:near_miss/abc"
    del row["near_miss_cluster"]
    assert prio.near_miss_cluster(row) == "near_miss_unclustered:r"  # evidence_reducer.near_miss_pool_key


# --------------------------------------------------------------------------- target frame unchanged



def test_registered_admissible_parents_follow_the_protected_rows():
    rows = [_row("dep", 60.0, 0.9, 9.0), *[_row(f"s{i}", 95.0, 0.1, 0.5) for i in range(30)],
            _row("parent", 82.0, 0.5, 2.0), _native("new")]
    order = prio.priority_order(rows, {digest(rows[0]["ref"])}, admitted={digest(rows[-2]["ref"])})
    assert [(r["ref"]["local_id"], cls) for r, cls, _ in order[:2]] == [("dep", "protected"),
                                                                      ("parent", "admissible_parent")]
    assert prio.REASONS["admissible_parent"] == "registered_admissible_parent"  # the reason value of registered admissible parents


def test_modern_limits_bind_the_ceiling_and_the_full_row_cap(modern):
    from trex.llm.context_limits import context_limits
    from trex.llm.context_packing import max_request_bytes_for
    STRUCTURAL_MAX_REQUEST_BYTES = context_limits("structural_campaign")["max_request_bytes"]
    body, base = role_body("supervisor", PRODUCTION)
    assert max_request_bytes_for(body) == STRUCTURAL_MAX_REQUEST_BYTES == 270000
    payload, receipt = pack(body, base)  # no max_bytes: the body's profile decides
    assert receipt["max_request_bytes"] == 270000 >= receipt["request_bytes"]
    assert receipt["layout"]["limits"]["full_row_cap"] == 24
    cap = context_limits("structural_campaign")["full_row_cap"]
    rows = body["task_context"]["input_rows"]
    protected = sum(r["display_reason"] == prio.PROTECTED for r in rows)
    assert len(rows) == max(protected, cap)  # the full view shows up to 24 rows (protected may exceed)
    target_frame = copy.deepcopy(body)
    target_frame["task_context"]["profile"] = "target_frame_campaign"
    assert max_request_bytes_for(target_frame) == MAX_REQUEST_BYTES == 200000
    assert context_limits("target_frame_campaign")["full_row_cap"] == LIMITS["input_rows"] == 16


def test_the_static_block_is_the_same_for_planning_and_control_reviews(modern):
    def control(context):
        from trex.execution.control_actions import ACTION_SCHEMA
        context["action_schema"] = {**ACTION_SCHEMA, "action_enum": ["continue", "extend", "stop"],
                                    "scope": "Existing subjects only"}
        context["review_scope"] = "existing_work_control_only"
    planning, base = role_body("supervisor", SMALL)
    review, _ = role_body("supervisor", SMALL, mutate=control)
    assert planning["task_context"]["action_schema"] != review["task_context"]["action_schema"]
    for budget in (10 ** 7, CORE_REQUEST_BYTES):
        assert pack_request(planning, base, max_bytes=budget)["system"] == pack_request(review, base,
                                                                                         max_bytes=budget)["system"]

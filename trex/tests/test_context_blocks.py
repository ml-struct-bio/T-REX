"""Five-block context: block table, measurement, budgets and the packer's block pass."""
import json

import pytest

from trex.llm import context_blocks as cb
from trex.llm import retention_policy as rp
from trex.llm.context_packing import STEP_IMPLEMENTATIONS, pack_request
from trex.tests.fixtures import prompt_growth as growth


@pytest.fixture
def modern(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)


from trex.tests.fixtures.context_blocks import _body  # noqa: F401


def test_block_table_assigns_every_member_kind():
    assert cb.block_of("task_context.methods") == "S"
    assert cb.block_of("task_context.capabilities") == "S"  # historical input classification
    assert cb.block_of("task_context.method_cards") == "S"
    assert cb.block_of("task_context.context_budget_kb") == "S"
    assert cb.block_of("evidence.presentation") == "S"
    assert cb.block_of("evidence.route_ledger") == "L"
    assert cb.block_of("task_context.lineage_return_summaries") == "L"
    assert cb.block_of("evidence.run_su_count") == "L"  # campaign scalars
    assert cb.block_of("evidence.su_per_gpu_h_recent") == "W"  # the recent window
    assert cb.block_of("task_context.input_rows") == "W"
    assert cb.block_of("task_context.decision_episode_memory") == "W"
    assert cb.block_of("active_hypotheses") == "E"
    assert cb.block_of("task_context.previous_rejections") == "E"
    assert cb.block_of("task_context.evaluation_state") == "A"
    assert cb.block_of("candidates") == "A"
    assert cb.block_of("task_context.some_new_open_work_member") == "A"
    for key in cb.PROTOCOL:
        assert cb.block_of(key) is None


def test_every_block_step_exists_and_reduces_only_members_of_its_block():
    """The declared per-block order reuses packer steps; each step's declared paths are in its block."""
    paths = {}
    for rule in rp.POLICY:
        for _, _, step in rule.stages:
            paths.setdefault(step, set()).add(rule.path)
    for block, steps in cb.BLOCK_STEPS.items():
        for step in steps:
            assert step in STEP_IMPLEMENTATIONS
            assert {cb.block_of(p) for p in paths[step]} == {block}, (block, step, paths[step])


def test_measure_counts_the_system_prompt_in_S_and_reports_unassigned_members():
    body = {"task_context": {"methods": {"a": 1}, "input_rows": [1, 2]}, "evidence": {"route_ledger": {}},
            "active_hypotheses": [], "context_packing": {"x": 1}, "mystery": 1}
    m = cb.measure("SYSTEM", body)
    assert m["system_bytes"] == 6 and m["blocks"]["S"]["bytes"] == 6 + len(cb._encode({"a": 1}))
    assert m["dynamic_bytes"] == sum(m["blocks"][b]["bytes"] for b in cb.DYNAMIC)
    assert m["unassigned"] == ["mystery"] and m["protocol_bytes"] == len(cb._encode({"x": 1}))
    assert cb.measure("SYSTEM", body)["blocks"]["S"]["sha256"] == m["blocks"]["S"]["sha256"]
    assert cb.measure("OTHER", body)["blocks"]["S"]["sha256"] != m["blocks"]["S"]["sha256"]


def test_budgets_scale_the_dynamic_blocks_only():
    for role in ("planner", "supervisor"):
        base = cb.budgets(role)
        assert sum(base[b] for b in cb.DYNAMIC) == cb.DEFAULT_TOTAL_KB * 1000
        wide = cb.budgets(role, 180)
        assert wide["S"] == base["S"] and all(wide[b] == int(base[b] * 1.8) for b in cb.DYNAMIC)


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_block_pass_keeps_the_caps_and_records_every_block(modern, role):
    body, system = _body(role)
    request = pack_request(body, system, max_bytes=10 ** 7, role=role)
    blocks = request["receipt"]["blocks"]
    assert blocks["role"] == role and blocks["budgets"] == cb.budgets(role)
    assert set(blocks["before"]) == set(blocks["after"]) == set(cb.BLOCKS)
    for name in cb.BLOCKS:
        assert blocks["after"][name]["bytes"] <= blocks["before"][name]["bytes"]
    for reduction in blocks["reductions"]:
        assert reduction["step"] in cb.BLOCK_STEPS[reduction["block"]]
    over = [b for b in cb.BLOCKS if blocks["after"][b]["bytes"] > blocks["budgets"][b]]
    assert blocks["over_budget"] == over
    sent = json.loads(request["payload"])
    tc = sent["task_context"]
    # The block caps survive the block pass: full rows are not stubbed, decisions stay listed
    assert tc["input_rows"] and not any(row.get("stub") for row in tc["input_rows"])
    assert len(tc["input_row_index"]["rows"]) <= cb.CAPS["index_rows"]
    episodes = tc["decision_episode_memory"]["items"]
    assert sum("recent_episode" in e.get("retention_reasons", []) for e in episodes) <= cb.CAPS["recent_decisions"]
    if role == "planner":
        assert sent["active_hypotheses"]["shown"] <= cb.CAPS["open_questions"]
    # only the whole-request ceiling runs the retention ladder
    assert all(o.get("block") for o in request["receipt"].get("omissions", []))


def test_a_wider_budget_runs_fewer_block_reductions(modern):
    narrow = pack_request(*_body("planner", budget_kb=100), max_bytes=10 ** 7, role="planner")["receipt"]["blocks"]
    wide = pack_request(*_body("planner", budget_kb=180), max_bytes=10 ** 7, role="planner")["receipt"]["blocks"]
    assert wide["total_kb"] == 180 and wide["budgets"] == cb.budgets("planner", 180)
    assert len(wide["reductions"]) <= len(narrow["reductions"])
    assert wide["dynamic_bytes"]["after"] >= narrow["dynamic_bytes"]["after"]


def test_non_campaign_requests_have_no_block_pass(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    body = {"task_context": {"profile": "target_frame_campaign", "summary_ref": {"local_id": "x"}}, "evidence": {}}
    request = pack_request(body, "SYSTEM")
    assert "blocks" not in request["receipt"]


def test_preflight_checks_the_core_against_the_model_window():
    claude = cb.preflight(requested_model="claude-cli/claude-opus-5", max_output_tokens=32768)
    assert claude["window_source"] == "default" and claude["core_fits"] and not claude["lookup_repack_expected"]
    qwen = cb.preflight(requested_model="vllm/Qwen/Qwen3.6-27B-FP8", max_output_tokens=32768, window_tokens=131072)
    assert qwen["model_kind"] == "qwen" and qwen["limit_tokens"] == int(0.9 * (131072 - 32768 - 256))
    assert qwen["core_fits"] and qwen["core_tokens"] == int((64000 + 100000) / 2.8)
    assert qwen["lookup_repack_expected"]  # a full lookup round re-packs once
    # the local server's default window (65,536) cannot hold the core with a 32k output reservation
    assert not cb.preflight(requested_model="vllm/Qwen/Qwen3.6-27B-FP8", max_output_tokens=32768)["core_fits"]
    assert cb.preflight(requested_model="vllm/Qwen/Qwen3.6-27B-FP8", max_output_tokens=32768,
                        window_tokens=131072, total_kb=180)["core_tokens"] > qwen["core_tokens"]

"""The declared retention policy and the arithmetic byte ceiling.

Synthetic large-scale fixtures (``trex.tests.fixtures.prompt_growth``); they are
not measurements of a production campaign, a provider token window or model quality.
"""
import copy
import json
from pathlib import Path

import pytest

from trex import campaign_contract, planner, supervisor
from trex.decision_context import LIMITS
from trex.llm import retention_policy as rp
from trex.llm.context_limits import context_limits
from trex.llm.context_packing import (CORE_REQUEST_BYTES, DECLARED_TIERS, LOOKUP_RESERVE_BYTES, MAX_REQUEST_BYTES,
                                      REFUSAL_KEY, REFUSAL_MAX_BYTES, REFUSAL_RESERVE_BYTES, STEP_IMPLEMENTATIONS,
                                      STEPS, encode, lookup_cost, pack,
                                      request_bytes)
from trex.llm.context_limits import context_limits as _structural_limits
STRUCTURAL_MAX_REQUEST_BYTES = _structural_limits("structural_campaign")["max_request_bytes"]
STRUCTURAL_CORE_REQUEST_BYTES = _structural_limits("structural_campaign")["core_request_bytes"]
from trex.tests.fixtures import prompt_growth as growth

ROOT = Path(__file__).resolve().parents[2]

from trex.tests.fixtures.retention_policy import PRODUCTION, role_body  # noqa: F401


PRODUCTION_2X = {k: v * 2 for k, v in PRODUCTION.items()}
PRODUCTION_4X = {k: v * 4 for k, v in PRODUCTION.items()}
#: The core is bounded by the declared caps, not by the archive. This constant is a measured
#: regression tripwire, not a decision: the decided bound is the profile's core budget
#: (STRUCTURAL_CORE_REQUEST_BYTES = 167,600). On the PRODUCTION fixture the packed core measures
#: Planner 96,579 / 96,604 B (1x / 4x archive) and Supervisor 91,075 B; the tripwire keeps a
#: fixed margin above the Planner value and moves only by fixed prose changes in the prompt.
#: The core includes, each bounded by a declared cap rather than by the archive: the exact
#: input_row_index entries required before rows are dropped, the per-class coverage receipt,
#: the static_context marker, every ``active_question_dependency`` row
#: (CAPS["protected_input_rows"] = 32, not CORE_CAPS["rows"] = 6) and the whole-archive
#: ``family_route_accounting`` family totals (one entry per qualified family). The COMPACT
#: STATIC CONTEXT block in the system prompt carries the capability receipt notes of every
#: family (static by construction, so not filtered by the dynamic executable flag), the index
#: legend and the header. Production/forcing budgets and the growth tolerance below are separate.
OBSERVED_CORE_CEILING = 96955
#: 4x the archive may not add more than this to the packed core (it adds 8 B today).
CORE_GROWTH_TOLERANCE = 2048


@pytest.fixture
def modern(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)


# --------------------------------------------------------------------------- ceiling

def test_ceiling_is_an_exact_sum_of_three_disjoint_reserves():
    """core + a maximal lookup + the refusals that may follow it == the ceiling."""
    # Structural: 270,000 B and 24 full rows; target-frame: 200,000 B and 16.
    structural_limits, target_frame_limits = context_limits("structural_campaign"), context_limits("target_frame_campaign")
    assert (structural_limits["max_request_bytes"], structural_limits["full_row_cap"]) == (STRUCTURAL_MAX_REQUEST_BYTES, 24) == (270000, 24)
    assert (target_frame_limits["max_request_bytes"], target_frame_limits["full_row_cap"]) == (MAX_REQUEST_BYTES, LIMITS["input_rows"])
    for limits in (structural_limits, target_frame_limits):
        assert limits["lookup_reserve_bytes"] == LOOKUP_RESERVE_BYTES and limits["refusal_reserve_bytes"] == 4096
        assert (limits["core_request_bytes"] + limits["lookup_reserve_bytes"] + limits["refusal_reserve_bytes"]
                == limits["max_request_bytes"])
    assert STRUCTURAL_CORE_REQUEST_BYTES == 167600
    assert MAX_REQUEST_BYTES == 200000
    assert CORE_REQUEST_BYTES + LOOKUP_RESERVE_BYTES + REFUSAL_RESERVE_BYTES == MAX_REQUEST_BYTES
    assert CORE_REQUEST_BYTES == 97600 and LOOKUP_RESERVE_BYTES == 98304 and REFUSAL_RESERVE_BYTES == 4096
    # A refusal is appended after a granted lookup without re-checking the reserve, so
    # the ceiling must hold room for one entry per lookup round.
    assert REFUSAL_RESERVE_BYTES >= LIMITS["max_lookup_rounds"] * REFUSAL_MAX_BYTES
    # The transmitted reserve must cover the raw expansion budget plus JSON escaping.
    assert LOOKUP_RESERVE_BYTES >= LIMITS["max_expanded_bytes"] * 3 // 2


def test_packer_ceiling_is_within_the_frozen_provider_prompt_limit(modern, tmp_path):
    """The packer counts transmitted bytes, ProviderBudget counts raw bytes."""
    from trex import campaign_entry as ce
    from trex.tests.fixtures.cd45_example import copy_example
    template = ce.load_definition(copy_example(tmp_path / "cd45")).template
    limits = template["tranche_controller"]["provider_limits"]
    assert limits["max_prompt_bytes"] == STRUCTURAL_MAX_REQUEST_BYTES  # the structural template's ceiling
    _, body, system = role_body("planner", PRODUCTION)
    from trex.llm.context_packing import pack_request
    request = pack_request(body, system)
    # What ProviderBudget.reserve charges is the transmitted system prompt + "\n" + prompt, unescaped.
    charged = len((request["system"] + "\n" + request["payload"]).encode())
    assert charged < request["receipt"]["request_bytes"] <= STRUCTURAL_MAX_REQUEST_BYTES == limits["max_prompt_bytes"]


# --------------------------------------------------------------------------- the table

def test_table_and_packing_implementations_agree():
    declared = {step for rule in rp.POLICY for step in rule.steps()} | set(rp.LAST_RESORT)
    assert declared == set(STEP_IMPLEMENTATIONS)
    assert [name for name, _ in STEPS] == [name for name, _ in rp.ordered_steps(STEP_IMPLEMENTATIONS)]
    assert DECLARED_TIERS == len(STEPS) - len(rp.LAST_RESORT)
    assert [name for name, _ in STEPS][-len(rp.LAST_RESORT):] == list(rp.LAST_RESORT)


def test_every_row_is_well_formed_and_justified():
    for rule in rp.POLICY:
        assert rule.disposition in (rp.KEEP, rp.COMPACT, rp.DROP)
        assert len(rule.reason) > 15 and rule.reason.endswith("."), rule.path
        assert set(rule.roles) <= {"planner", "supervisor"} and rule.roles
        if rule.disposition == rp.KEEP:
            # A KEEP row is never reduced, so it must not be able to grow with the archive.
            assert not rule.stages and not rule.grows, rule.path
        else:
            # Navigation is recomputed at every tier and may yield its own space
            # before any source reduction. It has no independent evidence content.
            if rule.path == "diagnostics":
                assert rule.disposition == rp.DROP and rule.recomputed and not rule.grows
            else:
                assert rule.stages, rule.path
            assert rule.tiers() == tuple(sorted(rule.tiers())), rule.path
            assert rule.recover, rule.path  # nothing is omitted without a way back


def test_every_growing_member_is_compacted_or_dropped():
    growing = [r.path for r in rp.POLICY if r.grows]
    assert growing, "the table must name the archive-linear members"
    assert all(rp.classify(p).disposition != rp.KEEP for p in growing)


@pytest.mark.slow
@pytest.mark.parametrize("scale", ["production_4day", "production_2x"])
@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_the_table_classifies_every_key_of_both_payloads(modern, role, scale):
    _, body, _ = role_body(role, PRODUCTION if scale == "production_4day" else PRODUCTION_2X)
    assert rp.unclassified(body) == []
    for path in rp.paths(body):
        rule = rp.classify(path, rp.value_at(body, path))
        assert rule is not None and rule.disposition in (rp.KEEP, rp.COMPACT, rp.DROP)


def test_an_unclassified_key_is_reported_and_never_silently_stubbed(modern):
    _, body, system = role_body("planner", PRODUCTION)
    body = copy.deepcopy(body)
    body["task_context"]["an_undeclared_growing_member"] = ["row"] * 8
    assert rp.unclassified(body) == ["task_context.an_undeclared_growing_member"]
    payload, receipt = pack(body, system)
    assert receipt["unclassified_paths"] == ["task_context.an_undeclared_growing_member"]
    # The model is told too: it travels in the transmitted packing receipt.
    assert json.loads(payload)["context_packing"]["unclassified_paths"] == receipt["unclassified_paths"]


def test_keep_rows_cover_the_action_contract_and_the_frozen_identities():
    keep = {r.path for r in rp.POLICY if r.disposition == rp.KEEP}
    required = {"task_context.snapshot_id", "task_context.archive_id", "task_context.summary_ref",
                "task_context.success_hierarchy",
                "task_context.capability_snapshot_sha256", "task_context.method_cards_sha256",
                "task_context.target", "task_context.dispatch_slots",
                "task_context.review_scope", "task_context.ph_tau", "context_expansions", "context_pages"}
    assert required <= keep
    # `task_context.observation_protocols` is COMPACT with one declared stage (`core_view`
    # reduces it at tier 38). The contract it serves -- every protocol id with its
    # executability -- is what the core form keeps, so an observation request still
    # cannot name an unlisted protocol.
    protocols = rp.classify("task_context.observation_protocols")
    assert protocols.disposition == rp.COMPACT
    assert protocols.steps() == ("core_task_context",)
    assert "executable" in protocols.stages[0][1] and not protocols.grows


# --------------------------------------------------------------------------- growth

@pytest.mark.slow
@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_the_packed_core_does_not_grow_with_the_archive(modern, role):
    """The failure the ceiling only delays: a core that grows with results.

    A 4x archive (rows, decisions, open batches, cards, groups, plans, admitted
    parents) may not meaningfully enlarge the packed core.
    """
    sizes = []
    for scale in (PRODUCTION, PRODUCTION_4X):
        _, body, system = role_body(role, scale)
        _, core = pack(body, system, max_bytes=growth.forcing_bytes(role))
        sizes.append(core["request_bytes"])
    assert sizes[1] - sizes[0] <= CORE_GROWTH_TOLERANCE, f"core grew {sizes[1] - sizes[0]} B for a 4x archive"
    # The forcing budget (default core; the Supervisor's adds room for this tick's cards)
    # only drives the ladder to the core; the structural decision bound is STRUCTURAL_CORE_REQUEST_BYTES.
    assert max(sizes) <= growth.forcing_bytes(role) <= STRUCTURAL_CORE_REQUEST_BYTES


@pytest.mark.slow
@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_core_plus_maximal_lookup_plus_maximal_refusals_fits_the_ceiling(modern, role):
    _, body, system = role_body(role, PRODUCTION_2X)
    trial = {**body, "context_expansions": [{"ref": {"archive_id": growth.ARCHIVE, "kind": "result",
                                                     "local_id": "big", "row_sha256": "0" * 64},
                                             "row": {"log": "x" * 60000}}],
             "context_lookup_rounds_remaining": 0}
    trial["context_expansions"][0]["row"]["log"] += "x" * (LOOKUP_RESERVE_BYTES - 8 - lookup_cost(trial, system))
    assert LOOKUP_RESERVE_BYTES - 16 <= lookup_cost(trial, system) <= LOOKUP_RESERVE_BYTES
    refused = {**trial, REFUSAL_KEY: [{"reason": "r" * (REFUSAL_MAX_BYTES // 2 - 40)}
                                      for _ in range(LIMITS["max_lookup_rounds"])]}
    payload, receipt = pack(refused, system)
    assert receipt["request_bytes"] <= STRUCTURAL_MAX_REQUEST_BYTES
    sent = json.loads(payload)
    assert sent["context_expansions"] == trial["context_expansions"]  # lookup rows never altered
    assert len(sent[REFUSAL_KEY]) == LIMITS["max_lookup_rounds"]


@pytest.mark.slow
def test_the_bigger_core_budget_buys_back_evidence(modern):
    """The structural profile's budget retains the full core evidence tier."""
    _, body, system = role_body("planner", PRODUCTION)
    # The core keeps parameter meanings and occupies 97,759 B on this fixture, just
    # beyond the target-frame 97,600 B forcing budget, so use this fixture's structural budget
    # (167,600 B). The separate forced-budget/growth tests enforce their own limits.
    _, core = pack(body, system, max_bytes=STRUCTURAL_CORE_REQUEST_BYTES)
    assert core["transmitted_receipt"]["last_step"] == "core_task_context"
    assert core["transmitted_receipt"]["last_resort"] is False
    # Under a 54,464-byte core budget the same body does not fit at all. The last-resort
    # tiers (core_minimum, core_emergency) never truncate the protected
    # `active_question_dependency` rows, so a budget that can only be met by dropping a
    # decision's exact dependencies is a typed `context_ceiling` failure. The bigger
    # budget is what buys the evidence, and the smaller one cannot silently proceed without it.
    with pytest.raises(ValueError, match="Mandatory context exceeds byte ceiling"):
        pack(body, system, max_bytes=54464)


@pytest.mark.slow
def test_the_receipt_names_the_declared_tier_of_every_omission(modern):
    _, body, system = role_body("supervisor", PRODUCTION)
    _, receipt = pack(body, system, max_bytes=growth.forcing_bytes("supervisor"))
    assert receipt["retention_policy"] == rp.PROFILE
    by_step = {name: tier for tier, (name, _) in enumerate(STEPS, start=1)}
    for omission in receipt["omissions"]:
        assert omission["tier"] == by_step[omission["step"]]
    table = [{"path": r.path, "disposition": r.disposition, "tiers": list(r.tiers()),
              "grows_with_archive": r.grows, "roles": list(r.roles), "reason": r.reason,
              "forms": [form for _, form, _ in r.stages], "recover": r.recover} for r in rp.POLICY]
    assert all(encode(row) for row in table)


def test_all_declared_block_reductions_have_implementations():
    """Every declared block reduction has an implementation and a tier."""
    from trex.llm.context_blocks import BLOCK_STEPS
    from trex.llm.context_packing import STEP_IMPLEMENTATIONS, STEP_TIERS
    for block, steps in BLOCK_STEPS.items():
        for name in steps:
            assert name in STEP_IMPLEMENTATIONS, (block, name)
            assert name in STEP_TIERS, (block, name)

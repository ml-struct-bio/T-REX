"""Per-launch evaluation obligation and context-layer boundaries.

* A tail extension on a launch that is still streaming cannot re-point admission at the tail
  round and cut that launch's canonical L obligation.
* ``evidence_ready`` means the min(16, finals) obligation is met; it is false for a launch whose
  every admitted L is terminal-incomplete.
* A launch's evidence and tail never depend on a molecule another launch owns (the ledger half
  of this lives in ``test_tranches_launch_evaluation_obligation.py``).
* ``_barrier`` returns a typed state for dangling cross-collection keys instead of raising.
* Packing never removes ``active_question_dependency`` rows, and the coverage counters describe
  what is transmitted.
* Whole-run accounting and operational evidence survive packing, so one statistic always covers
  the whole archive.
* ``unclassified_paths`` reach the model, not only the audit, when the body fits.

Synthetic ledgers and the ``prompt_growth`` fixtures only; no GPU, no provider call.
"""
from __future__ import annotations
from trex.decision_rule_profiles import a5x_decision_rules

from copy import deepcopy
import json
from pathlib import Path

import pytest

from trex.decision_context import CORE_CAPS, core_view, prompt_view
from trex.execution.tranches import TrancheLedger, TailRejected
from trex.tests.fixtures.campaign_control import campaign
from trex.tests.fixtures.tranche_controller import bridge
from trex.identity import digest
from trex.llm import retention_policy as rp
from trex.llm.context_packing import MAX_REQUEST_BYTES, encode, pack, request_bytes
from trex.tests.fixtures import prompt_growth as growth

from trex.tests.fixtures.sequence_tranches import complete, drain, make_ledger, reserve, row

ROOT = Path(__file__).resolve().parents[2]
PROTECTED = "active_question_dependency"
#: The ``production_4day`` shape: 32 protected rows, far more
#: than the 12 the stub tier keeps or the 6 the core keeps.
SCALE = dict(n_rows=3000, n_decisions=50, n_failing=15, n_open=30, n_cards=50, n_groups=12,
             n_plans=40, n_admitted=4)


@pytest.fixture
def modern(monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)


# ---------------------------------------------------------------------------
# the tail gate must also require this batch's own round sealed
# ---------------------------------------------------------------------------

def test_a_tail_extension_cannot_re_point_a_still_streaming_launch(tmp_path):
    """``_extend_tail``'s new round becomes ``round_ids[-1]``, which is the round ``offer``
    admits later finals into, so extending a launch whose own round is still open would
    move its remaining 17 finals onto a quota-1 tail: 4 canonical L instead of 16, and
    ``evidence_ready`` true. The refusal keeps the full obligation."""
    ledger = make_ledger(tmp_path, total=400.)
    reserve(ledger, "g")
    ledger.offer("g", rows=[row(ledger, n) for n in range(3)])  # 3 of quota 16, round open
    drain(ledger, batch="g")
    barrier = ledger.barrier()
    # The per-launch barrier lets planning run here, so the tail call is reachable.
    assert barrier["open_round_ids"] and not barrier["blocks_planning"]
    assert not ledger._launch_evidence(ledger.read(), "g")["outstanding_canonical_L"], "the admitted L is drained"

    with pytest.raises(ValueError, match="own round sealed"):
        ledger.evaluate_more("g", request_id="tail_mid", additional_unique=1)
    with pytest.raises(TailRejected) as rejected:
        TrancheLedger._extend_tail(ledger.read(), "g", "tail_mid2", 1)
    assert rejected.value.code == "batch_round_open"
    assert rejected.value.details["batch_id"] == "g"
    assert rejected.value.details["open_round_ids"] == ledger.read()["batches"]["g"]["round_ids"]
    assert rejected.value.details["required_canonical_evaluations"] == 3

    # The launch keeps streaming and keeps its whole obligation.
    ledger.offer("g", rows=[row(ledger, n) for n in range(3, 20)])
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    drain(ledger)
    evidence = ledger._launch_evidence(ledger.read(), "g")
    assert evidence["required_canonical_evaluations"] == 16 == evidence["admitted_canonical_evaluations"]
    assert evidence["complete_canonical_L"] == 16 and evidence["evidence_ready"]
    assert ledger.summary()["batches"]["g"]["unselected_tail"] == 4
    # Now that the launch has ended, the tail is admissible again.
    rid = ledger.evaluate_more("g", request_id="tail_after")
    assert len(ledger.read()["rounds"][rid]["admitted"]) == 4


def test_an_explicit_canonical_L_tail_observation_obeys_the_same_rule(tmp_path):
    """The sibling entry point (``observations.requests._canonical``) obeys the same rule: a tail
    request on a still-streaming launch waits instead of creating and sealing a quota-1 round."""
    from trex.observations.requests import ObservationRejected, _canonical

    ledger = make_ledger(tmp_path, total=400.)
    reserve(ledger, "g")
    reserve(ledger, "h")
    ledger.offer("g", rows=[row(ledger, n) for n in range(3)])
    ledger.offer("h", rows=[row(ledger, n) for n in range(100, 103)])
    drain(ledger)
    # g has ended (round sealed: launch_final_enumeration_closed); h is still streaming into an open round.
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    adapter = type("A", (), {"observation_profile": "L"})()
    item = {"protocol_id": "L", "request_id": "o1"}

    def admit(batch_id, n, decision_id):
        state = ledger.read()
        tail_row = dict(row(ledger, n), selection="not_selected")
        return _canonical(adapter, state, state["batches"][batch_id], tail_row, item, {}, decision_id)

    assert admit("g", 300, "d1")["mode"] == "canonical_primary_admission"
    # The request waits instead of truncating the streaming launch.
    state = ledger.read()
    tail_row = dict(row(ledger, 301), selection="not_selected")
    waiting = _canonical(adapter, state, state["batches"]["h"], tail_row, item, {}, "d2")
    assert waiting["mode"] == "deferred_canonical_admission" and waiting["obligation_id"] is None
    assert waiting["rounds_sealed"] is False and waiting["reserved_gpu_h"] == 0.
    assert len(state["batches"]["h"]["round_ids"]) == 1, "no tail round while h streams"
    assert [r["kind"] for r in state["batches"]["h"]["deferred_tail_requests"]] == ["row"]
    assert ObservationRejected  # the typed rejection type is still the import surface


def test_the_supervisor_rejection_surface_names_batch_round_open():
    """``control_actions`` maps a ``TailRejected`` to ``fail(exc.code, ...)``, so the
    typed code reaches ``previous_rejections`` unchanged; the ledger API keeps its own
    distinguishable message. Pinned here so neither mapping silently collapses."""
    import re
    source = (ROOT / "trex/execution/control_actions.py").read_text().replace("'", '"')
    # The verb bodies live in apply_one; the mapping is pinned.
    # Only "this batch is not ready yet" waits; every other code is a typed rejection.
    assert re.search(r"except TailRejected as exc:\n\s+if exc\.code not in \{\"batch_L_outstanding\", "
                     r"\"batch_round_open\"\}:\n\s+raise fail\(exc\.code, str\(exc\), \*\*exc\.details\) from exc",
                     source)
    tranches = (ROOT / "trex/execution/tranches.py").read_text().replace("'", '"')
    assert tranches.count('TailRejected("batch_round_open"') == 1
    assert 'if exc.code == "batch_round_open":' in tranches


# ---------------------------------------------------------------------------
# evidence_ready means the obligation is met, not merely closed
# ---------------------------------------------------------------------------

def test_evidence_ready_is_false_while_the_obligation_is_short(tmp_path):
    """A sealed round after one admitted L, then 19 more finals: ``sealed and not outstanding``
    alone would report established evidence on 1/16. The round seals at launch end (final
    charge after one final); the 19 finals arrive after it, as ``observe_generation`` offers
    result rows first seen after a launch's final charge."""
    ledger = make_ledger(tmp_path, total=400.)
    reserve(ledger, "g")
    ledger.offer("g", rows=[row(ledger, 0)])
    drain(ledger)
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    assert ledger._launch_evidence(ledger.read(), "g")["evidence_ready"], "1 final, 1 admitted: the obligation is met"

    ledger.offer("g", rows=[row(ledger, n) for n in range(1, 20)])
    evidence = ledger._launch_evidence(ledger.read(), "g")
    assert evidence["rounds_sealed"] and not evidence["outstanding_canonical_L"]
    assert evidence["required_canonical_evaluations"] == 16 and evidence["admitted_canonical_evaluations"] == 1
    assert not evidence["evidence_ready"], "the min(16, finals) obligation is not met"
    assert ledger.barrier()["launches_awaiting_evidence"] == ["g"]
    # The shortfall is a count the model can check, not only a boolean.
    summary = ledger.summary()["batches"]["g"]
    assert summary["required_canonical_evaluations"] == 16 and summary["admitted_canonical_evaluations"] == 1
    assert not summary["evidence_ready"]

    # Admitting the rest of the obligation closes it.
    ledger.evaluate_more("g", request_id="tail", additional_unique=16)
    drain(ledger)
    assert ledger._launch_evidence(ledger.read(), "g")["evidence_ready"]


def test_the_obligation_denominator_counts_distinct_sequences(tmp_path):
    """An obligation is per molecule, so a repeated final cannot carry a second one and
    must not make the launch permanently short of its own denominator."""
    ledger = make_ledger(tmp_path, total=400.)
    reserve(ledger, "g")
    rows = [row(ledger, n) for n in range(3)] + [row(ledger, 1, local_id="dup1", ordinal=3)]
    ledger.offer("g", rows=rows)
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    drain(ledger)
    evidence = ledger._launch_evidence(ledger.read(), "g")
    assert len(ledger.read()["batches"]["g"]["final_rows"]) == 4
    assert evidence["required_canonical_evaluations"] == 3 == evidence["admitted_canonical_evaluations"]
    assert evidence["evidence_ready"]


def test_a_launch_with_no_valid_observation_is_not_ready_evidence(tmp_path):
    """Four terminal-incomplete observations, quarantined so the campaign continues.
    The obligation is *closed*, but there is no evidence to be ready."""
    ledger = make_ledger(tmp_path, total=400.)
    reserve(ledger, "g")
    ledger.offer("g", rows=[row(ledger, n) for n in range(4)])
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    oids = [oid for oid, o in ledger.read()["obligations"].items() if o["status"] == "queued"]
    for oid in oids:
        ledger.claim_evaluation(oid, token=f"t{oid}")
        ledger.finish_evaluation(oid, token=f"t{oid}", cumulative_gpu_h=.004,
                                 failure_reason="bad input", failure_class="input_invalid")
    ledger.quarantine_and_continue(request_id="q", obligation_ids=oids, evidence_sha256=digest("q"))
    evidence = ledger._launch_evidence(ledger.read(), "g")
    summary = ledger.summary()["batches"]["g"]
    assert summary["obligation_closed"] and not summary["tranche_evaluation_complete"]
    assert evidence["terminal_incomplete_canonical_L"] == 4 and evidence["complete_canonical_L"] == 0
    assert not evidence["evidence_ready"] and not summary["evidence_ready"]
    assert not ledger.barrier()["blocks_planning"], "quarantine still releases planning"


def test_the_prompt_carries_the_two_terms_of_the_obligation(tmp_path, campaign):
    """The batch view keeps the counts that make ``evidence_ready`` checkable, and the
    ``evidence_readiness`` block states the obligation and the launches below it."""
    from trex.decision_context import _batch_counts

    ledger = make_ledger(tmp_path, total=400.)
    reserve(ledger, "g")
    ledger.offer("g", rows=[row(ledger, n) for n in range(20)])
    counts = _batch_counts(ledger.summary()["batches"]["g"])
    assert counts["required_canonical_evaluations"] == 16 and counts["admitted_canonical_evaluations"] == 16
    assert "evidence_ready" in counts
    _, evidence = campaign
    readiness = evidence.task_context["decision_focus"]["evidence_readiness"]
    assert "min(16, that launch's unique final sequences) canonical L admitted" in readiness["launch_evaluation_obligation"]
    assert "launches_below_obligation" in readiness


# ---------------------------------------------------------------------------
# a defensive barrier
# ---------------------------------------------------------------------------

def test_a_dangling_reference_is_a_state_not_a_KeyError(tmp_path):
    """``_barrier`` reads ``_launch_evidence`` for every batch on every controller tick;
    a dangling id must not turn it into an untyped crash."""
    ledger = make_ledger(tmp_path, total=400.)
    reserve(ledger, "g")
    ledger.offer("g", rows=[row(ledger, n) for n in range(2)])
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    drain(ledger)
    assert ledger._launch_evidence(ledger.read(), "g")["evidence_ready"]
    state = ledger.read()
    state["batches"]["g"]["observation_ids"].append("deadbeef" * 8)
    evidence = TrancheLedger._launch_evidence(state, "g")
    assert evidence["unresolved_reference_count"] == 1 and not evidence["evidence_ready"]
    barrier = TrancheLedger._barrier(state)
    assert barrier["launches_awaiting_evidence"] == ["g"] and not barrier["blocks_planning"]


# ---------------------------------------------------------------------------
# protected rows survive every tier, honestly counted
# ---------------------------------------------------------------------------

def _role_body(role, scale=None):
    from trex import campaign_contract, planner, supervisor

    context = growth.build_context(**(scale or SCALE))
    evidence = growth.evidence(context)
    if role == "planner":
        body = json.loads(planner.build_user_prompt(evidence, growth.active_cards((scale or SCALE)["n_cards"]), []))
    else:
        hypotheses, candidates = growth.supervisor_inputs(context, families_per_card=2)
        body = json.loads(supervisor.build_user_prompt(evidence, hypotheses, candidates))
    return context, body, campaign_contract.system_prompt(role)


def _protected(rows):
    return [r for r in rows if r.get("display_reason") == PROTECTED]


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_packing_never_removes_an_active_question_dependency_row(modern, role):
    """At the ``production_4day`` scale packing keeps every protected row, and the
    transmitted counters match what is sent."""
    _, body, system = _role_body(role)
    unpacked = body["task_context"]["input_rows"]
    before = len(_protected(unpacked))
    assert before, "the fixture must actually produce protected rows"
    payload, receipt = pack(body, system)
    sent = json.loads(payload)["task_context"]
    assert receipt["changed"], "this scale must exercise the reduction ladder"
    kept = _protected(sent["input_rows"])
    assert len(kept) == before, f"{before - len(kept)} protected rows were removed"
    coverage = sent["input_row_coverage"]
    assert coverage["protected_shown"] == len(kept)
    assert coverage["shown"] == len(sent["input_rows"])
    assert {digest(r["ref"]) for r in kept} == {digest(r["ref"]) for r in _protected(unpacked)}


def test_the_core_view_keeps_protected_rows_and_restates_the_counters(modern):
    """The core view, entered on every granted lookup, keeps every protected row and restates the counters."""
    context = growth.build_context(**SCALE)
    view = prompt_view(context)
    protected = _protected(view["input_rows"])
    assert len(protected) > CORE_CAPS["rows"]
    core = core_view(view, supervisor=False)
    kept = _protected(core["input_rows"])
    assert len(kept) == len(protected)
    assert core["input_row_coverage"]["protected_shown"] == len(kept)
    assert core["input_row_coverage"]["shown"] == len(core["input_rows"])
    assert core["input_row_coverage"]["protected_omitted"] == view["input_row_coverage"]["protected_omitted"]
    # Stub form is still a stub: exact ref and exact metrics, no citation_key.
    by_ref = {digest(r["ref"]): r for r in view["input_rows"]}
    for shown in core["input_rows"]:
        assert "citation_key" not in shown
        assert shown["metrics"] == by_ref[digest(shown["ref"])]["metrics"]


@pytest.mark.slow
def test_the_last_resort_tier_keeps_every_protected_row_or_refuses(modern):
    """The last-resort tiers keep every protected row or refuse.

    Cutting protected rows would turn exact dependencies of open questions into fewer, which
    contradicts the never-remove contract: retrievable by a later lookup is not the same as
    read for this decision. A budget that can only be met by dropping a protected row is a
    typed ``context_ceiling`` failure instead of a quieter answer on less evidence.
    """
    _, body, system = _role_body("planner")
    before = _protected(body["task_context"]["input_rows"])
    assert before, "the fixture must carry protected rows for this to mean anything"
    with pytest.raises(ValueError, match="Mandatory context exceeds byte ceiling"):
        pack(body, system, max_bytes=54464)
    # At the real budget every protected row is transmitted and the counters say so.
    payload, receipt = pack(body, system)
    sent = json.loads(payload)["task_context"]
    kept = _protected(sent["input_rows"])
    assert len(kept) == len(before)
    coverage = sent["input_row_coverage"]
    assert coverage["protected_shown"] == len(kept)
    # Packing adds nothing to the omission: whatever `protected_omitted` already was at
    # selection (CAPS["protected_input_rows"] bounds how many reach the view at all) is
    # exactly what it still is after the ladder.
    assert coverage["protected_omitted"] == body["task_context"]["input_row_coverage"]["protected_omitted"]
    # The transmitted counters are stated separately from the selection ones.
    assert coverage["transmitted"]["input_rows"] == len(sent["input_rows"])
    assert coverage["selection_receipt"]["stage"] == "selection_before_packing"


def test_core_minimum_itself_no_longer_truncates_the_protected_set(modern):
    """``_core_minimum`` keeps all three protected rows of a small body and omits none."""
    from trex.llm.context_packing import _core_minimum
    body = {"task_context": {
        "profile": "structural_campaign", "presentation": {"form": "packed_core"},
        "input_rows": [{"display_reason": PROTECTED, "ref": {"local_id": str(i)}} for i in range(3)],
        "input_row_coverage": {"shown": 3, "total": 3, "protected_shown": 3, "protected_omitted": 0}}}
    _core_minimum(body)
    assert len(_protected(body["task_context"]["input_rows"])) == 3
    assert body["task_context"]["input_row_coverage"]["protected_omitted"] == 0


def test_dropping_a_protected_row_moves_it_into_protected_omitted():
    """The counters are recomputed wherever the list shrinks, in both directions."""
    from trex.decision_context import recount_protected

    rows = [{"display_reason": PROTECTED}, {"display_reason": PROTECTED}, {"display_reason": "fill"}]
    assert recount_protected({"protected_omitted": 97}, rows, rows) == {
        "protected_shown": 2, "protected_omitted": 97}
    assert recount_protected({"protected_omitted": 97}, rows, rows[1:]) == {
        "protected_shown": 1, "protected_omitted": 98}


# ---------------------------------------------------------------------------
# one statistic always covers the whole archive
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_whole_run_accounting_and_operational_evidence_survive_packing(modern, role):
    _, body, system = _role_body(role)
    # Explicit synthetic observations exercise retention, not source qualification.
    accounting = {"complexa_beam": {"owned_su": 3, "native_gpu_h": 2.,
                                   "canonical_evaluation_gpu_h": .5}}
    execution = {"by_family": {"complexa_beam": {"failure_categories": {"oom": 2}}}}
    body["evidence"]["family_route_accounting"] = deepcopy(accounting)
    body["evidence"]["execution_realization"] = deepcopy(execution)
    payload, receipt = pack(body, system)
    evidence = json.loads(payload)["evidence"]
    assert evidence["family_route_accounting"] == accounting
    assert evidence["execution_realization"] == execution
    assert "method_health" not in evidence
    scope = (evidence.get("presentation") or {}).get("statistics_scope") or evidence.get("statistics_scope")
    assert scope and "Whole-run" in scope["family_route_accounting"]


def test_current_retention_contract_names_both_existing_owners():
    for path in ("evidence.family_route_accounting", "evidence.execution_realization"):
        assert rp.classify(path).disposition == rp.KEEP
    assert not any(row.path == "evidence.method_health" for row in rp.POLICY)
    assert rp.classify("evidence.axis_stats").disposition == rp.COMPACT


def test_an_unbounded_evidence_string_is_not_silently_kept_by_the_catch_all():
    assert rp.classify("evidence.anything", 3) is rp.EVIDENCE_SCALAR
    assert rp.classify("evidence.anything", "x" * 10) is rp.EVIDENCE_SCALAR
    assert rp.classify("evidence.anything", "x" * (rp.EVIDENCE_SCALAR_MAX_CHARS + 1)) is None


# ---------------------------------------------------------------------------
# an unclassified key reaches the model, not only the audit
# ---------------------------------------------------------------------------

def test_an_unclassified_key_is_stamped_into_a_body_that_fits():
    """A request that fits carries the stamped payload, so a member with no declared
    retention rule reaches the model as well as the audit -- in the early-campaign
    ticks where a new field is most likely to appear."""
    clean = {"task_context": {"summary_ref": {"archive_id": "a", "row_sha256": "s"}}, "evidence": {}}
    assert rp.unclassified(clean) == []
    payload, receipt = pack(clean, "system")
    assert request_bytes("system", encode(clean)) <= MAX_REQUEST_BYTES, "this case must take the fit path"
    assert receipt["changed"] is False and "context_packing" not in json.loads(payload)

    body = json.loads(encode(clean))
    body["evidence"]["brand_new_growing_member"] = {"rows": [1, 2, 3]}
    assert rp.unclassified(body) == ["evidence.brand_new_growing_member"]
    payload, receipt = pack(body, "system")
    sent = json.loads(payload)
    assert receipt["changed"] is False
    assert receipt["unclassified_paths"] == ["evidence.brand_new_growing_member"]
    assert sent["context_packing"]["unclassified_paths"] == ["evidence.brand_new_growing_member"]
    assert sent["evidence"]["brand_new_growing_member"] == {"rows": [1, 2, 3]}, "nothing else changed"
    # A body that is not a request envelope has nothing to stamp: audit receipt only.
    payload, receipt = pack({"exact": [1.5, "Ωμ", None]}, "system")
    assert json.loads(payload) == {"exact": [1.5, "Ωμ", None]}
    assert receipt["unclassified_paths"] == ["exact"] and receipt["changed"] is False

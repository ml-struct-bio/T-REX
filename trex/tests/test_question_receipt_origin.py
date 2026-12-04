"""Archive-scoped question completion and shared-input compatibility.

Completed states are constructed fixtures; the real completion/observation readers
run without predictor, provider, or completion stubs.
"""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from trex.candidate_hypotheses import hypothesis_ref
from trex.execution import campaign_runtime as runtime
from trex.identity import RecordRef, digest
from trex.observations.requests import _alias
from trex.schemas import ActionCandidate, HypothesisCard, to_jsonable


LOCAL = "11111111-1111-4111-8111-111111111111"
FOREIGN = "22222222-2222-4222-8222-222222222222"


def _setup(source="local"):
    card = HypothesisCard("Q1", 1, "Measure this question's descendants.", [],
        requested_observations=[{"request_id": "request-Q1", "kind": "af2_refold",
            "protocol_id": "canonical", "input_role": "generated_descendants"}])
    local = hypothesis_ref(card, archive_id=LOCAL)
    foreign = hypothesis_ref(card, archive_id=FOREIGN)
    refs = {
        "local": [local], "foreign": [foreign], "mixed": [foreign, local],
        "other-question": [RecordRef(LOCAL, "hypothesis", "Q2", local.row_sha256)],
        "source-free": [],
    }
    raw = to_jsonable(ActionCandidate("local-batch", refs[source], None, "complexa_beam", {}))
    receipt = RecordRef(LOCAL, "receipt", "completed-L", digest("completed-L")).to_dict()
    batch = {"candidate_id": "local-batch", "approved_candidate": raw,
        "batch_sealed": True, "observation_ids": ["obligation-local"],
        "round_ids": ["round-local"]}
    state = {"archive_id": LOCAL, "batches": {"local-batch": batch},
        "rounds": {"round-local": {"tranche_sealed": True}},
        "obligations": {"obligation-local": {"status": "complete", "receipt_ref": receipt}},
        "advisory_observations": {}}
    adapter = SimpleNamespace(origin=LOCAL, config={"campaign": {"observation_protocols": {
        "canonical": {"kind": "af2_refold", "qualified": True, "executable": True, "status": "qualified"}}}})
    return adapter, card, state


@pytest.mark.parametrize("source,expected", [
    ("local", "observed"), ("foreign", "unobserved"), ("mixed", "observed"),
    ("other-question", "unobserved"), ("source-free", "unobserved"),
])
def test_question_completion_uses_current_typed_sources_and_known_archive(source, expected):
    adapter, card, state = _setup(source)
    original, original_hash = deepcopy(state), digest(state)
    result = runtime.derived_request_completion(adapter, card, state=state)
    assert result["observation_request_status"] == expected
    if expected == "observed":
        assert result["request_receipts"][0]["obligation_ids"] == ["obligation-local"]
    else:
        assert result["request_receipts"] == []
    assert state == original and digest(state) == original_hash


@pytest.mark.parametrize("origin_form", ["missing", "none"])
def test_unknown_adapter_origin_keeps_existing_grouping(origin_form):
    adapter, card, state = _setup("foreign")
    if origin_form == "missing":
        del adapter.origin
    else:
        adapter.origin = None
    assert runtime.derived_request_completion(adapter, card, state=state)["observation_request_status"] == "observed"


@pytest.mark.parametrize("change,expected", [
    ("round-unsealed", "incomplete"), ("observation-pending", "incomplete"),
    ("no-observations", "incomplete"), ("protocol-unqualified", "unobserved"),
])
def test_local_scope_preserves_existing_completion_requirements(change, expected):
    adapter, card, state = _setup()
    if change == "round-unsealed":
        state["rounds"]["round-local"]["tranche_sealed"] = False
    elif change == "observation-pending":
        state["obligations"]["obligation-local"]["status"] = "pending"
    elif change == "no-observations":
        state["batches"]["local-batch"]["observation_ids"] = []
    else:
        adapter.config["campaign"]["observation_protocols"]["canonical"].update(qualified=False,executable=False,status="unqualified")
    assert runtime.derived_request_completion(adapter, card, state=state)["observation_request_status"] == expected


@pytest.mark.parametrize("foreign_status", ["complete", "pending"])
def test_foreign_same_id_batch_cannot_supply_or_hold_local_completion(foreign_status):
    adapter, card, state = _setup()
    foreign = deepcopy(state["batches"]["local-batch"])
    foreign.update(candidate_id="foreign-batch",
        approved_candidate=to_jsonable(ActionCandidate("foreign-batch",
            [hypothesis_ref(card, archive_id=FOREIGN)], None, "complexa_beam", {})),
        observation_ids=["obligation-foreign"], round_ids=["round-foreign"])
    state["batches"] = {"foreign-batch": foreign, **state["batches"]}
    state["rounds"]["round-foreign"] = {"tranche_sealed": True}
    state["obligations"]["obligation-foreign"] = {
        "status": foreign_status,
        "receipt_ref": RecordRef(LOCAL, "receipt", "foreign-L", digest("foreign-L")).to_dict()}
    before = deepcopy(state)
    result = runtime.derived_request_completion(adapter, card, state=state)
    assert result["observation_request_status"] == "observed"
    assert result["request_receipts"][0]["obligation_ids"] == ["obligation-local"]
    assert state == before


def test_local_earlier_revision_still_completes_the_same_logical_question():
    adapter, card, state = _setup()
    prior = hypothesis_ref(replace(card, description="Earlier description."), archive_id=LOCAL)
    assert prior.row_sha256 != hypothesis_ref(card, archive_id=LOCAL).row_sha256
    state["batches"]["local-batch"]["approved_candidate"]["hypothesis_refs"] = [prior.to_dict()]
    assert runtime.derived_request_completion(adapter, card, state=state)["observation_request_status"] == "observed"


def test_question_completion_reads_one_ledger_snapshot():
    adapter, card, state = _setup()
    reads = []
    def read():
        reads.append(True)
        return deepcopy(state)
    adapter.ledger = SimpleNamespace(read=read)
    assert runtime.derived_request_completion(adapter, card)["observation_request_status"] == "observed"
    assert reads == [True]


def test_a_closed_complexa_final_whose_own_af2_check_failed_does_not_complete_the_question():
    adapter, card, state = _setup()
    state["obligations"]["obligation-local"]["inline_evaluation_status"] = "failed"
    result = runtime.derived_request_completion(adapter, card, state=state)
    assert result["observation_request_status"] == "incomplete"
    assert result["request_receipts"][0]["receipt_refs"] == []


@pytest.mark.parametrize("foreign_batch", [False, True])
@pytest.mark.parametrize("difference", [None, "input-ref", "seeds", "protocol"])
def test_explicit_input_reuse_across_questions_preserves_exact_request_matching(foreign_batch, difference):
    adapter, card, state = _setup("foreign")
    if not foreign_batch:
        state["batches"] = {}
    shared_request = {"request_id": "shared-request", "kind": "complex_prediction",
        "protocol_id": "full-protocol",
        "input_ref": RecordRef(LOCAL, "result", "shared-pose", digest("pose")).to_dict(),
        "sample_models": [0], "sample_seeds": [0]}
    measured_receipt = {"result_ref": RecordRef(LOCAL, "result", "measured-pose", digest("measured")).to_dict()}
    state["advisory_observations"] = {"shared-observation": {
        "observation_id": "shared-observation", "status": "complete",
        "aliases": [_alias(shared_request)], "receipt": measured_receipt,
        "requests": [{"hypothesis_id": "another-question",
            "hypothesis_ref": hypothesis_ref(card, archive_id=FOREIGN).to_dict()}]}}
    request = deepcopy(shared_request)
    if difference == "input-ref":
        request["input_ref"]["row_sha256"] = digest("different-pose")
    elif difference == "seeds":
        request["sample_seeds"] = [1]
    elif difference == "protocol":
        request["protocol_id"] = "other-protocol"
    before = deepcopy(state)
    for qid in ("Q1", "Q2"):
        question = replace(card, hypothesis_id=qid,
            requested_observations=[{**request, "request_id": "request-" + qid}])
        result = runtime.derived_request_completion(adapter, question, state=state)
        assert result["observation_request_status"] == ("observed" if difference is None else "unobserved")
        if difference is None:
            assert result["request_receipts"][0]["request_id"] == "request-" + qid
            assert result["request_receipts"][0]["receipt_refs"] == [measured_receipt]
        else:
            assert result["request_receipts"] == []
    assert state == before


def test_controller_copies_of_the_setup_do_not_change_the_question_receipts():
    """An SU repeat or idle fill copies the question's candidate; it is not the question's own launch."""
    adapter, card, state = _setup("local")
    expected = runtime.derived_request_completion(adapter, card, state=deepcopy(state))
    for n, kind in enumerate(("su_repeat", "idle_fill")):
        copy = deepcopy(state["batches"]["local-batch"])
        copy.update(candidate_id=f"copy-{n}", batch_sealed=False, observation_ids=[f"obligation-copy-{n}"],
                    round_ids=[f"round-copy-{n}"],
                    su_repeat_origin={"kind": kind} if kind == "idle_fill" else {"origin_result_id": "r"})
        state["batches"][f"copy-{n}"] = copy
        state["rounds"][f"round-copy-{n}"] = {"tranche_sealed": False}
        state["obligations"][f"obligation-copy-{n}"] = {"status": "running", "receipt_ref": None}
    assert runtime.controller_copy(state["batches"]["copy-0"]) and runtime.controller_copy(state["batches"]["copy-1"])
    assert not runtime.controller_copy(state["batches"]["local-batch"])
    result = runtime.derived_request_completion(adapter, card, state=state)
    assert result == expected and result["observation_request_status"] == "observed"
    assert result["request_receipts"][0]["obligation_ids"] == ["obligation-local"]


def test_the_llm_view_of_long_receipt_lists_keeps_counts_only():
    from trex.decision_context import RECEIPT_LIST_SHOWN, compact_question, question_stub, receipts_view
    short = {"request_id": "r", "status": "complete", "protocol_id": "canonical",
             "obligation_ids": ["o1", "o2"], "receipt_refs": [{"local_id": "x"}]}
    long = dict(short, status="incomplete", obligation_ids=[f"o{n}" for n in range(RECEIPT_LIST_SHOWN + 1)])
    assert receipts_view([short]) == [{**short, "obligation_count": 2, "completed_receipt_count": 1}]
    view = receipts_view([long])[0]
    assert "obligation_ids" not in view and view["obligation_count"] == RECEIPT_LIST_SHOWN + 1
    assert view["receipt_refs"] == [{"local_id": "x"}] and view["status"] == "incomplete"
    question = {"hypothesis_id": "Q1", "observation_request_status": "incomplete", "request_receipts": [long]}
    for shown in (compact_question(question), question_stub(question)):
        assert shown["request_receipts"] == [view] and shown["observation_request_status"] == "incomplete"
    assert question["request_receipts"] == [long]  # the source question is not changed

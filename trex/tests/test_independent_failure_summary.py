"""Compact, execution-scoped independent failure facts; synthetic CPU records only."""
from copy import deepcopy
from dataclasses import replace
from functools import partial
import json
from unittest.mock import MagicMock
import pytest
from trex import planner, supervisor
from trex.execution import campaign_runtime as runtime
from trex.execution.failure_evidence import failure_summary, compact_result_failure
from trex.methods.evidence import evaluation_feedback, bind_failure_refs
from trex.identity import RecordRef, digest
from trex.schemas import ResultRecord, to_jsonable
from trex.context_profiles import SHARED_EVIDENCE
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
from trex.llm.decision_sharing import present, expand
from trex.tests.fixtures.excluded_evaluation_lookup import record
from trex.tests.fixtures.campaign_control import bridge, campaign
from trex.tests.fixtures.lookup_dialogue import reply
from trex.tests.fixtures.reference_transport_runtime import wire_reply
from trex.reference_transport import AliasDialogue
from trex.tests.fixtures.planner_reply import planner_reply

ORIGIN = "00000000-0000-0000-0000-000000000001"

def failed(name="R41", category="oom", config=None):
    row = record(name, metrics={}, exit_status="nonzero_exit")
    bins = {**row.bins, "failure_phase": "backend_execution",
            "failure_excerpt": "CUDA out of memory", "worker_launch_key": "worker-"+name}
    if category is not None:
        bins["failure_category"] = category
    if config is not None:
        bins["effective_launch_config"] = json.dumps(config)
    return replace(row, bins=bins)

def entries(rows):
    return [(RecordRef(ORIGIN, "result", r.result_id, digest(to_jsonable(r))), to_jsonable(r)) for r in rows]


def test_counts_own_configs_and_originals_survive_without_duplicate_total():
    rows = [failed("A", config={"requested_config":{"num_recycles":8}, "effective_config":{"num_recycles":5}}),
            failed("B", category="parser", config={"effective_config":{"num_recycles":2}}),
            failed("C", category=None)]
    rows.append(replace(failed("settlement"), bins={"accounting_only":"1"}))
    before = deepcopy(rows)
    summary = evaluation_feedback(rows+[rows[0]])
    main = next(g for g in summary["protocols"] if g["critic_usage"] == "evaluation_only")
    assert main["failures"]["by_category"] == {"oom":1,"parser":1,"unresolved":1}
    assert "failed_evaluations" not in main and "failure_examples" not in main
    assert [r["result_id"] for r in main["failures"]["examples"]] == ["B","C"]
    assert main["failures"]["examples"][0]["config"] == {"effective_config":{"num_recycles":2}}
    assert main["failures"]["examples"][1]["config"] is None
    assert sum(g["recorded_gpu_h"] for g in summary["protocols"]) == pytest.approx(.4)
    bound = bind_failure_refs(summary, entries(rows))
    assert bind_failure_refs(bound, entries(rows)) == bound
    for g in bound["protocols"]:
        for example in g["failures"]["examples"]:
            assert "result_id" not in example and "exit_status" not in example
            ref = RecordRef.from_json(example["ref"])
            source = next(r for r in rows if r.result_id == ref.local_id)
            assert ref.row_sha256 == digest(to_jsonable(source))
            assert {k:example[k] for k in ("category","config","reason")} == compact_result_failure(source)
    assert rows == before

@pytest.mark.parametrize("config", ["{broken", "null", "[]", '{"effective_config":{"x":NaN}}'])
def test_invalid_settings_are_unknown_not_defaults(config):
    row = failed()
    row = replace(row, bins={**row.bins, "effective_launch_config":config})
    assert evaluation_feedback([row])["protocols"][0]["failures"]["examples"][0]["config"] is None

@pytest.mark.parametrize("damage", ["hash", "archive", "config_type", "missing"])
def test_exact_binding_never_substitutes_a_newer_or_other_failure(damage):
    row = failed(config={"effective_config":{"x":1}})
    bound = bind_failure_refs(evaluation_feedback([row]), entries([row]))
    if damage == "missing":
        with pytest.raises(ValueError, match="absent"):
            bind_failure_refs(bound, [])
        return
    ex = bound["protocols"][0]["failures"]["examples"][0]
    if damage == "config_type":
        ex["config"]["effective_config"]["x"] = True
    else:
        ex["ref"]["row_sha256" if damage == "hash" else "archive_id"] = (
            digest("another") if damage == "hash" else "00000000-0000-0000-0000-000000000002")
    with pytest.raises(ValueError):
        bind_failure_refs(bound, entries([row]))


def shared_body():
    cfg = {"requested_config":{f"setting_{i}":i for i in range(30)},
           "effective_config":{f"setting_{i}":i for i in range(30)}}
    row = failed(config=cfg)
    block = bind_failure_refs(evaluation_feedback([row]), entries([row]))
    failure = failure_summary(row)
    failure["detail_ref"] = entries([row])[0][0].to_dict()
    return {"task_context":{"profile":"structural_campaign"},
            "evidence":{"independent_evaluations":block,
                "execution_realization":{"work_records":{"entries":[{"failure":failure}]}}}}


def test_shared_same_raw_failure_has_one_displayed_facts_owner_and_exact_roundtrip():
    body = shared_body()
    before = deepcopy(body)
    shown, meta = present(body)
    example = shown["evidence"]["independent_evaluations"]["protocols"][0]["failures"]["examples"][0]
    assert meta["changed"] and meta["saved_transmitted_bytes"] > 0
    assert "failure_facts_ref" in example
    assert not {"category","config","reason"} & example.keys()
    assert expand(shown) == body == before
    broken = deepcopy(shown)
    broken["evidence"]["independent_evaluations"]["protocols"][0]["failures"]["examples"][0]["ref"]["row_sha256"] = digest("other")
    with pytest.raises(ValueError):expand(broken)

@pytest.mark.parametrize("damage", ["worker_ref", "config", "type"])
def test_different_refs_or_fact_values_never_share(damage):
    body = shared_body()
    failure = body["evidence"]["execution_realization"]["work_records"]["entries"][0]["failure"]
    if damage == "worker_ref":failure["detail_ref"]["row_sha256"] = digest("another-worker")
    else:failure["execution"]["configuration"]["effective_config"]["setting_1"] = True if damage == "type" else 99
    shown, _ = present(body)
    assert "failure_facts_ref" not in shown["evidence"]["independent_evaluations"]["protocols"][0]["failures"]["examples"][0]
    assert expand(shown) == body

@pytest.mark.parametrize("role", ["planner","supervisor"])
@pytest.mark.parametrize("reference_profile", ["full_refs", "aliases"])
@pytest.mark.parametrize("bridge", [STRUCTURAL_BINDER_PROFILE], indirect=True)
def test_both_roles_receive_failure_facts_without_reading_all_raw_records(campaign, monkeypatch, role, reference_profile):
    adapter, evidence = campaign
    adapter.config["campaign"]["context_profile"] = SHARED_EVIDENCE
    adapter.config["campaign"]["reference_profile"] = reference_profile
    original = next(adapter.archive.iter_records(ResultRecord))
    rows = [replace(failed("R"+str(i), config={"effective_config":{"num_recycles":i+1}}),
                    result_id="esmfold2_fast_"+digest(str(i))[:24], target_id=original.target_id)
            for i in range(6)]
    for row in rows:adapter.archive.append(row)
    block = evaluation_feedback(rows)
    evidence = replace(evidence, independent_evaluations=block)
    context = runtime.project(adapter, evidence)
    bound = bind_failure_refs(block, [(RecordRef(adapter.origin,"result",r.result_id,digest(to_jsonable(r))),to_jsonable(r)) for r in rows])
    evidence = replace(evidence, task_context=context, independent_evaluations=bound)
    resolve = partial(runtime.resolve_context_refs, adapter, context)
    observed=[]
    aliases = AliasDialogue(context, role).aliases
    def canonical_refs(value, key=None):
        if key == "ref" and isinstance(value, str) and value in aliases:
            return aliases[value]
        if isinstance(value, dict):
            return {k: canonical_refs(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [canonical_refs(v) for v in value]
        return value
    def respond(value, messages):
        return (wire_reply(value, messages, context, role) if reference_profile == "aliases" else reply(value))
    def chat(messages,**kw):
        body = expand(canonical_refs(json.loads(messages[0]["content"])))
        observed.append(body)
        if len(observed)==1:
            return respond({"snapshot_id":context["snapshot_id"],"needs_context_pages":[
                {"ref":context["summary_ref"],"field":["independent_evaluations","protocols"],"offset":0,"limit":1}],
                "rationale":"Inspect bounded failure causes/settings, not every raw result."}, messages)
        group=body["context_pages"][0]["data"][0]
        assert group["failures"]["by_category"] == {"oom":6}
        examples=group["failures"]["examples"]
        assert [e["config"]["effective_config"]["num_recycles"] for e in examples]==[5,6]
        assert all(e["reason"]=="CUDA out of memory" and e["ref"]["row_sha256"] for e in examples)
        assert "context_expansions" not in body or not body["context_expansions"]
        final={"abstain":True,"rationale":"CPU summary facts are sufficient for this synthetic review."}
        if role=="planner":final=planner_reply(**final)
        else:final.update(mode_mixture={},candidate_decisions=[],actions=[])
        return respond(final, messages)
    client=MagicMock();client.chat.side_effect=chat
    module=planner if role=="planner" else supervisor
    monkeypatch.setattr(module,"create_client",lambda *a,**kw:client)
    out=(module.call_planner(evidence,[],[],tick_id_int=1,context_resolver=resolve) if role=="planner"
         else module.call_supervisor(evidence,[],[],context_resolver=resolve))
    assert out.valid and (len(out.cards)==1 if role=="planner" else out.abstain),out.fail_reason
    assert len(observed)==2


@pytest.mark.parametrize("placement", ["lookup", "page"])
def test_failure_sharing_survives_lookup_and_page_hash_restoration(placement):
    from trex.evidence_pages import project_page, verify_page
    body = shared_body()
    block = body["evidence"].pop("independent_evaluations")
    row = {"independent_evaluations":block}
    ref = RecordRef(ORIGIN, "evidence", "tick", digest(row)).to_dict()
    snapshot = digest("fixture snapshot")
    if placement == "lookup":
        body["context_expansions"] = [{"ref":ref,"row":row}]
    else:
        request = {"ref":ref,"field":["independent_evaluations","protocols"],"offset":0,"limit":1}
        body["context_pages"] = [project_page(snapshot, request, row)]
    before = deepcopy(body)
    shown, metadata = present(body)
    assert metadata["changed"]
    restored = expand(shown)
    assert restored == before
    if placement == "page":
        verify_page(restored["context_pages"][0], snapshot, request)
    else:
        assert digest(restored["context_expansions"][0]["row"]) == ref["row_sha256"]

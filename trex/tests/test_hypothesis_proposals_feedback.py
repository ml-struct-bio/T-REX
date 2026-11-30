"""Method/config/parent alternatives keep their exact consumer bindings."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest

from trex import assessment_memory
from trex.archive import Archive
from trex.decision_context import hypothesis_stub, compact_question, question_stub
from trex.decision_dependencies import _refs
from trex.execution import campaign_runtime
from trex.identity import digest
from trex.llm.context_packing import _hypotheses, _core_hypotheses
from trex.record_reconstruction import _reconstruct
from trex.reference_transport import AliasDialogue, restore, origin
from trex.reporting.decisions import decision_view
from trex.schemas import HypothesisCard, to_jsonable
from trex.supervisor import _hypothesis_for_prompt
from trex.tests.fixtures.campaign_control import bridge, campaign


def ref(name):
    return {"archive_id":"00000000-0000-0000-0000-000000000001","kind":"result","local_id":name,
            "row_sha256":digest(name)}


def proposals():
    return [
        {"method_family":"rfd4_proteina","config_delta":{"backbone_tsr_k":8}},
        {"method_family":"rfd4_proteina","config_delta":{"backbone_tsr_k":32}},
        {"method_family":"proteinmpnn_redesign","config_delta":{"num_sequences":8},
         "execution_parent_ref":ref("parent-a")},
        {"method_family":"proteinmpnn_redesign","config_delta":{"num_sequences":4},
         "execution_parent_ref":ref("parent-b")},
    ]


def current():
    return HypothesisCard(hypothesis_id="h",tick_created=1,
        description=("Would a different declared sampling setting or parent improve useful yield?\n" +
                     "Compare alternatives using measured feedback; reconsider the route if evidence remains weak. "*8),
        evidence_refs=["evidence"],
        proposals=proposals(),intent="evidence_acquisition",
        comparison_refs=[{"ref":ref("baseline"),"primary":True}],
        requested_observations=[{"request_id":"observe","kind":"af2_refold",
         "protocol_id":"canonical","input_role":"generated_descendants"}])


@pytest.mark.parametrize("profile",["structural_campaign","target_frame_campaign"])
def test_all_proposal_choices_and_baseline_survive_full_stub_core(monkeypatch,profile):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE",profile)
    card=current()
    full=_hypothesis_for_prompt(card)
    payload={"hypotheses":[full],"task_context":{"profile":profile}}
    for view in (full,hypothesis_stub(to_jsonable(card))):
        assert view["proposals"]==card.proposals
        assert view["comparison_refs"]==card.comparison_refs
        assert "primary_comparison_ref" not in view
        assert "recommended_action_families" not in view and "execution_parent_ref" not in view
    _hypotheses(payload)
    assert payload["hypotheses"][0]["proposals"]==card.proposals
    _core_hypotheses(payload)
    core=payload["hypotheses"][0]
    assert core["proposals"]==card.proposals
    assert core["comparison_refs"]==card.comparison_refs
    assert "primary_comparison_ref" not in core
    assert core["requested_observations"]==card.requested_observations
    assert core["description"]==card.description


def test_prevalidation_dependencies_include_every_parent_and_skip_bad_items():
    card=to_jsonable(current())
    card["proposals"].extend([None,{"execution_parent_ref":ref("parent-a")}])
    before=deepcopy(card)
    refs=_refs(card)
    assert {r["local_id"] for r in refs}=={"baseline","parent-a","parent-b"}
    assert card==before


def test_retired_card_shapes_are_rejected_and_current_signature_uses_parent_set():
    fixture=Path(__file__).parent/"fixtures/hypothesis_metadata_v1.json"
    for raw in json.loads(fixture.read_text()):
        with pytest.raises(ValueError, match="Unexpected hypothesis fields"):
            _reconstruct(HypothesisCard,raw)
    modern=current();signature=assessment_memory.evidence_signature(modern,{})
    changed=deepcopy(modern.proposals);changed[0]["config_delta"]["backbone_tsr_k"]=16
    assert assessment_memory.evidence_signature(replace(modern,proposals=changed),{})==signature
    assert assessment_memory.evidence_signature(replace(modern,proposals=list(reversed(changed))),{})==signature
    changed[2]["execution_parent_ref"]=ref("other")
    assert assessment_memory.evidence_signature(replace(modern,proposals=changed),{})!=signature


def test_alias_restore_and_origin_traverse_per_proposal_parents():
    refs=[ref("a"),ref("b")]
    body={"task_context":{"input_rows":[{"ref":r} for r in refs]}}
    dialogue=AliasDialogue({"snapshot_id":"snapshot","detail_refs":refs},"planner",call_id="call")
    encoded=dialogue.encode({"payload":json.dumps(body),"validation_payload":json.dumps(body),"system":"Review"})
    receipt=encoded["reference_transport"]
    aliases=[dialogue.by_ref[digest(r)] for r in refs]
    raw={"reference_view_id":receipt["reference_view_id"],"cards":[{
        "description":"Compare parents. Their measured states differ.",
        "proposals":[{"method_family":"proteinmpnn_redesign","config_delta":{},
                      "execution_parent_ref":alias} for alias in aliases]}]}
    restored,usage=restore(raw,receipt,role="planner")
    assert [p["execution_parent_ref"] for p in restored["cards"][0]["proposals"]]==refs
    recorded=origin(raw,receipt)
    assert recorded["bindings"]==dict(zip(aliases,refs))
    assert not recorded["unresolved_mentions"]
    assert not usage["rejections"]


def test_runtime_protects_all_proposal_parents_and_question_views(campaign):
    adapter,evidence=campaign
    original=next(adapter.archive.iter_records(campaign_runtime.ResultRecord))
    adapter.archive.append(replace(original,result_id="second-parent"))
    context=campaign_runtime.project(adapter,evidence)
    refs={row["ref"]["local_id"]:row["ref"] for row in context["input_rows"]}
    parentrefs=[refs[original.result_id],refs["second-parent"]]
    card=replace(current(),comparison_refs=[],
        proposals=[{"method_family":"proteinmpnn_redesign","config_delta":{"num_sequences":4},
                    "execution_parent_ref":r} for r in parentrefs])
    adapter.archive.append(card)
    projected=campaign_runtime.project(adapter,evidence)
    question=next(q for q in projected["active_question_memory"] if q["hypothesis_id"]=="h")
    assert question["dependencies"]==parentrefs
    assert not question["unresolved_dependencies"]
    for view in (question,compact_question(question),question_stub(question)):
        assert view["proposals"]==card.proposals
    restored=list(Archive(adapter.archive.root,target_id=evidence.target_id).iter_records(HypothesisCard))[-1]
    assert restored.proposals==card.proposals


def test_report_keeps_distinct_configs_and_parents_as_recorded():
    raw=to_jsonable(current())
    call={"tick_id":"tick","role":"planner","call_id":"call",
          "response_text":json.dumps({"cards":[raw]})}
    before=deepcopy(call)
    row=decision_view(call,{},[])["proposals"][0]
    assert row["method_proposals"]==raw["proposals"]
    assert row["description"]==raw["description"] and "claim" not in row
    assert not row["launch_records"] and not row["dispatch_records"]
    assert call==before




def test_current_observation_comparison_is_protected_without_generation(campaign):
    adapter,evidence=campaign
    context=campaign_runtime.project(adapter,evidence)
    parent=context["input_rows"][0]["ref"]
    question_source=replace(current(),hypothesis_id="observation-only",proposals=[],
        comparison_refs=[{"ref":parent,"primary":True}])
    adapter.archive.append(question_source)
    projected=campaign_runtime.project(adapter,evidence)
    question=next(q for q in projected["active_question_memory"]
                  if q["hypothesis_id"]==question_source.hypothesis_id)
    assert question["dependencies"]==[parent]
    assert not question["unresolved_dependencies"]

"""Current execution/family ownership, raw history and exact operational evidence."""
from copy import deepcopy
from dataclasses import replace
import json
import pytest
from trex import schemas,planner,supervisor,live_tick
from trex.archive import Archive
from trex.schemas import EvidenceSummary,ResultRecord,to_jsonable
from trex.record_reconstruction import _reconstruct
from trex.execution_diagnostics import with_failure_counts,with_runtime_diagnostics
from trex.tests.fixtures.planner_parsing import _empty_evidence
from trex.tests.fixtures.campaign_control import campaign,bridge
from trex.tests.fixtures.target_neutral_campaign import target_campaign

def rows(target="t"):
    return [
        ResultRecord("R1",[],target,"complexa_beam",{},.1,"ok",artifacts={"pdb_path":"one.pdb","scores":"one.json"}),
        ResultRecord("R2",[],target,"complexa_beam",{},.2,"nonzero_exit",
                     bins={"failure_category":"oom","worker_launch_key":"worker-2","effective_launch_config":json.dumps({"beam_width":16})},
                     artifacts={"worker_log":"oom.log"}),
        ResultRecord("R3",[],target,"complexa_beam",{},.1,"nonzero_exit",
                     bins={"failure_category":"parser","worker_launch_key":"worker-3"}),
        ResultRecord("R4",[],target,"complexa_beam",{},.1,"interrupted",
                     bins={"failure_category":"operator_interrupt"}),
    ]

def test_removed_public_record_has_no_alias_and_no_private_calculations_are_stored():
    evidence=_empty_evidence()

    assert not hasattr(schemas,"MethodHealthSummary")
    raw=to_jsonable(evidence)
    assert "method_health" not in raw and "family_signals" not in raw
    with pytest.raises(ValueError,match="method_health"):
        _reconstruct(EvidenceSummary,{**raw,"method_health":{}})

def test_failure_counts_keep_population_and_are_private_copies():
    original={"by_family":{"complexa_beam":{"started":3},"bindcraft2":{"started":1}},
              "work_records":{"entries":[{"candidate_id":"C1"}]}}
    frozen=deepcopy(original)
    result=with_failure_counts(original,rows())
    assert result["by_family"]["complexa_beam"]=={"started":3,"failure_categories":{"oom":1,"parser":1}}
    assert result["by_family"]["bindcraft2"]=={"started":1}
    assert result["work_records"]==original["work_records"]
    assert original==frozen

@pytest.mark.parametrize("value",["absent",None,{},{"search_s_per_final":{"median":None,"n":0}}])
def test_runtime_absent_null_empty_unknown_survive_archive_and_hash(tmp_path,value):
    entry={"failure_categories":{"oom":1}}
    if value!="absent":entry["runtime_diagnostics"]=deepcopy(value)
    evidence=replace(_empty_evidence(),execution_realization={"by_family":{"complexa_beam":entry}})
    archive=Archive(tmp_path/"archive");archive.append(evidence)
    before=(archive.root/"evidence_summaries.jsonl").read_bytes()
    restored,=Archive(archive.root).iter_records(EvidenceSummary)
    assert to_jsonable(restored)==to_jsonable(evidence)
    assert (archive.root/"evidence_summaries.jsonl").read_bytes()==before
    private=to_jsonable(restored);private["execution_realization"]["by_family"]["complexa_beam"]["failure_categories"]["oom"]=9
    assert to_jsonable(next(archive.iter_records(EvidenceSummary)))==to_jsonable(evidence)

def test_runtime_refresh_changes_only_its_owned_optional_block():
    original={"by_family":{"complexa_beam":{"started":2,"failure_categories":{"parser":1},
                                            "runtime_diagnostics":{"old":1}},
                            "bindcraft2":{"started":1}}}
    frozen=deepcopy(original)
    updated=with_runtime_diagnostics(original,{"complexa_beam":{"status":"unavailable","reason":"missing receipt"}})
    assert updated["by_family"]["complexa_beam"]=={"started":2,"failure_categories":{"parser":1},
        "runtime_diagnostics":{"status":"unavailable","reason":"missing receipt"}}
    assert original==frozen
    cleared=with_runtime_diagnostics(updated,{},clear_families=["complexa_beam"])
    assert "runtime_diagnostics" not in cleared["by_family"]["complexa_beam"]
    assert cleared["by_family"]["complexa_beam"]["failure_categories"]=={"parser":1}

def test_raw_records_and_exact_summary_lookup_survive_both_roles_and_every_tier(campaign,target_campaign):
    adapter,evidence=campaign
    target_campaign(adapter.target.target_id)
    data=rows(adapter.target.target_id)
    for record in data:adapter.archive.append(record)
    from trex.execution import campaign_runtime as runtime
    from trex.llm.context_packing import STEPS
    evidence=replace(evidence,execution_realization=with_failure_counts({"by_family":{"complexa_beam":{"started":3}}},data))
    prepared=runtime.project_evidence(adapter,evidence,classified_results=list(adapter.archive.iter_records(ResultRecord)),spawning_actions={})
    ref=prepared.task_context["summary_ref"]
    source={"row":runtime.load_snapshot(adapter,prepared.task_context["snapshot_id"]).resolve(runtime.RecordRef(**ref))}
    expected=prepared.execution_realization["by_family"]["complexa_beam"]
    assert source["row"]["execution_realization"]["by_family"]["complexa_beam"]==expected
    assert expected["failure_categories"]=={"oom":1,"parser":1}
    assert "method_health" not in source["row"]
    adapter.archive.append(live_tick._archived_evidence(prepared))
    loaded=list(Archive(adapter.archive.root).iter_records(EvidenceSummary))[-1]
    assert loaded.execution_realization==prepared.execution_realization
    assert expected["started"]==3 and "execution_examples" not in expected
    assert any(r.get("outcomes") for r in source["row"]["execution_realization"]["work_records"]["entries"])
    for module in (planner,supervisor):
        body=json.loads(module.build_user_prompt(prepared,[],[]))
        for name,step in [("initial",lambda body:None),*STEPS]:
            step(body)
            assert "method_health" not in body["evidence"],name
            # execution_realization is report-only; its failure summary carries the whole-run categories.
            assert "execution_realization" not in body["evidence"],name
            family=body["evidence"]["execution_failure_summary"]["families"]["complexa_beam"]
            assert family["failure_categories"]=={"oom":1,"parser":1},name
            assert "family_route_accounting" in body["evidence"],name
    restored=list(Archive(adapter.archive.root).iter_records(ResultRecord))
    assert [to_jsonable(row) for row in restored[-len(data):]]==[to_jsonable(row) for row in data]


@pytest.mark.parametrize("profile", ["structural_campaign", "target_frame_campaign"])
def test_existing_family_accounting_has_one_common_role_owner(monkeypatch, profile):
    from trex.decision_context import evidence_view
    from trex.evidence.route_ledger import accounting_view
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", profile)
    family = {"native_gpu_h": 3., "canonical_evaluation_gpu_h": 1.}
    ledger = {"columns": ["family", "owned_su", "strict_rows", "near_miss_rows"],
              "routes": {"fixture": ["complexa_beam", 2, 2, 0]}, "total": 1, "shown": 1}
    ev = replace(_empty_evidence(), family_route_accounting={"complexa_beam": family}, route_ledger=ledger)
    view = evidence_view(ev)
    assert view["family_route_accounting"] == {"complexa_beam": accounting_view(
        {**family, "owned_su": 2, "strict_rows": 2, "near_miss_rows": 0})}
    assert "method_health" not in view

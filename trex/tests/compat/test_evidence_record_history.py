"""Retired EvidenceSummary fields and records: remaining facts, sources and archive rows survive.

Retired Foldseek SU alias and auxiliary keys are rejected on reconstruction by one parametrized
test; the other tests are grouped by retired field or record.
"""
import inspect
import json
from copy import deepcopy
from dataclasses import fields, replace

import pytest

from trex import evidence_reducer, live_tick, panel, planner, schemas, supervisor
from trex.archive import Archive
from trex.evaluation_policy import record_binding
from trex.evidence import route_ledger as routes
from trex.evidence.counts import strict_per_su
from trex.evidence_reducer import ReducerConfig, build_route_values, build_strategy_feedback
from trex.execution import campaign_runtime as runtime
from trex.finalize_panel import finalize_panel
from trex.identity import digest
from trex.live_tick import _archived_evidence, _prompt_audit_snapshot
from trex.record_reconstruction import _reconstruct
from trex.reporting import view
from trex.route_feedback import attach_feedback
from trex.schemas import (ActionCandidate, EvidenceSummary, LLMCallRecord, PanelSelection, ResultRecord,
                          to_jsonable)
from trex.tests.fixtures.archive_views import append_all
from trex.tests.fixtures.goal_campaign import _case, _run_both
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401 (fixtures)
from trex.tests.fixtures.current_role_record_delivery import _body, ready_current_campaign  # noqa: F401 (fixture)
from trex.tests.fixtures.live_campaign_view import archive  # noqa: F401 (fixture)
from trex.tests.fixtures.planner_parsing import _empty_evidence
from trex.tests.fixtures.route_snapshot_consistency import _config
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401 (fixture)
from trex.tick.config import FoldseekConfig
from trex.tick.evidence import EvidenceAssemblyRequest
from trex.tick.evidence_clustering import ResultClusteringResult
from trex.tick.selection import SelectionPhaseRequest, SelectionPhaseResult


def _frozen(adapter, context, ref):
    """The exact archived row of ``ref`` in the context's frozen evidence snapshot."""
    return {"ref": ref, "row": runtime.load_snapshot(adapter, context["snapshot_id"]).resolve(runtime.RecordRef(**ref))}


# --- retired Foldseek SU aliases and auxiliary keys -----------------------------------------

TM05_ALIASES = ("strict_su_tm05_recent_count", "strict_su_tm08_delta_vs_tm05", "strict_su_tm08_split_ratio")
TM08_AUXILIARY = tuple("strict_su_tm08_" + suffix for suffix in
    ("status", "coverage", "recent_count", "delta_vs_live", "live_split_ratio", "result_scope"))


@pytest.mark.parametrize("key", TM05_ALIASES + TM08_AUXILIARY)
def test_retired_tm_alias_or_auxiliary_owner_is_rejected_not_reconstructed(key):
    raw = to_jsonable(_empty_evidence())
    assert key not in raw
    assert key not in {f.name for f in fields(ResultClusteringResult)}
    with pytest.raises(ValueError, match="Unexpected EvidenceSummary fields"):
        _reconstruct(EvidenceSummary, {**raw, key: 999})

def test_a_row_written_before_the_all_scored_pass_was_removed_still_loads():
    raw = to_jsonable(_empty_evidence())
    old = {**raw, "duplicate_fraction": .4, "top_bin_share": .6, "top_bin_sample_count": 5,
           "foldseek_archive_status": "ok", "foldseek_archive_coverage": 1., "foldseek_archive_result_scope": "w",
           "whole_archive_structure_dedup_scope": "binder_chain", "whole_archive_structure_dedup_fallback_count": 0}
    assert to_jsonable(_reconstruct(EvidenceSummary, old)) == raw

# --- collapse signal -----------------------------------------------------------

@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("coverage", [.5, 1.])
def test_underlying_duplicate_and_cost_facts_survive_without_boolean(
        ready_current_campaign, role, coverage):
    adapter, evidence, hypothesis, candidate = ready_current_campaign
    evidence = replace(evidence, strict_count=120, run_su_count=10, run_su_count_delta=0,
        completed_children=120, recorded_gpu_h_total=50., allocated_worker_gpu_h_total=60.,
        foldseek_su_status="ok", foldseek_su_coverage=coverage)
    evidence = runtime.project_evidence(adapter,evidence,actions=[candidate],
        classified_results=[],spawning_actions={},slots=1)
    adapter.archive.append(_archived_evidence(evidence))
    body = json.loads(planner.build_user_prompt(evidence,[to_jsonable(hypothesis)],[])
        if role=="planner" else supervisor.build_user_prompt(evidence,[hypothesis],[candidate]))
    assert "strict_duplicate_collapse_signal" not in json.dumps(body)
    assert body["evidence"]["strict_count"]==120 and body["evidence"]["run_su_count"]==10
    assert body["evidence"]["strict_per_su_total"]==12.
    assert body["evidence"]["foldseek_su_coverage"]==coverage
    source=_frozen(adapter,evidence.task_context,evidence.task_context["summary_ref"])
    restored,=Archive(adapter.archive.root).iter_records(EvidenceSummary)
    raw=to_jsonable(restored)
    assert "strict_duplicate_collapse_signal" not in raw
    assert "strict_duplicate_collapse_signal" not in {f.name for f in fields(EvidenceSummary)}
    assert "strict_duplicate_collapse=" not in planner.evidence_tldr(restored)
    assert "strict_duplicate_collapse_signal" not in json.dumps(_prompt_audit_snapshot(evidence,role=role))
    for key in ("strict_count","run_su_count","recorded_gpu_h_total","allocated_worker_gpu_h_total",
                "foldseek_su_status","foldseek_su_coverage"):
        assert source["row"][key]==raw[key]
    assert strict_per_su(raw["strict_count"],raw["run_su_count"])==12.
    for value in (False,True):
        with pytest.raises((TypeError,ValueError)):
            _reconstruct(EvidenceSummary,{**raw,"strict_duplicate_collapse_signal":value})

# --- LLM health ----------------------------------------------------------------

def test_original_calls_survive_without_duplicate_summary(tmp_path):
    assert not hasattr(schemas,"LLMHealthSummary")
    assert not hasattr(live_tick,"_archive_llm_health")
    assert not hasattr(evidence_reducer,"llm_health")
    assert "llm_health" not in {f.name for f in fields(EvidenceSummary)}
    assert "llm_health" not in {f.name for f in fields(EvidenceAssemblyRequest)}
    assert "planner_model" not in {f.name for f in fields(EvidenceAssemblyRequest)}
    assert "llm_model" not in inspect.signature(evidence_reducer.reduce_evidence).parameters
    call=LLMCallRecord(call_id="call-A",tick_id="tick-A",role="supervisor",model="fixture-model",
        model_digest=None,prompt_hash="prompt-A",latency_s=2.5,tokens_in=10,tokens_out=2,
        parse_status="schema_fail",abstain=False,fallback_triggered=True,
        fail_reason="schema_fail:unknown_evidence_ref:R-bad",
        provider_usage={"context_budget":{"input_tokens":30000}},
        response_text="synthetic schema-invalid response")
    arc=Archive(tmp_path/"archive");arc.append(call);arc.append(_empty_evidence())
    before=(arc.root/"llm_call_records.jsonl").read_bytes()
    restored_call,=Archive(arc.root).iter_records(LLMCallRecord)
    restored_ev,=Archive(arc.root).iter_records(EvidenceSummary)
    assert to_jsonable(restored_call)==to_jsonable(call)
    assert (arc.root/"llm_call_records.jsonl").read_bytes()==before
    assert json.loads(before)==to_jsonable(call)
    assert "llm_health" not in to_jsonable(restored_ev)
    with pytest.raises(ValueError,match="llm_health"):
        _reconstruct(EvidenceSummary,{**to_jsonable(restored_ev),"llm_health":{}})

@pytest.mark.parametrize("role",["planner","supervisor"])
def test_actual_current_role_input_keeps_other_evidence(ready_current_campaign,role):
    _,body,_,_,_=_body(ready_current_campaign,role,True)
    assert "llm_health" not in json.dumps(body)
    assert body["evidence"]["target_id"]=="current_role_target"
    assert body["task_context"]["methods"]["complexa_beam"]["executable"]

# --- metric availability -------------------------------------------------------

@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_exact_binder_measurements_and_missingness_reach_both_roles_after_reopen(
        ready_current_campaign, role):
    adapter, evidence, hypothesis, candidate = ready_current_campaign
    common = {**record_binding(adapter.evaluation_policy),
              "observation_profile": adapter.observation_profile, "canonical_primary": "true"}
    rows = [
        ResultRecord("R-measured-strict", [candidate.candidate_id], adapter.target.target_id,
            "structure_refilter", {"pLDDT": 92., "iPAE": .2, "binder_scRMSD": 1.1}, .1, "ok",
            bins={**common, "evaluation_status": "complete", "canonical_evaluation_class": "strict"}),
        ResultRecord("R-measured-low-quality", [candidate.candidate_id], adapter.target.target_id,
            "structure_refilter", {"pLDDT": 75., "iPAE": .4, "binder_scRMSD": 3.}, .1, "ok",
            bins={**common, "evaluation_status": "complete", "canonical_evaluation_class": "valid_nonstrict"}),
        ResultRecord("R-incomplete", [candidate.candidate_id], adapter.target.target_id,
            "structure_refilter", {"pLDDT": 88.}, .1, "error",
            bins={**common, "evaluation_status": "incomplete"}),
    ]
    append_all(adapter.archive, rows)
    original = (adapter.archive.root / "result_records.jsonl").read_bytes()
    restored = list(Archive(adapter.archive.root).iter_records(ResultRecord))
    assert [to_jsonable(row) for row in restored] == [to_jsonable(row) for row in rows]
    evidence = runtime.project_evidence(adapter, evidence, actions=[candidate],
        classified_results=[], spawning_actions={}, slots=1)
    if role == "planner":
        body = json.loads(planner.build_user_prompt(evidence, [to_jsonable(hypothesis)], []))
    else:
        body = json.loads(supervisor.build_user_prompt(evidence, [hypothesis], [candidate]))
    assert "metric_availability" not in body["evidence"]
    assert "metric_availability" not in {field.name for field in fields(EvidenceSummary)}
    shown = {row["ref"]["local_id"]: row for row in body["task_context"]["input_rows"]}
    for row in rows:
        view = shown[row.result_id]
        assert view["metrics"] == row.metrics
        assert view["bins"]["evaluation_status"] == row.bins["evaluation_status"]
        source = _frozen(adapter, evidence.task_context, view["ref"])
        assert source["row"] == to_jsonable(row)
        assert digest(source["row"]) == view["ref"]["row_sha256"]
    assert shown["R-measured-strict"]["structural_progress"]["status"] == "strict"
    assert shown["R-measured-low-quality"]["structural_progress"]["status"] == "valid_nonstrict"
    assert shown["R-incomplete"]["structural_progress"]["status"] == "unavailable"
    assert "iPAE" not in shown["R-incomplete"]["metrics"]
    assert "binder_scRMSD" not in shown["R-incomplete"]["metrics"]
    assert (adapter.archive.root / "result_records.jsonl").read_bytes() == original

# --- online panel --------------------------------------------------------------
RETIRED={'production_panel_status','production_panel_value','production_panel_selected_ids',
 'production_panel_diversity_bins','production_panel_gap_reasons','production_near_miss_ids'}

@pytest.mark.parametrize('mode',['su-only','goals-enabled'])
@pytest.mark.parametrize('evidence_only',[False,True],ids=['full-tick','monitor-only'])
def test_current_tick_never_selects_panel_and_preserves_result_role_sources(campaign,target_campaign,monkeypatch,mode,evidence_only):
 adapter,*_=_case(campaign,target_campaign,monkeypatch,mode)
 before=[to_jsonable(r) for r in adapter.archive.iter_records(ResultRecord)]
 def forbidden(*args,**kwargs):raise AssertionError('Online tick must not run a provisional panel selector')
 monkeypatch.setattr(panel,'select_production_panel',forbidden)
 monkeypatch.setattr(panel,'best_near_miss_backups',forbidden)
 if evidence_only:
  value=live_tick.run_live_tick(adapter.archive,adapter.target,tick_id='panel-monitor',tick_id_int=2,
   elapsed_wall_h=.01,remaining_wall_h=1.,available_slots_override=1,cfg=_config(),evidence_only=True)
  assert value['evidence_only'] and not RETIRED.intersection(value['evidence'])
 else:
  seen=_run_both(adapter,monkeypatch)
  for capture in seen:
   assert not RETIRED.intersection(capture['source'])
   assert not RETIRED.intersection(capture['body']['evidence'])
   # execution_realization is report-only: the summary row keeps it; the view names it.
   assert 'execution_realization' not in capture['body']['evidence']
   assert 'execution_realization' in capture['body']['evidence']['presentation']['report_only_collections']
   assert 'execution_realization' in capture['source']
   assert 'route_ledger' in capture['body']['evidence']
   assert 'run_su_count' in capture['body']['evidence']
   # Each exact original result source remains independently reachable.
   for ref in capture['context']['detail_refs']:
    if ref['kind']=='result':
     row=_frozen(adapter,capture['context'],ref)
     assert row['row'] in before
 assert not RETIRED.intersection(f.name for f in fields(EvidenceSummary))
 assert not list(adapter.archive.iter_records(PanelSelection))
 assert [to_jsonable(r) for r in adapter.archive.iter_records(ResultRecord)]==before

def test_explicit_finalization_preserves_raw_results_and_saves_only_when_requested(tmp_path,monkeypatch):
 from trex.tests.fixtures.panel import _strict_candidate
 monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE','structural_campaign')
 monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE','canonical_af2_binder_aligned')
 pdb=tmp_path/'binder.pdb'
 pdb.write_text('ATOM      1  CA  ALA B   1       0.000   0.000   0.000  1.00  0.00           C\n')
 archive=Archive(tmp_path/'archive');archive.append(_strict_candidate('a',str(pdb),fs='FS_a',seq='S_a',p=94.,canonical='canonical_af2_binder_aligned'))
 raw=list(archive.iter_records(ResultRecord));before=[to_jsonable(r) for r in raw]
 selected,diagnostics=finalize_panel(archive,target_id='t',panel_size=1,panel_id='explicit-panel',run_dedup=False)
 assert selected.selected_ids==['a'] and diagnostics['settings']['panel_size']==1
 assert [to_jsonable(r) for r in archive.iter_records(ResultRecord)]==before
 assert not list(archive.iter_records(PanelSelection))
 archive.append(selected)
 reopened=Archive(archive.root)
 assert list(reopened.iter_records(PanelSelection))==[selected]
 assert [to_jsonable(r) for r in reopened.iter_records(ResultRecord)]==before

# --- recipe --------------------------------------------------------------------

@pytest.mark.parametrize('mode',['su-only','goals-enabled'])
def test_current_role_views_and_exact_route_history_survive_recipe_retirement(campaign,target_campaign,monkeypatch,mode):
 adapter,candidate,*_=_case(campaign,target_campaign,monkeypatch,mode)
 before=[to_jsonable(r) for r in adapter.archive.iter_records(ResultRecord)]
 captures=_run_both(adapter,monkeypatch)
 assert 'recipes' not in {field.name for field in fields(EvidenceSummary)}
 for capture in captures:
  source=capture['source'];body=capture['body'];context=capture['context']
  assert 'recipes' not in source and 'recipes' not in body['evidence']
  route_id=routes.candidate_route_id(candidate)
  exact=routes.ledger_row(source['route_ledger'],route_id)
  assert exact is not None and exact['config']==candidate.config_delta
  assert exact['execution_scope']['parent_ref']==candidate.intent_contract['execution_parent_ref']
  assert routes.ledger_row(body['evidence']['route_ledger'],route_id)['config']==candidate.config_delta
 adapter.archive=Archive(adapter.archive.root)
 for capture in captures:
  ref=capture['context']['summary_ref'];again=_frozen(adapter,capture['context'],ref)
  assert again['row']==capture['source']
  assert 'recipes' not in again['row']  # the retired field is absent from the frozen summary row
 assert [to_jsonable(r) for r in adapter.archive.iter_records(ResultRecord)]==before

# --- route health --------------------------------------------------------------

def test_record_and_phase_contracts_have_no_removed_summary_or_alias(tmp_path):

    assert not hasattr(schemas, "RouteHealthSummary")
    assert not hasattr(live_tick, "_route_health_from_archive")
    assert "route_health" not in {f.name for f in fields(SelectionPhaseRequest)}
    assert "route_backlog_saturated" not in {f.name for f in fields(SelectionPhaseResult)}
    evidence = replace(_empty_evidence(), evaluation_state={"pending": 4},
        execution_realization={"by_family": {"structure_refilter": {"started": 2}}})
    archive = Archive(tmp_path/"archive")
    archive.append(evidence)
    restored, = Archive(archive.root).iter_records(EvidenceSummary)
    raw = to_jsonable(restored)
    assert "route_health" not in raw
    assert raw["evaluation_state"] == {"pending": 4}
    assert raw["execution_realization"] == evidence.execution_realization
    assert json.loads((archive.root/"evidence_summaries.jsonl").read_text()) == raw
    with pytest.raises(ValueError, match="route_health"):
        _reconstruct(EvidenceSummary, {**raw, "route_health": {}})

# --- strategy feedback operator ------------------------------------------------

def test_feedback_omits_operator_in_producer_archive_and_compact_view(tmp_path, monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "canonical_af2_binder_aligned")
    monkeypatch.delenv("TREX_TARGET_CONTEXT", raising=False)
    candidates = [ActionCandidate(f"C{i}", [], None, "complexa_beam", {"beam_width": beam})
                  for i, beam in enumerate((4, 16))]
    records = [ResultRecord(f"R{i}", [candidate.candidate_id], "t", candidate.method_family,
        {"pLDDT": 95., "iPAE": .1, "binder_scRMSD": 1.}, .1, "ok",
        bins={"foldseek_su": f"b{i}"}) for i, candidate in enumerate(candidates)]
    before = deepcopy(records)
    feedback = build_strategy_feedback(records, {r.result_id: c for r, c in zip(records, candidates)}, ReducerConfig())
    assert len(feedback) == 2 and all("operator_id" not in row for row in feedback)
    assert {row["config_delta"]["beam_width"] for row in feedback} == {4, 16}
    assert all(row["strict_count"] == 1 and row["strict_su"] == 1 for row in feedback)
    values = build_route_values(records, records, {r.result_id: c for r, c in zip(records, candidates)}, ReducerConfig().state)
    evidence = replace(_empty_evidence(), route_values=attach_feedback(values, feedback))
    archive = Archive(tmp_path / "feedback")
    archive.append(evidence)
    original = (archive.root / "evidence_summaries.jsonl").read_bytes()
    reopened, = Archive(archive.root).iter_records(EvidenceSummary)
    assert reopened.route_values == evidence.route_values
    assert (archive.root / "evidence_summaries.jsonl").read_bytes() == original
    assert records == before

# --- stuck lineage -------------------------------------------------------------

@pytest.mark.parametrize('mode',['su-only','goals-enabled'])
def test_parent_attempt_config_and_exact_history_survive_both_role_inputs(campaign,target_campaign,monkeypatch,mode):
 adapter,candidate,*_=_case(campaign,target_campaign,monkeypatch,mode)
 before=[to_jsonable(r) for r in adapter.archive.iter_records(ResultRecord)]
 captured=_run_both(adapter,monkeypatch)
 assert 'stuck_lineage_roots' not in {f.name for f in fields(EvidenceSummary)}
 found=[]
 for shown in captured:
  context=shown['context']
  assert 'stuck_lineage_roots' not in shown['source']
  assert 'stuck_lineage_roots' not in shown['body']['evidence']
  parent=next(r for r in context['input_rows'] if r['ref']['local_id']==candidate.parent_result_id)
  history=parent['execution_history'];assert history['approved_batches']>=1
  ref=history['detail_ref'];stored=_frozen(adapter,context,ref)
  matching=[a for a in stored['row']['attempts'] if a['batch_id']==candidate.candidate_id]
  assert matching and matching[0]['config_delta']==candidate.config_delta
  assert matching[0]['parent_ref']['local_id']==candidate.parent_result_id
  assert shown['body']['evidence']['route_ledger']['routes']
  found.append((context,ref,stored))
 adapter.archive=Archive(adapter.archive.root)
 for context,ref,stored in found:assert _frozen(adapter,context,ref)==stored
 assert [to_jsonable(r) for r in adapter.archive.iter_records(ResultRecord)]==before

def test_report_omits_retired_section_and_preserves_source_files(archive):
 before=view.read_files(archive)
 displayed=view.build_view(archive)
 assert 'recorded_stuck_roots' not in displayed
 assert 'Recorded stuck lineage roots' not in view.render(displayed)
 assert view.read_files(archive)==before
 assert displayed['recorded_family_accounting']

# --- TM 0.5 alias --------------------------------------------------------------

def test_current_fields_and_archive_keep_canonical_values_and_coverage(tmp_path):
    evidence = replace(_empty_evidence(), foldseek_su_status="ok", foldseek_su_coverage=.75)
    raw = to_jsonable(evidence)

    assert all(key not in raw and not hasattr(evidence,key) for key in TM05_ALIASES)
    archive = Archive(tmp_path / "archive")
    archive.append(evidence)
    loaded, = Archive(archive.root).iter_records(EvidenceSummary)
    assert loaded == evidence and to_jsonable(loaded) == raw
    assert loaded.foldseek_su_status == "ok" and loaded.foldseek_su_coverage == .75

def test_unused_occupancy_window_removed_and_tm_defaults_unchanged():
    config = FoldseekConfig()
    assert not hasattr(config, "strict_recent_window") and not hasattr(config, "fine_strict_window")
    assert config.min_tm_score == config.collapse_tm_score == .6
    assert not hasattr(config, "strict_tm08_diagnostic_enabled")

# --- TM 0.8 auxiliary keys -----------------------------------------------------

@pytest.mark.parametrize("key", ("strict_tm08_diagnostic_enabled","fine_tm_score",
    "fine_strict_window","fine_min_strict","fine_refresh_every_ticks"))
def test_auxiliary_configuration_is_rejected_not_silently_ignored(key):
    with pytest.raises(TypeError):
        FoldseekConfig(**{key:True})

def test_primary_cluster_evidence_reopens_without_auxiliary_fields(tmp_path):
    evidence=replace(_empty_evidence(),foldseek_su_status="ok",foldseek_su_coverage=.75,
        structural_diversity_profile="tm_score_0_6",clustering_receipts={"canonical_strict":{"fixture":"primary"}})
    archive=Archive(tmp_path/"archive");archive.append(evidence)
    loaded,=Archive(archive.root).iter_records(EvidenceSummary)
    assert to_jsonable(loaded)==to_jsonable(evidence)
    assert loaded.foldseek_su_coverage==.75 and loaded.clustering_receipts==evidence.clustering_receipts
    assert not set(TM08_AUXILIARY)&{f.name for f in fields(EvidenceSummary)}

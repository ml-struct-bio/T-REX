"""One structured diagnostic owner; text is computed without changing observations."""
from dataclasses import fields
from copy import deepcopy
import json

from trex.evidence.diagnostic_summary import format_diagnostic_summary
from trex.evidence_reducer import build_diagnostic_metric_stats
from trex.schemas import EvidenceSummary, ResultRecord, DiagnosticMetricStat, to_jsonable


def stats():
    return build_diagnostic_metric_stats([
        ResultRecord(str(i),[],"t","complexa_beam",{"complexa_native_ipTM":value},.1,"ok")
        for i,value in enumerate([.54,.58,.62,.72,.76,.80])])


def test_typed_and_json_statistics_have_one_identical_nonmutating_formatter():
    source=stats();before=deepcopy(source)
    raw=json.loads(json.dumps(to_jsonable(source)));raw_before=deepcopy(raw)
    text=format_diagnostic_summary(source)
    assert text==format_diagnostic_summary(raw)
    assert 'complexa_native_ipTM[src=complexa_beam:6]:increase' in text and 'median=0.67' in text
    assert source==before and raw==raw_before
    assert isinstance(source['complexa_native_ipTM'],DiagnosticMetricStat)
    assert source['complexa_native_ipTM'].n==6
    assert len(fields(DiagnosticMetricStat))==4
    assert 'n' not in raw['complexa_native_ipTM'] and 'calibration_status' not in raw['complexa_native_ipTM']
    assert 'diagnostic_driver_tldr' not in {field.name for field in fields(EvidenceSummary)}
    assert format_diagnostic_summary({})=='none'


def test_report_and_trace_label_recomputed_text_separately_from_recorded_input(tmp_path):
    from trex.archive import Archive
    from trex.analysis import decision_trace
    from trex.reporting.view import build_view, render
    archive=Archive(tmp_path/'archive',target_id='t')
    source={"tick_id":"t1","target_id":"t","diagnostic_metric_stats":to_jsonable(stats())}
    path=archive.root/'evidence_summaries.jsonl'
    path.write_text(json.dumps(source)+'\n');original=path.read_bytes()
    trace=decision_trace(archive.root,limit=1)
    assert trace[0]['computed_diagnostic_summary']==format_diagnostic_summary(source['diagnostic_metric_stats'])
    view=build_view(archive.root)
    assert view['computed_diagnostic_summary']==trace[0]['computed_diagnostic_summary']
    assert 'recorded_diagnosis' not in view
    output=render(view)
    assert 'Computed native-diagnostic summary' in output
    assert path.read_bytes()==original


def test_diagnostic_archive_round_trip_derives_total_and_preserves_canonical_layout(tmp_path):
    from dataclasses import replace
    from trex.archive import Archive
    from trex.tests.fixtures.campaign_evidence import case_stalled
    _,evidence=case_stalled()
    evidence=replace(evidence,diagnostic_metric_stats=stats())
    archive=Archive(tmp_path/'archive',target_id=evidence.target_id)
    canonical=to_jsonable(evidence.axis_stats)
    archive.append(evidence)
    stored=json.loads((archive.root/'evidence_summaries.jsonl').read_text())
    assert stored['axis_stats']==canonical
    assert 'n' not in stored['diagnostic_metric_stats']['complexa_native_ipTM']
    assert 'calibration_status' not in stored['diagnostic_metric_stats']['complexa_native_ipTM']
    loaded,=archive.iter_records(EvidenceSummary)
    diagnostic=loaded.diagnostic_metric_stats['complexa_native_ipTM']
    assert isinstance(diagnostic,DiagnosticMetricStat) and diagnostic.n==6
    assert to_jsonable(loaded.axis_stats)==canonical
    assert format_diagnostic_summary(loaded.diagnostic_metric_stats)==format_diagnostic_summary(stored['diagnostic_metric_stats'])


def test_descriptive_panel_ignores_numeric_grade_references_and_keeps_spread(monkeypatch):
    from trex import evidence_reducer as reducer
    original=stats();formatted=format_diagnostic_summary(original)
    monkeypatch.setitem(reducer.DIAGNOSTIC_AXIS_THRESHOLDS,'ipTM',(.99,.999,'increase',.00001))
    changed=stats()
    assert changed==original and format_diagnostic_summary(changed)==formatted
    first=original['complexa_native_ipTM']
    second=reducer.build_diagnostic_metric_stats([
        ResultRecord(str(i),[],'t','complexa_beam',{'complexa_native_ipTM':v},.1,'ok')
        for i,v in enumerate([.2,.3,.6,.74,.85,.9])])['complexa_native_ipTM']
    assert abs(first.median_raw-second.median_raw)<1e-12
    assert first.p25_raw>second.p25_raw
    assert set(to_jsonable(first))=={'median_raw','p25_raw','p75_raw','source_families'}
    assert not any(word in formatted for word in ('fail=','near=','def=','levered'))

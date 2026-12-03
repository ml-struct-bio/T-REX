"""Operator-only capture and rendering contracts; no live model or GPU needed."""
import hashlib
import json
from pathlib import Path

import pytest

from trex.reporting import view as live


from trex.tests.fixtures.live_campaign_view import rows, archive  # noqa: F401


def test_readonly_view_preserves_denominators_and_exact_control_call(archive,tmp_path):
    before = live.read_files(archive)
    result = live.write_view(archive,tmp_path/'view',tick='control')
    assert live.read_files(archive)==before
    assert result['summary']['endpoint']['structure_unique_successes_tm_live']==1
    assert result['recorded_family_accounting']['mpnn']['canonical_evaluation_gpu_h']==1.3
    call = result['exact_calls'][0]
    assert call['tick_id']=='control' and call['abstain'] and call['fallback_triggered']
    assert call['input_checks'][0]['status']=='verified'
    assert len(result['exact_action_records']['dispatch_records.jsonl'])==1
    page = (tmp_path/'view/index.html').read_text()
    assert '<script>bad()' not in page and '&lt;script&gt;' in page
    assert 'not add' in page


@pytest.mark.parametrize('tick',['early','middle','absent'])
def test_old_middle_and_missing_ticks_not_replaced(archive,tick):
    result = live.build_view(archive,tick)
    assert [c['tick_id'] for c in result['exact_calls']] == ([] if tick=='absent' else [tick])
    assert result['summary']['latest_tick']=='late'  # current outcome separate


def test_missing_evidence_is_unknown_not_zero(tmp_path):
    root=tmp_path/'archive';root.mkdir()
    (root/'archive_identity.json').write_text('{"archive_id":"x"}')
    result=live.build_view(root)
    assert result['summary']['endpoint']['strict_count'] is None
    assert result['recorded_family_accounting'] == {}
    assert 'unknown' in live.render(result)


def test_changed_capture_retries_then_uses_stable_bytes(archive,monkeypatch):
    good=live.read_files(archive);bad={**good,'archive_identity.json':b'{}'}
    seq=iter([good,bad,good,good])
    monkeypatch.setattr(live,'read_files',lambda root:next(seq))
    assert live.capture(archive)==good


def test_never_stable_capture_does_not_publish(archive,tmp_path,monkeypatch):
    good=live.read_files(archive);bad={**good,'archive_identity.json':b'{}'}
    seq=iter([good,bad]*3)
    monkeypatch.setattr(live,'read_files',lambda root:next(seq))
    with pytest.raises(ValueError,match='No stable'):
        live.write_view(archive,tmp_path/'view')
    assert not (tmp_path/'view').exists()


def test_partial_jsonl_is_not_silently_counted(archive,tmp_path):
    with (archive/'llm_call_records.jsonl').open('a') as f:f.write('{"half":')
    result = live.write_view(archive,tmp_path/'view')
    assert result['data_completeness'] == 'partial'
    assert result['parse_errors']
    assert 'PARTIAL ARCHIVE' in (tmp_path/'view/index.html').read_text()


def test_bad_input_hash_not_reported_verified(archive):
    (archive/'original-input.json').write_text('{}')
    result=live.build_view(archive,'early')
    assert result['exact_calls'][0]['input_checks'][0]['status']=='unverified'


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_moved_archive_reads_one_verified_input_for_citations_and_work(archive, tmp_path, monkeypatch, role):
    from trex.llm.input_audit import record_input
    monkeypatch.setenv("TREX_LLM_AUDIT_DIR", str(archive / "llm_inputs"))
    body = {"task_context": {"archive_id": "origin", "active_work": {"items": {}}}}
    art = record_input("", [{"role": "user", "content": "Inspect this snapshot.\n" + json.dumps(body)}])
    ref = "task_context.active_work"
    rows(archive, "llm_call_records.jsonl", [{"tick_id": "early", "role": role, "call_id": "c",
        "response_text": json.dumps({"evidence_refs": [ref]}),
        "provider_usage": {"context_calls": [{"input_artifact": art}]}}])
    moved = archive.rename(tmp_path / "moved")
    local = moved / "llm_inputs" / Path(art["path"]).name
    original = Path.read_bytes
    reads = []
    def read(path):
        if path == local:
            reads.append(path)
        return original(path)
    monkeypatch.setattr(Path, "read_bytes", read)
    [call] = live.build_view(moved, "early")["exact_calls"]
    assert reads == [local] and call["input_checks"][0]["path"] == str(local)
    assert call["path_citations"][0]["input_rounds"] == [1]
    assert call["active_work_inputs"][0]["views"] == [{"items": {}, "input_archive_id": "origin"}]
    # A valid file at the old path cannot hide damage in the archive under inspection.
    old = Path(art["path"])
    old.parent.mkdir(parents=True)
    old.write_bytes(original(local))
    local.write_text("{}")
    [call] = live.build_view(moved, "early")["exact_calls"]
    assert call["input_checks"][0]["status"] == "unverified"
    assert call["path_citations"][0]["reason"] == "input_unavailable"
    assert call["active_work_inputs"][0]["status"] == "unavailable"


@pytest.mark.parametrize('damaged', [False, True])
def test_relative_input_checks_agree_across_live_report_surfaces(archive, damaged):
    path = archive/'original-input.json'
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    rows(archive, 'llm_call_records.jsonl', [{
        'tick_id':'early', 'call_id':'relative', 'role':'planner',
        'provider_usage':{'context_calls':[{'input_artifact':{'path':path.name, 'sha256':sha}}]}}])
    if damaged:
        path.write_text('{"changed":true}')
    value = live.build_view(archive, 'early')
    expected = 'unverified' if damaged else 'verified'
    exact = value['exact_calls'][0]['input_checks'][0]
    overview = value['exact_role_input_checks'][0]['input_artifacts'][0]
    assert exact['status'] == overview['status'] == expected
    assert exact['path'] == overview['path'] == str(path)


def test_output_in_archive_symlink_or_existing_rejected(archive,tmp_path):
    link=tmp_path/'alias';link.symlink_to(archive,target_is_directory=True)
    for output in (archive/'view',link/'view',tmp_path):
        with pytest.raises(ValueError):live.write_view(archive,output)
    assert not (archive/'view').exists()


def test_english_html_keeps_original_nonenglish_evidence_in_json(archive,tmp_path):
    original = 'Ωμέγα λόγος <script>alert(1)</script>'
    rows(archive, 'llm_call_records.jsonl', [{'tick_id':'middle','response_text':original}])
    result = live.write_view(archive,tmp_path/'english',tick='middle')
    page=(tmp_path/'english/index.html').read_text()
    assert 'Ω' not in page and 'λ' not in page
    assert '\\u03a9' in page
    assert '<script>alert' not in page
    assert result['exact_calls'][0]['response_text']==original
    assert original in (tmp_path/'english/report.json').read_text()


@pytest.mark.parametrize('use_run_dir',[True,False])
def test_trex_report_accepts_run_and_archive(archive,tmp_path,use_run_dir,capsys):
    from trex.cli import main
    out=tmp_path/'cli-report'
    before=live.read_files(archive)
    assert main(['report',str(archive.parent if use_run_dir else archive),str(out),'--tick','middle'])==0
    assert live.read_files(archive)==before
    assert (out/'index.html').exists()
    assert json.loads((out/'report.json').read_text())['exact_calls'][0]['tick_id']=='middle'
    assert 'HTML:' in capsys.readouterr().out


def test_cli_output_refusal_and_missing_archive(archive,tmp_path):
    from trex.cli import main
    assert main(['report',str(archive),str(archive/'output')])==2
    assert main(['report',str(tmp_path/'absent'),str(tmp_path/'out')])==2
    assert not (archive/'output').exists()
    assert not (tmp_path/'out').exists()


def test_report_resolution_rejects_ambiguous_archive(archive):
    from trex.reporting.cli import archive_from_run
    (archive.parent/'evidence_summaries.jsonl').write_text('{}\n')
    with pytest.raises(ValueError,match='Ambiguous'):
        archive_from_run(archive.parent)


def test_cli_parser_does_not_load_reporting_on_other_commands():
    import subprocess
    import sys
    code = ('import sys; from trex.cli import _parser; '
            '_parser().parse_args(["design", "campaign.yaml", "--dry-run"]); '
            'assert not any(k.startswith("trex.reporting") for k in sys.modules)')
    subprocess.run([sys.executable,'-c',code],check=True)


def test_path_citations_use_the_selected_calls_verified_rounds(archive):
    from trex.llm.input_audit import record_input
    from trex.llm.context_packing import _static_header
    from trex.identity import digest
    from unittest.mock import patch
    with patch.dict("os.environ", {"TREX_LLM_AUDIT_DIR": str(archive)}):
        static = {"task_context": {"methods": {"m": {"source": "documented"}}}}
        marker = {"where": "system", "sha256": digest(static), "form": "full"}
        system = _static_header("full", marker["sha256"]) + json.dumps(static)
        user = {"task_context": {"methods": {"m": {}}, "static_context": marker}}
        first = record_input(system, [{"role": "user", "content": json.dumps(user)}])
        second = record_input("", [{"role": "user", "content": '{"context_dependency_evidence":{"rows":[null]}}'}])
    refs = ["task_context.methods.m.source", "task_context.methods.m.notes", "context_dependency_evidence.rows[0]"]
    call = {"tick_id": "control-only", "call_id": "p", "role": "planner",
            "response_text": json.dumps({"cards": [{"evidence_refs": refs}]}),
            "provider_usage": {"context_calls": [{"input_artifact": art} for art in (first, second)]}}
    rows(archive, "llm_call_records.jsonl", [call])
    def audit():
        view = live.build_view(archive)
        assert [item["call_id"] for item in view["exact_role_input_checks"]] == ["p"]
        return view["decision_explanations"][0]["path_citations"]
    a, b, c = audit()
    assert a["input_rounds"] == [1] and b["reason"] == "no_target" and c["input_rounds"] == [2]
    Path(second["path"]).write_text("{}")
    a, b, c = audit()
    assert a["input_rounds"] == [1] and b["reason"] == c["reason"] == "input_unavailable"


def test_recent_call_ticks_align_overview_and_inputs_including_retries(archive):
    ticks = ["t1", "t2", "t3", "t4", "t5", "t6", "t6"]
    rows(archive, "llm_call_records.jsonl", [
        {"tick_id": tick, "call_id": str(i), "role": "planner"} for i, tick in enumerate(ticks)])
    result = live.build_view(archive)
    assert [r["tick_id"] for r in result["exact_role_input_checks"]] == ticks[1:]
    assert [r["tick_id"] for r in result["selected_decision_overview"]] == ticks[1:-1]
    assert result["selected_decision_overview"][-1]["launches"] == []

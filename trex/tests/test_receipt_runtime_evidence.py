"""A method receipt carries measured runtime evidence and written limitations, and both reach the
Planner and Supervisor capability views (lease sizing, expected yield). Without them, a long-running
method with few finals shows the LLM nothing about its measured runtime or yield.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from trex import decision_context
from trex.campaign_entry import PrepareError, runtime_evidence_document
from trex.execution import campaign_runtime


BC = {"observations": [{"job_id": "job-0001", "settings": "official default_4stage_multimer, lengths 80-120",
                        "worker_gpu_h": 6.0, "outcome": "0 finals: lease reached; 160/160 MPNN sequences failed the "
                                                        "native AF2 prefilter"}],
      "summary": "A trimer BindCraft launch needs > 6 h at the official preset; yield unproven."}


def test_runtime_evidence_is_validated_and_bounded():
    assert runtime_evidence_document(BC) == BC
    for bad in ({}, {"observations": []}, {"observations": [{"job_id": "1", "worker_gpu_h": -1, "outcome": "x"}]},
                {"observations": [{"job_id": "1", "worker_gpu_h": float("nan"), "outcome": "x"}]},
                {"observations": [{"job_id": "1", "worker_gpu_h": 1.0, "outcome": ""}]},
                {"observations": [{"worker_gpu_h": 1.0, "outcome": "x"}]},
                {**BC, "unknown": 1},
                {"observations": BC["observations"] * 40}):
        with pytest.raises(PrepareError):
            runtime_evidence_document(bad)


def test_receipt_notes_reach_both_role_views(tmp_path):
    from trex.af2_observation import file_sha256
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"status": "qualified", "runtime_evidence": BC,
                                   "limitations": ["Trimer yield unproven: 0 finals in 6 h at official preset"]}))
    method = SimpleNamespace(qualification=SimpleNamespace(
        receipt=SimpleNamespace(path=str(receipt), sha256=file_sha256(receipt))))
    notes = campaign_runtime.receipt_notes(method)
    assert notes == {"runtime_evidence": BC, "limitations": ["Trimer yield unproven: 0 finals in 6 h at official preset"]}
    cap = {"executable": True, "requires_parent_pdb": False, "resource_class": "extended",
           "native_parameters": {"max_trajectories": {"minimum": 1, "maximum": 100}}, **notes}
    assert decision_context.compact_capability(cap)["runtime_evidence"] == BC
    for supervisor in (False, True):
        view = decision_context._core_capability(cap, supervisor)
        assert view["runtime_evidence"] == BC and view["limitations"] == notes["limitations"]
    # A changed receipt is refused, never silently read.
    receipt.write_text(json.dumps({"status": "qualified"}))
    with pytest.raises(ValueError, match="changed"):
        campaign_runtime.receipt_notes(method)
    # No receipt fields: nothing added (existing views unchanged).
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps({"status": "qualified"}))
    method = SimpleNamespace(qualification=SimpleNamespace(
        receipt=SimpleNamespace(path=str(plain), sha256=file_sha256(plain))))
    assert campaign_runtime.receipt_notes(method) == {}


def test_method_receipt_writes_runtime_evidence_and_limitations(tmp_path, monkeypatch):
    from trex.tests.fixtures import campaign_entry_prepare_and_approve as base
    from trex import campaign_entry as ce
    definition = base.cd45_with(tmp_path, ["complexa_beam", "bindcraft2"])
    monkeypatch.setattr(ce, "check_evaluator", lambda ref, defn, **kw: {"report": ref, "profile": base.EVALUATOR})
    write = base._write
    report = write(tmp_path / "report.json", {"fixture": True})
    passed = write(tmp_path / "audit.json", {"status": "passed"})
    params = write(tmp_path / "params.json", {"number_of_final_designs": {"type": "integer", "minimum": 1, "maximum": 100}})
    bound = write(tmp_path / "bound.json", {"kind": "bounded_initial_tranche", "initial_unique_limit": 16})
    runtime = write(tmp_path / "runtime.json", {"runtime": 1})
    evidence = write(tmp_path / "runtime_evidence.json", BC)

    def run(**overrides):
        values = dict(config=definition.yaml_path, family="bindcraft2", evaluator_report=report["path"], status="qualified",
                      native_parameters=params["path"], output_bound=bound["path"], control_support=None,
                      length_domain=[50, 120], evidence=[passed["path"]], runtime_file=[runtime["path"]], scope=None,
                      reviewer="reviewer.operator-decision", rationale="operator decision",
                      runtime_evidence=evidence["path"],
                      limitation=["CD45 yield unproven: 0 finals in 6 h at official preset"],
                      out=tmp_path / "out" / f"{len(list(tmp_path.glob('out/*')))}.json")
        values.update(overrides)
        assert ce.method_receipt(SimpleNamespace(**values)) == 0
        return json.loads(Path(values["out"]).read_text())
    receipt = run()
    assert receipt["runtime_evidence"] == BC
    assert receipt["limitations"] == ["CD45 yield unproven: 0 finals in 6 h at official preset"]
    assert receipt["official_default_containment"]["status"] == "contained"
    # prepare's selection still accepts it (the new fields are additive).
    rows = ce.select_methods(definition, {"methods": {"bindcraft2": write(tmp_path / "r.json", receipt)}},
                             target_profile=ce.build_target_profile(definition), evaluator={"profile": base.EVALUATOR},
                             source_root=base.ROOT)
    assert rows["bindcraft2"]["status"] == "selected", rows["bindcraft2"]["reason"]
    with pytest.raises(PrepareError, match="limitation"):
        run(limitation=["short"])
    with pytest.raises(PrepareError, match="runtime"):
        run(runtime_evidence=write(tmp_path / "bad.json", {"observations": []})["path"])
    plain = run(runtime_evidence=None, limitation=None)
    assert "runtime_evidence" not in plain and "limitations" not in plain


from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402,F811

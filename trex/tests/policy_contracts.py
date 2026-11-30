"""Run CPU regression tests and deterministic policy checks on synthetic evidence.

Write a JSON report covering current assessment replay and panel selection. No LLM or GPU is required.

Usage:
  python -m trex.tests.policy_contracts --out report.json [--skip-pytest]

``--skip-pytest`` omits the full-suite rerun when the caller has just run it.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from trex.evidence_reducer import (
    ReducerConfig,
)
from trex.panel import ProductionPanelConfig, select_production_panel
from trex.schemas import AxisStat, HypothesisCard, ResultRecord


def _axis(p: int, np: int, f: int, md: float | None) -> AxisStat:
    return AxisStat(p, np, f, None, md, "provisional", p + np + f)


def s6_assessment_replay() -> list[dict[str, Any]]:
    """Actual current call-owned assessments keep exact source and replay identity."""
    from copy import deepcopy
    from dataclasses import replace
    from types import SimpleNamespace
    from trex.assessment_memory import COMMITTED_UPDATES, commit_updates, history_index
    from trex.identity import RecordRef, digest
    from trex.schemas import to_jsonable
    origin='11111111-1111-4111-8111-111111111111'
    foreign='22222222-2222-4222-8222-222222222222'
    hypothesis=HypothesisCard('question',1,'Compare the measured interface.',[])
    original=to_jsonable(hypothesis)
    scope=RecordRef(origin,'hypothesis',hypothesis.hypothesis_id,digest(original)).to_dict()
    update={'question_id':'question','assessment':'supported','scope_ref':scope,'evidence_refs':[],
            'reason':'The measured result supports this interpretation.','supersedes_assessment_id':None,
            'next_discriminator':'Measure another same-sequence state.','contrary_evidence_refs':[]}
    _, committed=commit_updates([update],[hypothesis],author_call_id='planner-call',created_at='now',archive_id=origin)
    call=SimpleNamespace(role='planner',parse_status='ok',call_id='planner-call',provider_usage={COMMITTED_UPDATES:committed})
    _, replay=commit_updates([update],[hypothesis],author_call_id='planner-call',created_at='later',calls=[call],archive_id=origin)
    histories=history_index([hypothesis],[call],archive_id=origin)
    wrong_scope=deepcopy(update);wrong_scope['scope_ref']['archive_id']=foreign
    scope_rejections=[]
    _, wrong=commit_updates([wrong_scope],[hypothesis],author_call_id='foreign-call',created_at='now',archive_id=origin,rejections=scope_rejections)
    revision_rejections=[]
    _, stale=commit_updates([update],[replace(hypothesis,description='Revised question.')],author_call_id='stale-call',created_at='now',archive_id=origin,rejections=revision_rejections)
    forged=deepcopy(committed)
    if forged:forged[0]['assessment_id']='f'*64
    forged_call=SimpleNamespace(role='planner',parse_status='ok',call_id='planner-call',provider_usage={COMMITTED_UPDATES:forged})
    checks=[
      ('current call owns exactly one assessment',len(committed)==1 and histories['question']==committed),
      ('same author/update replay is idempotent',replay==[]),
      ('foreign archive cannot update local question',wrong==[] and scope_rejections==[{'question_id':'question','reason':'archive_question_scope_changed'}]),
      ('changed question rejects stale assessment',stale==[] and revision_rejections==[{'question_id':'question','reason':'archive_question_revision_changed'}]),
      ('forged assessment hash is excluded',history_index([hypothesis],[forged_call],archive_id=origin)=={'question':[]}),
      ('question stays stateless and unchanged',to_jsonable(hypothesis)==original and not hasattr(hypothesis,'assessment_history')),
    ]
    return [{'name':name,'ok':ok} for name,ok in checks]


def s7_panel_selection() -> dict[str, Any]:
    from tempfile import TemporaryDirectory
    temporary = TemporaryDirectory()
    from pathlib import Path
    pdb = Path(temporary.name) / 'complex.pdb'
    pdb.write_text('ATOM      1  CA  ALA B   1       0.000   0.000   0.000  1.00  0.00           C\n')
    def _c(rid, foldseek="FS_a", contact="C_a", epitope="E_a", sequence="S_a", q=0.7) -> ResultRecord:
        return ResultRecord(
            result_id=rid,
            parent_ids=[],
            target_id="t",
            method_family="complexa_beam",
            
            metrics={"pLDDT": 95, "iPAE": 0.18, "binder_scRMSD": 1.1, "calibrated_structure_confidence": q, "calibrated_interface_confidence": q, "hotspot_contact_satisfaction": q, "clash_developability_score": q},
            
            
            gpu_h=1.0,
            exit_status="ok",
            artifacts={"pdb_path": str(pdb)},
            bins={"foldseek_su": foldseek, "contact": contact, "epitope": epitope, "strict_sequence_cluster_id": sequence},
        )

    a = _c("a", foldseek="FS_a")
    b = _c("b", foldseek="FS_b")
    c_dup = _c("c", foldseek="FS_a", q=0.9)  # redundant FS but higher q

    p1 = select_production_panel([a, b, c_dup], cfg=ProductionPanelConfig(K=3))
    p2 = select_production_panel([c_dup, b, a], cfg=ProductionPanelConfig(K=3))  # input reorder

    same = p1.selected_ids == p2.selected_ids
    pv_positive = p1.panel_value > 0

    return {
        "deterministic_replay": same,
        "panel_value_positive": pv_positive,
        "panel_value": p1.panel_value,
        "selected_ids_p1": p1.selected_ids,
        "selected_ids_p2": p2.selected_ids,
    }


def run_pytest_full(repo_root: Path) -> dict[str, Any]:
    py = os.environ.get("TREX_SMOKE_PYTHON", sys.executable)
    cmd = [py, "-m", "pytest", "trex/tests/", "-q", "--tb=line"]
    started = time.time()
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env={**__import__("os").environ, "PYTHONPATH": str(repo_root)},
        capture_output=True,
        text=True,
    )
    return {
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout.splitlines()[-15:],
        "stderr_tail": proc.stderr.splitlines()[-15:],
        "elapsed_s": round(time.time() - started, 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    p.add_argument(
        "--skip-pytest",
        action="store_true",
        help="do not rerun the full pytest suite (the caller has just run it)",
    )
    args = p.parse_args()

    started = time.time()
    s6 = s6_assessment_replay()
    s7 = s7_panel_selection()
    pytest_report = ({"returncode": None, "skipped": "--skip-pytest: the caller ran the suite"}
                     if args.skip_pytest else run_pytest_full(args.repo_root))

    summary = {
        "schema": "trex.policy-contracts",
        "s6_assessment_pass": sum(1 for r in s6 if r["ok"]),
        "s6_assessment_total": len(s6),
        "s7_panel_deterministic": s7["deterministic_replay"],
        "s7_panel_value_positive": s7["panel_value_positive"],
        "pytest_returncode": pytest_report["returncode"],
        "wall_clock_s": round(time.time() - started, 2),
    }

    report = {
        "summary": summary,
        "s6": s6,
        "s7": s7,
        "pytest": pytest_report,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))

    overall_ok = (
        summary["s6_assessment_pass"] == summary["s6_assessment_total"]
        and summary["s7_panel_deterministic"]
        and summary["s7_panel_value_positive"]
        and (args.skip_pytest or summary["pytest_returncode"] == 0)
    )
    if not overall_ok:
        print("[trex_deterministic_smoke] FAILED", file=sys.stderr)
        raise SystemExit(2)
    print("[trex_deterministic_smoke] OK")


if __name__ == "__main__":
    main()

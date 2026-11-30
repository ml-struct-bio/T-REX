#!/usr/bin/env python
"""Real subscription CLI smoke through both production role validators.

Uses a synthetic one-design campaign and no scientific workers. Writes call records
and the raw role outputs to --out, and fails unless both roles produce usable output.
"""
import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

from trex import planner, supervisor
from trex.llm.claude_cli_client import DEFAULT_MODEL, cli_metadata
from trex.live_tick import _llm_call_record
from trex.provenance import source_tree_digest

#: Three target residues (chain A) and a two-residue parent binder (chain B), CA atoms only.
PARENT_ATOMS = (("A", 1, "ALA", (0, 0, 0)), ("A", 2, "GLY", (2, 0, 0)), ("A", 3, "CYS", (0, 3, 0)),
                ("B", 1, "TRP", (0, 0, 4)), ("B", 2, "TYR", (2, 2, 5)))


def synthetic_campaign(root: Path):
    """One final parent design in a structural campaign, projected by the controller's own builder.

    The same steps as the ``campaign`` test fixture (``trex/tests/test_campaign_control.py``,
    structural branch): the Planner and Supervisor need a current task/capability snapshot, which
    ``campaign_runtime.project`` builds from the archive and ledger. ProteinMPNN redesign is the one
    method offered; nothing is executed. Sets the campaign profile variables of this process and
    returns ``(evidence, hypotheses, candidates)``; the Supervisor gets one redesign candidate.
    """
    from trex.af2_observation import file_sha256
    from trex.archive import Archive
    from trex.campaign_contract import build_with_rejections
    from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE, STRUCTURAL_GOAL_PROFILE
    from trex.decision_rule_profiles import a5x_decision_rules
    from trex.execution import campaign_runtime
    from trex.execution.tranche_controller import TrancheController
    from trex.identity import digest
    from trex.output_identity import chain_sequences
    from trex.schemas import ActionCandidate, EvidenceSummary, ResultRecord, TargetConstraint

    root.mkdir(parents=True)
    parent_pdb, target_pdb = root / "parent.pdb", root / "target.pdb"
    atoms = [f"ATOM  {i:5d}  CA  {residue:3s} {chain}{number:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C  \n"
             for i, (chain, number, residue, (x, y, z)) in enumerate(PARENT_ATOMS, 1)]
    parent_pdb.write_text("".join(atoms) + "END\n")
    target_pdb.write_text("".join(line for line in atoms if line[21] == "A") + "END\n")
    target = TargetConstraint("cli_smoke_target", "receptor", chain_ids=["A"])
    mapping = [{"pdb": ["A", number, "", residue], "canonical": number}
               for chain, number, residue, _ in PARENT_ATOMS if chain == "A"]
    sequence = "AGC"
    context_path = root / "target_context.json"
    context_path.write_text(json.dumps({
        "schema": "trex.target-context",
        "target": {"sequence": sequence, "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
                   "residue_start": 1},
        "sources": {}, "claims": [],
        "objectives": {"allocation": {"profile": "su_per_worker_gpu_hour"}, "secondary_goals": []}}))
    os.environ.update(TREX_CAMPAIGN_GOAL_PROFILE=STRUCTURAL_GOAL_PROFILE,
                      TREX_CANONICAL_OBSERVATION_PROFILE=STRUCTURAL_BINDER_PROFILE,
                      TREX_TARGET_CONTEXT=str(context_path),
                      TREX_TARGET_CONTEXT_SHA256=hashlib.sha256(context_path.read_bytes()).hexdigest(),
                      TREX_TARGET_CONTEXT_TARGET_ID=target.target_id)
    config = {"schema": "trex.tranche-controller", "mode": "fixed_qualification", "total_gpu_h": 10.0,
              "canonical_evaluation_attempt_cap_s": 60, "observation_profile": STRUCTURAL_BINDER_PROFILE,
              "target_profile": {"target_id": target.target_id, "target_chains": ["A"], "scope": "cli_smoke",
                                 "structure_sha256": file_sha256(target_pdb),
                                 "sequence_sha256": digest({"A": list(chain_sequences(target_pdb)["A"])}),
                                 "residue_mapping": mapping, "mapping_sha256": digest(mapping)},
              "evaluator_profile": {f"{k}_sha256": digest(k) for k in ("revision", "weights", "settings")}}
    adapter = TrancheController(Archive(root / "archive"), target=target, target_pdb=target_pdb, config=config)
    adapter.ledger.qualify_evaluator(receipt_sha256=digest("cli_smoke_only"), healthy=True)
    generation = ActionCandidate(candidate_id="g", parent_result_id=None, method_family="bindcraft",
                                 config_delta={"resource_lease": {"max_worker_gpu_h": 0.1,
                                                                  "lease_expires_at": time.time() + 600}},
                                 hypothesis_refs=[])
    adapter.archive.append(generation)
    adapter.reserve_candidates([generation], request_id="wave")
    adapter.ledger.charge_generation("g", cumulative_gpu_h=0, final=True,
                                     full_launch_evaluation=a5x_decision_rules())
    adapter.archive.append(ResultRecord("r", ["g"], target.target_id, "bindcraft", {}, 0.001, "ok",
                                        {"bindcraft_filter_status": "accepted", "final_emission_ordinal": "0"},
                                        {"pdb_path": str(parent_pdb)}))
    adapter.config["campaign"] = {"observation_protocols": {STRUCTURAL_BINDER_PROFILE: {
        "kind": "af2_refold", "qualified": True, "executable": True, "status": "qualified"}}}
    redesign = {"executable": True, "requires_parent_pdb": True, "operator_id": "proteinmpnn_redesign_default",
                "lane_id": "redesign", "resource_class": "low", "runtime_bucket_id": "cli_smoke",
                "native_parameters": {"num_sequences": {"type": "integer", "minimum": 1, "maximum": 100}},
                "output_bound_semantics": {"kind": "qualified_exact_parameter_bound",
                                           "parameter": "num_sequences", "default": 2}}
    evidence = EvidenceSummary(
        tick_id="smoke_1", target_id=target.target_id, target_class="receptor", elapsed_wall_h=0,
        remaining_wall_h=10, completed_children=0, pending_children=0, recorded_gpu_h_total=0,
        recent_allocated_worker_gpu_h=0, strict_count=0, run_su_count=0, run_su_count_delta=0,
        su_per_gpu_h_recent=None, duplicate_fraction=None, top_bin_share=None, axis_stats={},
        joint_patterns=[], near_miss_count=0, state_label="low_evidence", design_examples=[])
    context = campaign_runtime.project(adapter, evidence, slots=1,
                                       method_capabilities={"proteinmpnn_redesign": redesign})
    evidence = replace(evidence, task_context=context)
    hypotheses = planner._materialize_cards(
        {"abstain": False, "confidence": 0.4, "cards": [redesign_card(evidence)], "rationale": "smoke"},
        target_id=target.target_id, tick_id=1)
    candidates, rejections = build_with_rejections(hypotheses, evidence)
    if not candidates:
        raise ValueError(f"Synthetic Supervisor candidate was rejected: {rejections}")
    return evidence, hypotheses, candidates


def redesign_card(evidence) -> dict:
    """A Planner-shaped card: redesign the synthetic parent and refold the descendants."""
    parent = evidence.task_context["input_rows"][0]["ref"]
    return {"description": "Observe whether parent sequence alternatives retain the pose. The parent "
                           "pose exists but retention after redesign is unknown. Measure canonical AF2 "
                           "retention and reconsider with measured metrics and incomplete evaluations.",
            "intent": "evidence_acquisition", "evidence_refs": ["EvidenceSummary"],
            "proposals": [{"method_family": "proteinmpnn_redesign", "config_delta": {"num_sequences": 2},
                           "execution_parent_ref": parent}],
            "comparison_refs": [{"ref": parent, "primary": True}],
            "requested_observations": [{"request_id": "q1", "kind": "af2_refold",
                                        "protocol_id": os.environ["TREX_CANONICAL_OBSERVATION_PROFILE"],
                                        "input_role": "generated_descendants"}]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--thinking", action="store_true", help="Enable model thinking")
    p.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default="medium")
    p.add_argument("--capture-thinking", action="store_true", help="Archive only summaries exposed by the CLI")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--evidence-archive",
        type=Path,
        help="Use the first real EvidenceSummary from this archive for the Planner",
    )
    args = p.parse_args(argv)
    model = (
        args.model
        if args.model.startswith("claude-cli/")
        else f"claude-cli/{args.model}"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    records_path = args.out / "llm_call_records.jsonl"
    if records_path.exists():
        p.error("--out already contains call records; choose a new directory")
    source_digest, source_files = source_tree_digest(Path(__file__).resolve().parents[1])
    metadata = cli_metadata()
    evidence, hypotheses, candidates = synthetic_campaign(args.out / "synthetic_campaign")
    planner_evidence = evidence
    families = None
    if args.evidence_archive:
        from trex.archive import Archive
        from trex.schemas import EvidenceSummary

        planner_evidence = next(
            Archive(args.evidence_archive).iter_records(EvidenceSummary)
        )
        families = ["complexa_beam", "structure_refilter"]
    outputs = {}
    records = []
    for role in ("planner", "supervisor"):
        print(f"Calling {role} via {model} ({metadata['auth_method']})", flush=True)
        start = time.monotonic()
        if role == "planner":
            cfg = planner.PlannerCallConfig(
                model=model, timeout_s=args.timeout, max_tokens=args.max_tokens,
                enable_thinking=args.thinking, effort=args.effort,
                capture_thinking=args.capture_thinking
            )
            prompt = (
                planner.planner_system_prompt()
                + "\n"
                + planner.build_user_prompt(
                    planner_evidence, [], families or [], available_families=families
                )
            )
            out = planner.call_planner(
                planner_evidence,
                [],
                families or [],
                tick_id_int=1,
                cfg=cfg,
                available_families=families,
            )
            usable = out.valid and not out.abstain and bool(out.cards)
        else:
            cfg = supervisor.SupervisorCallConfig(
                model=model, timeout_s=args.timeout, max_tokens=args.max_tokens,
                enable_thinking=args.thinking, effort=args.effort,
                capture_thinking=args.capture_thinking
            )
            prompt = (
                supervisor.supervisor_system_prompt()
                + "\n"
                + supervisor.build_user_prompt(evidence, hypotheses, candidates)
            )
            out = supervisor.call_supervisor(evidence, hypotheses, candidates, cfg=cfg)
            usable = out.valid and not out.abstain and bool(out.candidate_decisions)
        elapsed = time.monotonic() - start
        outputs[role] = {"usable": usable, "elapsed_s": elapsed, **asdict(out)}
        record = _llm_call_record(
            role,
            tick_id="smoke_1",
            cfg_model=model,
            prompt_text=prompt,
            raw_text=out.raw_text,
            valid=out.valid,
            fail_reason=out.fail_reason,

            abstain=out.abstain,
            fallback=not usable,
            latency_s=elapsed,
            usage={**out.usage, "invoked": True},
        )
        records.append(asdict(record))
        with records_path.open("a") as stream:
            stream.write(json.dumps(asdict(record)) + "\n")
        (args.out / f"{role}.json").write_text(
            json.dumps(outputs[role], indent=2) + "\n"
        )
        print(
            f"  valid={out.valid} usable={usable} elapsed={elapsed:.1f}s reason={out.fail_reason}",
            flush=True,
        )
    success = all(x["usable"] for x in outputs.values())
    summary = {
        "source_tree_sha256": source_digest,
        "source_file_count": source_files,
        "passed": success,
        "scope": "real CLI + production validators; no GPU workers; synthetic one-design campaign context",
        "planner_evidence_archive": str(args.evidence_archive)
        if args.evidence_archive
        else None,
        "runner": metadata,
        "model": model,
        "thinking_requested": args.thinking,
        "effort_requested": args.effort,
        "capture_thinking": args.capture_thinking,
        "resolved_models": sorted({m for r in records for m in r["provider_usage"].get("resolved_models", [])}),
        "thinking_blocks": sum(r["provider_usage"].get("thinking_blocks", 0) for r in records),
        "redacted_thinking_blocks": sum(r["provider_usage"].get("redacted_thinking_blocks", 0) for r in records),
        "roles": {
            k: {
                key: v[key]
                for key in ("usable", "valid", "abstain", "elapsed_s", "fail_reason")
            }
            for k, v in outputs.items()
        },
        "input_tokens": sum(r["tokens_in"] for r in records),
        "output_tokens": sum(r["tokens_out"] for r in records),
    }
    (args.out / "smoke_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())

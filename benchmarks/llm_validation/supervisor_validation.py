"""Supervisor output validation on four synthetic campaign-state cases.

Requires an existing LLM endpoint. No molecular backend is run.
Use python -m benchmarks.llm_validation.supervisor_validation --help for options.
"""
from __future__ import annotations
import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any
from benchmarks.llm_validation.planner_validation import case_productive, case_rescue_rich, case_stalled, case_diversity_short
from trex.schemas import ActionCandidate, HypothesisCard, to_jsonable
from trex.supervisor import SupervisorCallConfig, call_supervisor
from trex.candidate_hypotheses import hypothesis_ref

# Dedicated synthetic-source namespace; this tool never dispatches a campaign.
BENCHMARK_ARCHIVE_ID = "f98c4686-c434-4b3b-974e-0813db7af5b2"

def hypotheses_for_productive(target: str) -> list[HypothesisCard]:
    return [HypothesisCard(hypothesis_id='hyp_p1', tick_created=10, description='Continue Complexa beam: SU velocity remains positive. Expected iPAE to decrease against r_001.', evidence_refs=['tick_010', 'r_001'], proposals=[{'method_family': 'complexa_beam', 'config_delta': {}}]), HypothesisCard(hypothesis_id='hyp_p2', tick_created=11, description='MPNN redesign on near-miss parents may add diversity bins. Expected iPAE to decrease against r_001.', evidence_refs=['tick_010', 'r_001'], proposals=[{'method_family': 'proteinmpnn_redesign', 'config_delta': {}}, {'method_family': 'structure_refilter', 'config_delta': {}}])]

def hypotheses_for_rescue_rich(target: str) -> list[HypothesisCard]:
    return [HypothesisCard(hypothesis_id='hyp_rr1', tick_created=12, description='iPAE is the dominant failure axis; MPNN interface redesign should rescue. Expected iPAE to decrease against r_betv_010.', evidence_refs=['tick_012', 'r_betv_010'], proposals=[{'method_family': 'proteinmpnn_redesign', 'config_delta': {}}])]

def hypotheses_for_stalled(target: str) -> list[HypothesisCard]:
    return [HypothesisCard(hypothesis_id='hyp_s1', tick_created=15, description='Local search exhausted; Complexa MCTS/FK-steering escape may unlock new scaffolds. Expected pLDDT to increase against r_sc2_021. Expected iPAE to decrease against r_sc2_021.', evidence_refs=['tick_015', 'r_sc2_021'], proposals=[{'method_family': 'complexa_mcts', 'config_delta': {}}, {'method_family': 'complexa_fk_steering', 'config_delta': {}}])]

def hypotheses_for_redundant(target: str) -> list[HypothesisCard]:
    return [HypothesisCard(hypothesis_id='hyp_d1', tick_created=18, description='Foldseek top bin is saturated; explore new initializations. Expected binder_scRMSD to decrease against r_pdl_080.', evidence_refs=['tick_018', 'r_pdl_080'], proposals=[{'method_family': 'complexa_best_of_n', 'config_delta': {}}])]

def candidates_for_hyps(hyps: list[HypothesisCard]) -> list[ActionCandidate]:
    out = []
    parents = {"hyp_p2": "r_001", "hyp_rr1": "r_betv_010"}
    for h in hyps:
        for proposal in h.proposals:
            family = proposal["method_family"]
            out.append(ActionCandidate(
                candidate_id=f"cand_{h.hypothesis_id}_{len(out)+1:03d}",
                hypothesis_refs=[hypothesis_ref(h, archive_id=BENCHMARK_ARCHIVE_ID)],
                parent_result_id=parents.get(h.hypothesis_id)
                    if family in {"proteinmpnn_redesign", "structure_refilter"} else None,
                method_family=family, config_delta=dict(proposal["config_delta"])))
    return out
CASES = [('productive_cd45_like', case_productive, hypotheses_for_productive, {'exploit_min': 0.45, 'explore_max': 0.3}), ('rescue_rich_betv1_like', case_rescue_rich, hypotheses_for_rescue_rich, {'rescue_min': 0.4}), ('stalled_sc2rbd_like', case_stalled, hypotheses_for_stalled, {'explore_min': 0.25, 'exploit_max': 0.45}), ('stalled_redundant_pdl1', case_diversity_short, hypotheses_for_redundant, {'explore_min': 0.25})]

def assess_mode_mixture(out_mixture: dict[str, float], expectations: dict[str, float]) -> dict[str, Any]:
    checks = {}
    if not out_mixture:
        return {'all_ok': False, 'reason': 'empty_mixture'}
    s = sum(out_mixture.values())
    norm = {k: v / s for (k, v) in out_mixture.items()} if s > 0 else out_mixture
    for (k, v) in expectations.items():
        mode = k.split('_')[0]
        if k.endswith('_min'):
            checks[k] = norm.get(mode, 0.0) >= v
        elif k.endswith('_max'):
            checks[k] = norm.get(mode, 0.0) <= v
    return {'all_ok': all(checks.values()), 'checks': checks, 'normalized_mixture': norm}

def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    cfg = SupervisorCallConfig(model=args.model, base_url=args.base_url, max_tokens=args.max_tokens, enable_thinking=args.enable_thinking, )
    records: list[dict[str, Any]] = []
    started = time.time()
    for repeat in range(args.repeats):
        for (name, build_e, build_h, expectations) in CASES:
            (_, evidence) = build_e()
            hyps = build_h(evidence.target_id)
            cands = candidates_for_hyps(hyps)
            t0 = time.time()
            out = call_supervisor(evidence, hyps, cands, cfg=cfg)
            elapsed = time.time() - t0
            assessment = assess_mode_mixture(out.mode_mixture, expectations) if out.valid and out.mode_mixture else {'all_ok': False, 'reason': 'no_valid_mixture'}
            rec = {'case': name, 'repeat': repeat, 'state': evidence.state_label, 'n_candidates_in': len(cands), 'elapsed_s': round(elapsed, 2), 'valid': out.valid, 'abstain': out.abstain,  'fail_reason': out.fail_reason, 'mode_mixture': out.mode_mixture, 'n_decisions': len(out.candidate_decisions), 'decisions_per_mode': {m: sum((1 for d in out.candidate_decisions if d.mode == m)) for m in ('exploit', 'rescue', 'explore')}, 'global_ranks': [d.global_rank for d in out.candidate_decisions], 'mixture_assessment': assessment, 'usage': out.usage}
            if not out.valid:
                rec['raw_excerpt'] = (out.raw_text or '')[:1200]
            records.append(rec)
            print(json.dumps({k: rec[k] for k in ('case', 'valid', 'n_decisions', 'mode_mixture', 'fail_reason', 'elapsed_s')}))
    valid_records = [r for r in records if r['valid']]
    mixture_ok = [r for r in valid_records if r['mixture_assessment']['all_ok']]
    summary = {'model': cfg.model, 'base_url': cfg.base_url, 'total_calls': len(records), 'valid_calls': len(valid_records), 'valid_rate': len(valid_records) / len(records) if records else 0.0, 'mixture_aligned_with_state_rate': len(mixture_ok) / len(valid_records) if valid_records else 0.0,    'median_latency_s': statistics.median([r['elapsed_s'] for r in records]) if records else None, 'wall_clock_s': round(time.time() - started, 1), 'schema': 'trex.supervisor-validation'}
    return {'summary': summary, 'records': records}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='claude-cli/claude-opus-5')
    p.add_argument('--base-url', default='')
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--max-tokens', type=int, default=4096)
    p.add_argument('--enable-thinking', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--min-valid-rate', type=float, default=0.8)
    p.add_argument('--fail-under', action='store_true')
    args = p.parse_args()
    report = run_smoke(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report['summary'], indent=2, sort_keys=True))
    if args.fail_under and report['summary']['valid_rate'] < args.min_valid_rate:
        raise SystemExit(2)
if __name__ == '__main__':
    main()

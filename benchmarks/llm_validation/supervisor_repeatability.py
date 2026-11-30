"""Supervisor ranking repeatability and sampling sensitivity on a fixed candidate set.

Requires an existing LLM endpoint. No molecular backend is run.
Use python -m benchmarks.llm_validation.supervisor_repeatability --help for options.
"""
from __future__ import annotations
import argparse
import json
import statistics
import time
from itertools import combinations
from pathlib import Path
from typing import Any
from benchmarks.llm_validation.planner_validation import case_productive
from trex.schemas import ActionCandidate, HypothesisCard
from trex.supervisor import SupervisorCallConfig, call_supervisor
from trex.candidate_hypotheses import hypothesis_ref

# Dedicated synthetic-source namespace; this tool never dispatches a campaign.
BENCHMARK_ARCHIVE_ID = "f98c4686-c434-4b3b-974e-0813db7af5b2"

def build_reliability_case() -> tuple[list[HypothesisCard], list[ActionCandidate]]:
    """5 candidates, 3 modes, with planted quality ordering.

    Rough expected supervisor ranking based on evidence quality:
      exploit: c_a (clear best, supported hypothesis) > c_b (also supported)
      rescue:  c_c (high-quality near-miss) > c_d (borderline)
      explore: c_e (sole MCTS explore)
    """
    hyps = [HypothesisCard(hypothesis_id='hyp_A', tick_created=10, description='Strong exploit signal: complexa_beam is producing strict successes. Expected iPAE to decrease against r_001.', evidence_refs=['tick_010', 'r_001'], proposals=[{'method_family': 'complexa_beam', 'config_delta': {}}]), HypothesisCard(hypothesis_id='hyp_B', tick_created=11, description='Secondary exploit: diversify on top hits to add panel coverage. Expected binder_scRMSD to decrease against r_001.', evidence_refs=['tick_010', 'r_001'], proposals=[{'method_family': 'complexa_best_of_n', 'config_delta': {}}]), HypothesisCard(hypothesis_id='hyp_C', tick_created=12, description='High-quality near-miss: MPNN redesign should rescue iPAE on r_088. Expected iPAE to decrease against r_088.', evidence_refs=['tick_010', 'r_088'], proposals=[{'method_family': 'proteinmpnn_redesign', 'config_delta': {}}]), HypothesisCard(hypothesis_id='hyp_D', tick_created=13, description='Borderline rescue: structure_refilter retrying weaker candidates. Expected iPAE to decrease against r_088.', evidence_refs=['tick_010', 'r_088'], proposals=[{'method_family': 'structure_refilter', 'config_delta': {}}]), HypothesisCard(hypothesis_id='hyp_E', tick_created=14, description='Single explore: Complexa MCTS for diversity beyond the beam lineage. Expected binder_scRMSD to decrease against r_001.', evidence_refs=['tick_010', 'r_001'], proposals=[{'method_family': 'complexa_mcts', 'config_delta': {}}])]
    candidates = []
    names = {"complexa_beam": "c_a", "complexa_best_of_n": "c_b",
             "proteinmpnn_redesign": "c_c", "structure_refilter": "c_d", "complexa_mcts": "c_e"}
    parents = {"hyp_C": "r_088", "hyp_D": "r_088"}
    for h in hyps:
        proposal = h.proposals[0]
        family = proposal["method_family"]
        candidates.append(ActionCandidate(
            candidate_id=names[family], hypothesis_refs=[hypothesis_ref(h, archive_id=BENCHMARK_ARCHIVE_ID)],
            parent_result_id=parents.get(h.hypothesis_id), method_family=family,
            config_delta=dict(proposal["config_delta"])))
    return (hyps, candidates)

def kendall_tau(rank_a: list[str], rank_b: list[str]) -> float | None:
    """Kendall tau on two orderings of the same set of items.
    Returns None if orderings differ in items or are shorter than 2."""
    if set(rank_a) != set(rank_b) or len(rank_a) < 2:
        return None
    pos_a = {x: i for (i, x) in enumerate(rank_a)}
    pos_b = {x: i for (i, x) in enumerate(rank_b)}
    items = rank_a
    concordant = 0
    discordant = 0
    for (x, y) in combinations(items, 2):
        sign_a = pos_a[x] - pos_a[y]
        sign_b = pos_b[x] - pos_b[y]
        if sign_a * sign_b > 0:
            concordant += 1
        elif sign_a * sign_b < 0:
            discordant += 1
    n = concordant + discordant
    if n == 0:
        return None
    return (concordant - discordant) / n

def mixture_l1(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) | set(b)
    return sum((abs(a.get(k, 0) - b.get(k, 0)) for k in keys))

def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    (_, evidence) = case_productive()
    (hyps, candidates) = build_reliability_case()
    base_cfg = SupervisorCallConfig(model=args.model, base_url=args.base_url, max_tokens=args.max_tokens, )
    if args.temperatures:
        raise ValueError('Claude Code CLI does not expose temperature; omit --temperatures')
    started = time.time()
    records: list[dict[str, Any]] = []
    temps = [None] * args.repeats
    for k in range(args.repeats):
        cfg = SupervisorCallConfig(model=base_cfg.model, base_url=base_cfg.base_url, max_tokens=base_cfg.max_tokens, enable_thinking=base_cfg.enable_thinking,  timeout_s=base_cfg.timeout_s, temperature=temps[k])
        t0 = time.time()
        out = call_supervisor(evidence, hyps, candidates, cfg=cfg)
        elapsed = time.time() - t0
        per_mode_rank: dict[str, list[str]] = {}
        for d in out.candidate_decisions:
            per_mode_rank.setdefault(d.mode, []).append((d.global_rank, d.candidate_id))
        per_mode_order = {m: [cid for (_, cid) in sorted(pairs)] for (m, pairs) in per_mode_rank.items()}
        records.append({'repeat': k, 'temperature': temps[k], 'temperature_supported': False, 'usage': out.usage, 'valid': out.valid,  'fail_reason': out.fail_reason, 'mode_mixture': out.mode_mixture, 'per_mode_order': per_mode_order, 'n_decisions': len(out.candidate_decisions), 'elapsed_s': round(elapsed, 2)})
        print(f'  [run {k + 1}/{args.repeats}] temp={temps[k]} valid={out.valid} mix={out.mode_mixture} per_mode={per_mode_order}')
    valid_records = [r for r in records if r['valid']]
    pairwise: list[dict[str, Any]] = []
    if len(valid_records) >= 2:
        for (i, j) in combinations(range(len(valid_records)), 2):
            (a, b) = (valid_records[i], valid_records[j])
            mode_taus = {}
            for mode in set(a['per_mode_order']) | set(b['per_mode_order']):
                tau = kendall_tau(a['per_mode_order'].get(mode, []), b['per_mode_order'].get(mode, []))
                if tau is not None:
                    mode_taus[mode] = round(tau, 3)
            pairwise.append({'i': a['repeat'], 'j': b['repeat'], 'mixture_l1': round(mixture_l1(a['mode_mixture'], b['mode_mixture']), 3), 'mode_kendall_taus': mode_taus, 'top1_agreement': {mode: a['per_mode_order'].get(mode, [''])[:1] == b['per_mode_order'].get(mode, [''])[:1] for mode in set(a['per_mode_order']) | set(b['per_mode_order'])}})
    all_taus = [tau for p in pairwise for tau in p['mode_kendall_taus'].values()]
    mixture_l1s = [p['mixture_l1'] for p in pairwise]
    top1_agree_rate = sum((1 for p in pairwise for v in p['top1_agreement'].values() if v)) / max(1, sum((1 for p in pairwise for _ in p['top1_agreement'])))
    summary = {'model': base_cfg.model, 'n_repeats': args.repeats, 'n_valid': len(valid_records), 'kendall_tau_median': statistics.median(all_taus) if all_taus else None, 'kendall_tau_mean': statistics.mean(all_taus) if all_taus else None, 'kendall_tau_min': min(all_taus) if all_taus else None, 'mixture_l1_median': statistics.median(mixture_l1s) if mixture_l1s else None, 'mixture_l1_max': max(mixture_l1s) if mixture_l1s else None, 'top1_agreement_rate': top1_agree_rate,   'wall_clock_s': round(time.time() - started, 2), 'schema': 'trex.supervisor-repeatability', 'interpretation': 'kendall_tau_median >= 0.6 → ranking is stable, BTL not needed for MVP. < 0.6 → BTL/Elo averaging would materially reduce ranking noise.'}
    return {'summary': summary, 'records': records, 'pairwise': pairwise}

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='claude-cli/claude-opus-5')
    p.add_argument('--base-url', default='')
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--max-tokens', type=int, default=4096)
    p.add_argument('--temperatures', type=float, nargs='*', default=None, help='Unsupported by Claude Code CLI; omit this option.')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    report = run_smoke(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report['summary'], indent=2, sort_keys=True))
if __name__ == '__main__':
    main()

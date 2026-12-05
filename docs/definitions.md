# Definitions

## Strict success

A design is a **strict success** when its AF2 evaluation (canonical AF2 or, for a Complexa
design under the default profile, Complexa's own AF2 check) passes all three
cutoffs ([`structural_baseline.yaml`](../trex/data/config/evaluation/structural_baseline.yaml),
[`success_criteria.py`](../trex/success_criteria.py)):

| Metric | Cutoff | Definition |
|---|---|---|
| `pLDDT` | ≥ 90 | Mean pLDDT (0–100) over binder residues |
| `iPAE` | ≤ 7/31 (≈ 0.226) | Mean of the target→binder and binder→target PAE blocks, divided by 31 Å |
| `binder_scRMSD` | < 1.5 Å | Cα RMSD between the predicted and the designed binder after superposing the binder onto itself |

Both structural profiles, the default `canonical_af2_structural` and
`canonical_af2_binder_aligned`, measure `binder_scRMSD` after superposing the binder
onto itself, as the Proteina-Complexa benchmark does; the RMSD after superposing the
target is recorded as a diagnostic. Under the default profile a Complexa design's value
comes from the prediction of Complexa's own AF2 check (its runtime overlay records the
predicted binder Cα coordinates).

A missing or out-of-range metric never passes. Near misses are reported to the
LLMs as evidence but earn no credit. Under the default profile, a near miss is a
complete result that is not strict and has at most one metric beyond its near-pass
margin (5 pLDDT, 0.05 iPAE or 0.3 Å), by at most ten margins; every other metric
passes or misses by at most its margin. Under `canonical_af2_binder_aligned`, every
metric passes or misses by at most its margin. A
campaign may set other cutoffs in `execution.strict_thresholds`; the run records
them and results are comparable only under the same thresholds. Native scores of
the design methods never count.

## Canonical AF2 evaluation

Designs admitted for canonical evaluation are re-predicted by the `structure_refilter` family
([`af2_protocol.py`](../trex/af2_protocol.py), [`af2_refilter_runner.py`](../trex/af2_refilter_runner.py)):
ColabDesign's AF2 binder protocol with one AlphaFold-Multimer v3 model,
3 recycles, bfloat16, a single sequence per chain (no MSA), dropout off, and the
designed complex as the initial guess (the designed binder as a template with
inter-chain template information removed). Designs from every method are evaluated
this way, with one exception under the default profile: a Complexa design is judged by
Complexa's own AF2 check, which Complexa runs on each design with one AlphaFold-Multimer
v3 model, 3 recycles and the designed complex as the initial guess (settings pinned at
launch), on the same three metrics and cutoffs. Such a launch reserves no separate
canonical evaluation.
Under the default profile, each canonical evaluation uses an AF2 seed and one of the five
AlphaFold-Multimer models (`model_1_multimer_v3` to `model_5_multimer_v3`), both derived
from its evaluation ID and the campaign seed ([`trex/backends/af2.py`](../trex/backends/af2.py),
[`trex/af2_models.py`](../trex/af2_models.py)); a retry keeps both. A Complexa launch uses the
model derived from its candidate ID and the campaign seed. The canonical evaluation of a Proton
paired arm, and its evaluator-seed calibration repeats, use the model of the parent's canonical
evaluation, so a paired comparison holds the model fixed. The model is drawn uniformly, is
not a launch setting and is not shown to the LLMs. Each result records its model (`af2_model_name`), and `final_su.json`
counts strict results per model. A Complexa result whose AF2 receipt names another model
than the launch requested keeps the model that ran and is flagged (`af2_model_mismatch`,
also counted in `final_su.json`). Other profiles and optional observations use
`model_1_multimer_v3`; optional observations use seed 0. The methods' other
scores are kept only as diagnostics. Only completed canonical evaluations and, for
Complexa designs, Complexa's own AF2 check can earn strict-success credit.
Each evaluation attempt is limited by
`canonical_evaluation_attempt_cap_s` in `common.template.json` (180 s;
`trex prepare --l-attempt-cap-s` overrides it and the override is recorded). An
evaluation is retried once, and only after a transient failure.

## Structurally unique successes (SU)

SU is the number of clusters when all strict successes of a run are clustered with
Foldseek `easy-cluster` on the binder chain alone, with `--alignment-type 1`
(TM-align), `--tmscore-threshold <TM>`, `--min-seq-id 0.0`, `--cov-mode 0` and one
thread ([`foldseek_clusterer.py`](../trex/foldseek_clusterer.py), [`final_su.py`](../trex/final_su.py)).
The TM threshold is `policy.foldseek_su_tm_score` (0.6). If clustering does not
cover every strict success, no SU is reported (not a lower number).

## GPU-hour denominator

`allocated_worker_gpu_h_total` = wall time of the run's Slurm allocations (from each
job's start to the campaign stop or allocation cutoff, including startup and worker
cleanup, summed over resubmissions) × number of worker GPUs. Idle worker time, canonical evaluation and optional observations are
included; the Qwen serving GPU and CPU-only readout are not.

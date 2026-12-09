# Configure a campaign

`campaign.yaml` (schema `trex.campaign`) defines a run; it references the target
files, the template and the target context. Installation paths stay in the
installation profile. Relative paths
resolve next to the YAML file. Fields you normally change:

| Field | Meaning |
|---|---|
| `run.archive_root` | Directory that holds run directories; a relative path is relative to `campaign.yaml` |
| `run.worker_gpus` | Logical GPU indices of the workers; together with `run.llm_gpu` they must be `0..N-1` |
| `run.llm_gpu` | `null` for Claude; the serving GPU index for Qwen |
| `run.max_wall_hours` | Allocation length; also the Slurm `--time` |
| `run.seed` | Campaign seed |
| `run.enabled_families` | Methods the LLMs may use; must include `structure_refilter` |
| `llm.profile` | One of the [LLM profiles](llm_access.md) |
| `llm.max_cost_usd` | `null`, or a ceiling on the provider-reported cost of LLM calls (Claude profiles only; refused for Qwen) |
| `execution.evaluation_tranche_size` | Unique sequences per launch reserved for canonical AF2 evaluation at launch, and the default size of later evaluation requests (1 in the publication example) |
| `execution.binder_length_limits` | Binder length search domain for all methods (`[10, 250]`) |
| `execution.binder_length_request` | Default binder length range requested from every generator unless a launch sets its own (`[lo, hi]`, or per method); also written into the Complexa target configuration (`[50, 120]`) |
| `execution.strict_thresholds` | Optional per-run strict cutoffs ([definitions](definitions.md#strict-success)) |
| `execution.automatic_observation` | `null`, or optional cross-model predictions for new SU ([example](../examples/publication_campaign/README.md#optional-cross-model-observations)) |
| `memory.target_context_path` | Target context JSON (sequence, objective, background claims) |

Keep the other `execution` and `policy` values of the example: they select the
current campaign profile (`structural_campaign`), the canonical evaluation
(`canonical_af2_structural`, `af2_refold`) and the structural-diversity profile
(`tm_score_0_6`). SU clustering uses Foldseek TM-score 0.6 by default; set
`policy.foldseek_su_tm_score` to change it (`policy.foldseek_collapse_tm_score`
follows unless set). After a run is prepared, its inputs are frozen; to change
anything, prepare a new run.

Optional secondary goals (for example affinity or pH dependence), optional
optimizers and diagnostics are declared separately from the method pool; see
[goals and objectives](goals.md).
Goals guide the LLMs but never change strict success or SU.

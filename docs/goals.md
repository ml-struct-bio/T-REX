# Goals and objectives

Every T-REX campaign optimizes one objective: **structurally unique strict
successes (SU) per worker GPU-hour**. A campaign can add **secondary goals**, such
as affinity or pH dependence, that guide the Planner and Supervisor without changing
how SU is counted. This page explains what is fixed, where goals are written, how
background claims are tied to goals, and how to see what the LLMs receive.

## The objective

The objective is declared in the target context (`target.context.json`):

```json
"objectives": {
  "allocation": {"profile": "su_per_worker_gpu_hour"},
  "secondary_goals": []
}
```

`su_per_worker_gpu_hour` is the only accepted allocation profile; any other value
is rejected. The LLMs receive it as `task_context.goal`:

| Field | Value |
|---|---|
| `profile` | `su_per_worker_gpu_hour` |
| `primary` | `canonical strict unique structures per live worker-wall GPU-hour` |
| `denominator` | `allocated_worker_gpu_h_total` |
| `secondary_goals` | The goal list (empty: SU-only) |
| `source_sha256` | SHA256 of the frozen target context of the run |
| `experimental_endpoints`, `beyond_threshold_bonus`, `SU_role` | `unmeasured`, `false`, and a statement that SU is a computational allocation objective |

The instruction text that explains the objective to both LLMs is in
[`trex/data/config/prompts/objective.yaml`](../trex/data/config/prompts/objective.yaml).

What a campaign can set, in `campaign.yaml`:

| Setting | Field |
|---|---|
| Strict cutoffs (pLDDT, iPAE, binder scRMSD) | `execution.strict_thresholds` ([strict success](definitions.md#strict-success)) |
| TM-score threshold of the SU clustering | `policy.foldseek_su_tm_score` |
| Worker GPUs and wall time (the denominator) | `run.worker_gpus`, `run.max_wall_hours` |
| Methods the LLMs may use | `run.enabled_families` |

What stays fixed: strict success comes only from the AF2 evaluation in
[definitions](definitions.md#canonical-af2-evaluation) (canonical AF2, or Complexa's own AF2
check for Complexa designs); SU
is the number of Foldseek clusters of strict successes
([definition](definitions.md#structurally-unique-successes-su)); the denominator is
the allocated worker GPU-hours ([definition](definitions.md#gpu-hour-denominator)).
Secondary goals, method scores, optional observations and diagnostics never add
strict or SU credit, and there are no per-goal quotas or reserved budgets: all work
shares one budget and deadline.

## SU-only and goal campaigns

A campaign is **SU-only** when `objectives.secondary_goals` is `[]` (the CD45
example). It becomes a **goal campaign** in one of two ways.

**Edit the target context.** Put the goal list in `objectives.secondary_goals` of
your copy of `target.context.json`.

**Select a variant in `campaign.yaml`.** Keep the SU-only target context and add a
`variant` section:

```yaml
variant:
  selected: target_goals            # or su_only
  target_goals:
    secondary_goals: goals.json     # a goal-list file relative to the YAML, or an inline list
    # optimizers: [arcrefine, proton_pottsmpnn_redesign]
    # diagnostics: {enabled_groups: [ph_geometry]}
```

With `target_goals`, `trex campaign profile` and `trex prepare` write the derived
definition next to the YAML (`<config name>.target_goals-<hash>.yaml`, for example
`campaign.qwen4.target_goals-<hash>.yaml`, plus `.template.json`,
`.context.json` and `.derivation.json`), add `-goals` to the campaign name and
prepare from it; the base files are not changed. The YAML must therefore lie
outside the T-REX checkout. `su_only` uses the YAML as written, without the two
optional optimizers. The variant requires the base context to be SU-only
(`secondary_goals: []`), so the same study folder can produce both kinds of run.

## Secondary goals

A goal list is a JSON (or YAML) list. Each goal has:

| Field | Required | Content |
|---|---|---|
| `id` | yes | Unique identifier, used by `goal_ids` of claims |
| `description` | yes | The desired outcome in words |
| `criteria` | no | A named mapping of declared assay requirements, for example `{"max_KD_nM": 100}`; finite JSON values |
| `tools` | no | Optional tools offered for this goal: an optimizer (`arcrefine`, `proton_pottsmpnn_redesign`) or a registered optional observation protocol (for example `mouse_af2_refold`) |

List order is priority. A goal stays unassessed until a measurement exists; the
LLMs are told that structural predictions and proxies cannot confirm an assay
endpoint. Tools are never chosen from a goal's wording: select them with `tools`
(or the variant's `optimizers`) and give each its execution contract in the runtime
registry and its target inputs ([optional optimizers](#optional-optimizers)). A tool
listed for several goals is available once,
for any goal. [target_goals.fields.yaml](../examples/publication_campaign/target_goals.fields.yaml)
shows a pH-dependence goal with Proton-PottsMPNN and an ortholog-binding goal with
an ortholog AF2 observation.

## Optional optimizers

ArcRefine (`arcrefine`) and Proton-PottsMPNN (`proton_pottsmpnn_redesign`) are built-in
method families that redesign an existing parent design. Their native scores earn no
strict or SU credit. With a `variant` section, selecting one through a goal's `tools` or
`optimizers` adds it to `run.enabled_families`; if you edit the target context directly,
also add it to `run.enabled_families` yourself. `trex prepare` then needs:

| | ArcRefine | Proton-PottsMPNN |
|---|---|---|
| Installation profile | `TREX_ARCREFINE_REPO`: checkout of the [upstream source](citations.md) at commit `ac471a904057defe7f9650705e2366a27b233fb1`, without tracked changes. `TREX_ARCREFINE_PYTHON`: an interpreter that runs `python -m structural_carryover.cli` with the checkout's `src` on `PYTHONPATH`. Both absolute | None |
| Runtime registry | `methods.arcrefine.execution_contract` | `methods.proton_pottsmpnn_redesign.execution_contract`, and the `proton` section with `runtime_manifest` and `python` ([runtime registry](running.md#runtime-registry)) |
| Campaign template | Nothing | An `optional.proton` section in `common.template.json` |
| Campaign YAML (optional) | `execution.arcrefine.native_parameters`; omitted options keep the pinned upstream defaults | `execution.proton_design` and `execution.proton_parent_criteria` |

ArcRefine declares three parameters, which its execution contract may narrow:
`max_outputs` (exactly 1), `phase_effort` (`light`, `standard` or `extended`) and
`gradient_samples` (2, 4 or 8).
[target_goals.fields.yaml](../examples/publication_campaign/target_goals.fields.yaml)
shows the optional campaign-YAML fields. Setup of these optimizers is not covered here.

## Diagnostics groups

Diagnostics are cheap CPU measurements recorded with each new result and shown to
the LLMs as evidence; they earn no credit. They are off unless selected, and only
take effect when at least one secondary goal is set. Two groups exist:

| Group | Measures | Inputs (`diagnostics` object of the target context) |
|---|---|---|
| `ph_geometry` | Contacts between the listed target histidines and binder acidic residues, and the binder's titratable interface residues; optional PROPKA estimates need the `diagnostics` extra | `histidine_positions` (reference positions that must be histidines), optional `ph_values` (two increasing values, default `[6.5, 7.4]`), `histidine_pka_assumptions` |
| `mouse_conservation` | Whether target residues in contact with the binder are conserved in an ortholog | `mouse_sequence` and `mouse_sequence_sha256`; optional `mouse_residue_mapping` (0-based target index to 0-based ortholog index, as strings to integers; without it a global sequence alignment is used); `mouse_by_chain` for multichain targets, where each entry requires its own `mouse_residue_mapping` |

Select them with `diagnostics.enabled_groups` in the target context, or with
`variant.target_goals.diagnostics.enabled_groups`; a variant uses only its own
selection, not the base context's.

The controller environment that `trex setup` creates (`.venv-serving`) has no pip.
Install the `diagnostics` extra there with uv 0.11.1 on `PATH`:
`uv pip install --python "$(command -v python)" -e '.[diagnostics]'`, from the checkout
with that environment active.

## Target-context claims and `goal_ids`

`claims` in the target context are short background statements shown to both LLMs
as reviewed prior information, not as observations:

```json
{"id": "affinity_construct", "scope": "campaign_configuration",
 "goal_ids": ["human_affinity"],
 "text": "Affinity for the human_affinity goal refers to the 88-residue CD45 crop (chain A) used for design."}
```

- `id` (unique), `scope` (`reference`, `hypothesis`, `specification`,
  `published_reference`, `official_specification`, `model_scope` or
  `campaign_configuration`) and `text` (at most 1000 characters) are required.
- `source_ids` refer to entries of `sources` (each with an `https://` URL).
- `goal_ids` show the claim only while at least one of the listed goals is active.
  A claim without `goal_ids` is always shown. In an SU-only run, every claim with
  `goal_ids` is hidden; sources used only by hidden claims are hidden as well.
- Every ID in `goal_ids` must name a goal the campaign defines: a goal of the target
  context's `secondary_goals` or, when `campaign.yaml` has a `variant` section, of
  `variant.target_goals.secondary_goals` (whichever variant is selected).
  `trex campaign profile` and `trex prepare` reject a claim that names any other ID
  and list the claim, the unknown IDs and the defined goals.

Limits: 12 claims, 12 sources, 24 KiB for the file and 8 KiB for the view rendered
for the LLMs. Measured binder results belong in the archive, not in claims.

## See what the LLMs receive

**Fixed instructions.** The Planner and Supervisor system prompts of the default
campaign profile, from the checkout:

```bash
python scripts/all_prompts.py --role campaign | less
```

Goals and claims reach the LLMs in the campaign context, as `task_context.goal` and
`reviewed_priors`; a goal list alone does not change the system prompts. Selected
diagnostics groups and the Proton-PottsMPNN optimizer add short instructions for
their evidence to the system prompts.

**A prepared run.** This prints both from the frozen target context of `RUN_DIR`,
with the same functions the controller uses, without starting the run:

```bash
python - "$RUN_DIR" <<'PY'
import hashlib, json, os, sys
from pathlib import Path
run = Path(sys.argv[1])
context = run / "target_context.json"
os.environ.update(
    TREX_TARGET_CONTEXT=str(context),
    TREX_TARGET_CONTEXT_SHA256=hashlib.sha256(context.read_bytes()).hexdigest(),
    TREX_TARGET_CONTEXT_TARGET_ID=json.loads((run / "target_constraint.json").read_text())["target_id"])
from trex.campaign_objective import configured
from trex.target_context import context_for_prompt, direct_prior_view
print(json.dumps({"task_context.goal": configured(),
                  "reviewed_priors.claims": direct_prior_view(context_for_prompt(None))["claims"]}, indent=2))
PY
```

**A running or finished run.** `archive/llm_inputs/` holds the exact messages of
every LLM call, referenced by hash from `archive/llm_call_records.jsonl`
([outputs and analysis](outputs-and-analysis.md)); `trex report` lists the recent decisions
(`--ticks N`, default 5) with the reason each LLM wrote; its `report.json` holds the cited evidence.

## Worked example: CD45 with an affinity goal

Start from a copy of the CD45 example prepared as in the
[first run](first_run.md) (`$STUDY_DIR` with
`CD45.pdb` and `installation.env` filled in, and `runtime_registry.full.json` built).
`$CONFIG` is the campaign file you prepare (`campaign.qwen4.yaml` for Qwen4, `campaign.yaml` for Claude); edit that file.

**1. Write the goal list** next to `$CONFIG`:

```bash
cat > "$STUDY_DIR/goals.json" <<'JSON'
[
  {
    "id": "human_affinity",
    "description": "Improve binding affinity against the specified human target construct"
  }
]
JSON
```

**2. Select the goal variant**: append to `$CONFIG`

```yaml
variant:
  selected: target_goals
  target_goals:
    secondary_goals: goals.json
```

**3. Optionally add a goal-scoped claim** to the `claims` list of
`target.context.json` (the claim shown above under
[claims](#target-context-claims-and-goal_ids)). It is shown in this run and hidden
if you switch back to `selected: su_only`.

**4. Check and prepare.**

```bash
trex campaign profile --config "$CONFIG"
trex prepare --config "$CONFIG" \
  --runtime-registry "$STUDY_DIR/runtime_registry.full.json" \
  --installation-profile "$STUDY_DIR/installation.env" \
  --run-id cd45-goals \
  --require-method bindcraft2 --require-method rfd4_proteina --require-method pxdesign \
  --provider-max-attempts 500 --cpus-per-task 8 --mem-gb 64 \
  --account YOUR_SLURM_ACCOUNT --partition YOUR_GPU_PARTITION --gpu-type h100
```

`trex campaign profile` now reports a different `context_sha256` than the SU-only
example, because the derived context holds the goal. Prepare prints
`"status": "prepared"`, and the study folder gains the derived
`<config name>.target_goals-<hash>.*` files.

**5. Inspect the LLM input** with the snippet above (`RUN_DIR="$STUDY_DIR/runs/cd45-goals"`).
With the optional claim it prints (`source_sha256` depends on the bytes of your
context file):

```json
{
  "task_context.goal": {
    "profile": "su_per_worker_gpu_hour",
    "source_sha256": "52b84f00c301ee15e3bdf1647565f91cb532eea15db35d6577296399ef72713c",
    "primary": "canonical strict unique structures per live worker-wall GPU-hour",
    "denominator": "allocated_worker_gpu_h_total",
    "secondary_goals": [
      {
        "description": "Improve binding affinity against the specified human target construct",
        "id": "human_affinity"
      }
    ],
    "experimental_endpoints": "unmeasured",
    "beyond_threshold_bonus": false,
    "SU_role": "primary computational allocation objective; no biological success claim"
  },
  "reviewed_priors.claims": [
    {
      "id": "cd45_construct",
      "scope": "model_scope",
      "text": "The target is the 88-residue single-chain CD45 benchmark structure (chain A). Residues are numbered 1-88 within this crop; these numbers are crop positions, not UniProt positions."
    },
    {
      "goal_ids": [
        "human_affinity"
      ],
      "id": "affinity_construct",
      "scope": "campaign_configuration",
      "text": "Affinity for the human_affinity goal refers to the 88-residue CD45 crop (chain A) used for design."
    }
  ]
}
```

Preparing the same study with `selected: su_only` (and a new run ID) gives
`"secondary_goals": []` and only the `cd45_construct` claim. The system prompts
are identical in both runs; the objective instruction tells both LLMs that only
`task_context.goal.secondary_goals` defines active secondary priorities.

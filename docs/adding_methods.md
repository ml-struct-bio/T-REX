# Adding a design method

A design method (a generator, a sequence redesign or an advisory refilter) is added
as a **plugin package**: a small adapter that turns T-REX's launch request into the
native tool's command line and reads the tool's outputs back. T-REX keeps
scheduling, the LLM schemas, the archive, GPU accounting and the canonical AF2
evaluation. A plugin never produces strict or SU scores itself: every design it
returns is re-evaluated by the canonical AF2 protocol, and its own scores stay
diagnostics. No controller code or Planner/Supervisor prompt needs to change to
add a method.

This page walks through a complete toy plugin, then lists the full contract. The
plugins under [`plugins/`](../plugins) are working adapters for real methods; the
closest to the toy is [BindCraft2](../plugins/trex-bindcraft2/README.md), a v1
`method.json` plugin that builds its `BackendAdapter` directly (without
`adapter_from_manifest`).

## How T-REX finds a method

A plugin is an installable Python package in your checkout:

```text
plugins/trex-<method>/
  pyproject.toml                     declares the trex.backends entry point
  src/trex_<method>/method.json      role, parameters and bounds, target support
  src/trex_<method>/adapter.py       native hooks; exposes ADAPTER
```

T-REX loads adapters in two ways; use one per family:

| Mode | How | When |
|---|---|---|
| Installed package | `uv pip install --python "$(command -v python)" -e plugins/trex-<method>` registers the entry point `[project.entry-points."trex.backends"] <family> = "trex_<method>.adapter:ADAPTER"` | Default |
| Explicit list | `TREX_DISABLE_ENTRYPOINT_BACKENDS=1` and `TREX_BACKEND_PLUGINS=module:ADAPTER[,module:ADAPTER...]` | Checking one plugin from a source checkout without installing it |

The entry-point value names a `BackendAdapter` or a zero-argument function that
returns one. A family name registered twice, or equal to a built-in family, is an
error. `trex prepare` copies the checkout into `RUN_DIR/source` and loads each
selected plugin from that copy (it sets `TREX_BACKEND_PLUGINS` for the run itself),
so the package must live under `plugins/` and be committed. Native model code,
environments and weights are not part of the package; you install them separately.

Adding a method takes seven steps:

1. `trex-backend init --package` writes the package skeleton and a copy of the
   repository `LICENSE`.
2. Add or point to the native tool.
3. `method.json` declares the role, the parameters the LLMs may set and their bounds.
4. `adapter.py` implements the hooks: check the installation, validate the target,
   build the command, parse the outputs.
5. Plugin tests run the hooks on CPU.
6. Install the package and check that T-REX loads it.
7. Enable the family in `campaign.yaml` and give it an execution contract in the
   runtime registry.

## Worked example: a toy generator

The example wraps `fake_designer.py`, a stand-in for a native design tool: it copies
the target chain and adds a placeholder poly-peptide helix as the binder. It needs
no GPU and its outputs are not designs, so use it only to learn the interface; do
not enable it in a real campaign. Run all commands from the root of your checkout
with the controller environment active.

### 1. Create the skeleton

```bash
trex-backend init --package --family example_generator \
  --executable fake_designer.py --out-dir plugins/trex-example-generator
```

This writes `pyproject.toml` (with the `trex.backends` entry point
`example_generator = "trex_example_generator.adapter:ADAPTER"`), `README.txt`,
`LICENSE`, and `__init__.py`, `method.json` and `adapter.py` under
`src/trex_example_generator/`. The skeleton deliberately fails its checks until
the hooks are implemented. The family name must match `[a-z][a-z0-9_]{1,63}`. The
T-REX test suite requires every package under `plugins/` to carry the repository
`LICENSE`, so the skeleton copies it.

### 2. Add the native tool

A real plugin calls an installed tool. Here the tool is a short script inside the
package.

File `plugins/trex-example-generator/src/trex_example_generator/fake_designer.py`:

```python
"""Stand-in for a native design tool: writes placeholder helices beside the target."""
import argparse
import json
import math
import random
from pathlib import Path

RESIDUES = {"helical": "AELK", "polar": "SEKRQ"}
THREE = {"A": "ALA", "E": "GLU", "L": "LEU", "K": "LYS", "S": "SER", "R": "ARG", "Q": "GLN"}
# Backbone atom: radius (A), phase offset (degrees), height offset (A) on an ideal helix.
BACKBONE = (("N", 1.55, -28, -0.9), ("CA", 2.3, 0, 0.0), ("C", 1.65, 28, 0.9), ("O", 2.4, 35, 1.7))


def atom(serial, name, residue, chain, number, xyz):
    x, y, z = xyz
    return (f"ATOM  {serial:5d}  {name:<3s} {residue:3s} {chain}{number:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {name[0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-pdb", type=Path, required=True)
    parser.add_argument("--target-chain", required=True)
    parser.add_argument("--binder-chain", required=True)
    parser.add_argument("--hotspot", action="append", default=[])
    parser.add_argument("--length", type=int, nargs=2, required=True)
    parser.add_argument("--num-designs", type=int, required=True)
    parser.add_argument("--composition", choices=sorted(RESIDUES), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    target = [line for line in args.target_pdb.read_text().splitlines()
              if line.startswith("ATOM") and line[21] == args.target_chain]
    coords = [[float(line[c:c + 8]) for c in (30, 38, 46)] for line in target]
    anchor = [line for line in target if line[12:16].strip() == "CA"
              and f"{args.target_chain}{int(line[22:26])}" in args.hotspot] or target
    center = [sum(p[i] for p in coords) / len(coords) for i in range(3)]
    site = [sum(float(line[30 + 8 * i:38 + 8 * i]) for line in anchor) / len(anchor) for i in range(3)]
    base = [site[0] + 12.0, site[1], site[2]] if site == center else [
        s + 12.0 * (s - c) / math.dist(site, center) for s, c in zip(site, center)]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(args.num_designs):
        sequence = "".join(rng.choice(RESIDUES[args.composition])
                           for _ in range(rng.randint(*args.length)))
        lines, serial = list(target) + ["TER"], len(target) + 1
        for number, letter in enumerate(sequence, start=1):
            turn = math.radians(100.0 * number)
            for name, radius, phase, rise in BACKBONE:
                xyz = (base[0] + radius * math.cos(turn + math.radians(phase)),
                       base[1] + radius * math.sin(turn + math.radians(phase)),
                       base[2] + 1.5 * number + rise)
                lines.append(atom(serial, name, THREE[letter], args.binder_chain, number, xyz))
                serial += 1
        name = f"design_{index:02d}"
        (args.out / f"{name}.pdb").write_text("\n".join(lines + ["TER", "END"]) + "\n")
        rows.append({"name": name, "pdb": f"{name}.pdb", "sequence": sequence,
                     "fake_score": round(rng.random(), 4)})
    (args.out / "designs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (args.out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
```

### 3. Declare the method in `method.json`

Replace the generated file.

File `plugins/trex-example-generator/src/trex_example_generator/method.json`:

```json
{
  "schema": "trex.backend-manifest.v1",
  "family": "example_generator",
  "role": "generator",
  "runtime_bucket_id": "rb_example_generator_v1",
  "cost_class": "diagnostic",
  "notes": "Toy generator for the plugin guide; writes placeholder helices, not designs.",
  "setup": {"executable": "fake_designer.py"},
  "parameters": {
    "num_designs": {"type": "integer", "min": 1, "max": 8, "default": 2},
    "composition": {"type": "enum", "values": ["helical", "polar"], "default": "helical"}
  },
  "work_budget": {"parameters": ["num_designs"], "cap": 8},
  "execution": {"hard_ceiling_seconds": 600},
  "advisory_scores": {"fake_score": "increase"},
  "target_support": {"min_chains": 1, "max_chains": 1, "conditioning": "structure",
                     "hotspots": "optional", "forbidden_surfaces": false},
  "evidence_kind": "native_diagnostic"
}
```

The skeleton and the example use schema `trex.backend-manifest.v1`, which needs no
receipt and has no `qualification` field, so the method runs in an ordinary
(uncertified) campaign and can be checked on CPU. `trex-backend init --package
--qualified` writes the strict `trex.backend-manifest.v2` instead, which binds every
launch to a GPU qualification receipt ([qualification receipts](#qualification-receipts)).
All fields are described under [`method.json` fields](#methodjson-fields).

### 4. Implement the hooks in `adapter.py`

Replace the generated file.

File `plugins/trex-example-generator/src/trex_example_generator/adapter.py`:

```python
"""T-REX adapter for the toy example_generator method (fake_designer.py)."""
import hashlib
import json
import sys
from pathlib import Path

from trex.backend_extensions import BackendCommand
from trex.backend_manifest import adapter_from_manifest
from trex.schemas import ResultRecord

HERE = Path(__file__).resolve().parent
FAMILY = "example_generator"


def preflight(setup):
    tool = HERE / setup["executable"]
    return tool.is_file(), str(tool) if tool.is_file() else f"{tool} not found"


def validate_target(context, setup):
    chains = {line[21] for line in context.target_pdb.read_text().splitlines()
              if line.startswith("ATOM")}
    if not set(context.target.chain_ids) <= chains:
        raise ValueError(f"target chains {context.target.chain_ids} are not all in the structure")
    for hotspot in context.target.hotspots:
        if hotspot[:1] not in context.target.chain_ids or not hotspot[1:].isdigit():
            raise ValueError(f"unsupported hotspot {hotspot!r}; expected <chain><residue number>")


def build_command(context, setup):
    out = context.output_root / "results"
    settings = context.candidate.config_delta  # validated, with method.json defaults filled in
    seed = context.campaign_seed + int(hashlib.sha256(
        context.candidate.candidate_id.encode()).hexdigest()[:8], 16)
    argv = [sys.executable, str(HERE / setup["executable"]),
            "--target-pdb", str(context.target_pdb),
            "--target-chain", context.target.chain_ids[0],
            "--binder-chain", context.binder_chain,
            "--length", str(context.length_range[0]), str(context.length_range[1]),
            "--num-designs", str(settings["num_designs"]),
            "--composition", str(settings["composition"]),
            "--seed", str(seed), "--out", str(out)]
    for hotspot in context.target.hotspots:
        argv += ["--hotspot", hotspot]
    return BackendCommand(argv=argv, output_dir=out)


def parse_output(directory, context, setup):
    directory = Path(directory)
    if not (directory / "DONE").is_file():
        raise ValueError(f"{directory}: fake_designer has not finished")
    records = []
    for line in (directory / "designs.jsonl").read_text().splitlines():
        row = json.loads(line)
        pdb = directory / row["pdb"]
        if not pdb.is_file():
            raise ValueError(f"missing design structure {pdb}")
        records.append(ResultRecord(
            result_id=f"{context.candidate_id}_{row['name']}",
            parent_ids=list(context.parent_ids),
            target_id=context.target_id,
            method_family=FAMILY,
            metrics={f"{FAMILY}_fake_score": float(row["fake_score"])},
            gpu_h=0.0,  # the host measures worker time
            exit_status="ok",
            artifacts={"pdb_path": str(pdb.resolve())},
            tick_id=context.tick_id,
        ))
    return records


ADAPTER = adapter_from_manifest(
    HERE / "method.json", preflight=preflight, validate_target=validate_target,
    build_command=build_command, parse_output=parse_output,
)
```

What each hook receives and must do:

| Hook | Called | Contract |
|---|---|---|
| `preflight(setup)` | `trex-backend validate`, campaign start | Return `(ok, message)` after checking the installed tool, weights and versions. `setup` is the `setup` object of `method.json` |
| `validate_target(context, setup)` | Before each launch | Return `None`, or raise `ValueError` for chains, sequences or hotspots the tool cannot represent. Never crop or renumber silently |
| `build_command(context, setup)` | Each launch | Write private native inputs under `context.output_root` and return `BackendCommand(argv=..., output_dir=..., cwd=None, env={})`. The command is executed directly (no shell). `context.candidate.config_delta` holds the validated settings with the declared defaults filled in |
| `parse_output(directory, context, setup)` | When the process ends (and periodically if `incremental_parse_interval_seconds` is set) | Return one `ResultRecord` per complete design: a stable unique `result_id`, `parent_ids=list(context.parent_ids)`, `target_id=context.target_id`, the family, metrics prefixed with `<family>_`, and `artifacts["pdb_path"]` (a complex with the target chains and one binder chain). Raise `ValueError` for incomplete or inconsistent outputs |
| `runtime_identity(setup)` | v2 manifests only | Return the verified source, environment, weights and protocol identities |

`context` in the first three hooks is a `BackendLaunchContext`: `candidate`,
`output_root`, `target` (target ID, `chain_ids`, `hotspots`, `forbidden_surfaces`),
`target_pdb`, `length_range` (inclusive binder lengths), `binder_chain`,
`target_chains_csv`, `campaign_seed`, and `parent_pdb`/`parent_result_id` for
parent-bound roles. `context` in `parse_output` is a `ParserContext` with
`target_id`, `candidate_id`, `parent_ids` and `tick_id`.

Never invent a value for a missing metric, and do not name native scores as affinity,
pH selectivity or cross-reactivity. The host identifies the target and binder chains
in each returned structure by sequence; a structure whose target chains do not match
the campaign target is recorded as unresolved.

### 5. Test the hooks on CPU

File `plugins/trex-example-generator/tests/test_example_generator.py`:

```python
"""CPU check of the example_generator hooks: build, run the fake tool, parse."""
import subprocess

from trex.backend_extensions import BackendLaunchContext
from trex.output_parsers import ParserContext
from trex.schemas import ActionCandidate, TargetConstraint
from trex_example_generator.adapter import ADAPTER

TARGET = "\n".join(
    f"ATOM  {n:5d}  CA  ALA A{n:4d}    {3.8 * n:8.3f}   0.000   0.000  1.00  0.00           C"
    for n in range(1, 6)) + "\nEND\n"


def test_build_run_and_parse(tmp_path):
    target = tmp_path / "target.pdb"
    target.write_text(TARGET)
    candidate = ActionCandidate(candidate_id="c1", hypothesis_refs=[], parent_result_id=None,
                                method_family="example_generator", config_delta={"num_designs": 3})
    context = BackendLaunchContext(
        candidate=candidate, output_root=tmp_path / "launch",
        target=TargetConstraint("toy", "protein", chain_ids=["A"], hotspots=["A3"]),
        target_pdb=target, gpu_id="cpu", length_range=(12, 20),
        target_chains_csv="A", binder_chain="B")
    command = ADAPTER.build_command(context)
    subprocess.run(list(command.argv), check=True)
    records = ADAPTER.parse_output(command.output_dir, ParserContext(
        target_id="toy", runtime_bucket_id="rb_example_generator_v1",
        candidate_id="c1", parent_ids=[]))
    assert [r.result_id for r in records] == ["c1_design_00", "c1_design_01", "c1_design_02"]
    assert all(set(r.metrics) == {"example_generator_fake_score"} for r in records)
```

The controller environment that `trex setup` creates (`.venv-serving`) has no pytest
and no pip. Add pytest with uv 0.11.1 on `PATH`,
`uv pip install --python "$(command -v python)" 'pytest>=8.0'`, while no campaign uses
that environment, or run this step in a separate development environment as in
[CONTRIBUTING](../CONTRIBUTING.md#run-the-checks). Then run the test:

```bash
export PYTHONPATH="$PWD:$PWD/plugins/trex-example-generator/src"
TREX_DISABLE_ENTRYPOINT_BACKENDS=1 TREX_BACKEND_PLUGINS= \
  python -m pytest -q plugins/trex-example-generator/tests
unset PYTHONPATH
```

`ADAPTER.build_command` and `ADAPTER.parse_output` are the wrapped hooks the
controller calls: they also apply the declared defaults, reject settings outside
`method.json`, record the launch in `results/trex_method_manifest.json` and check
the parsed records. Registration and this test do not check GPU behaviour or
molecular quality.

### 6. Install and check registration

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-example-generator
trex-backend list | grep example_generator
TREX_DISABLE_ENTRYPOINT_BACKENDS=1 \
TREX_BACKEND_PLUGINS=trex_example_generator.adapter:ADAPTER trex-backend validate
```

Expected output:

```text
example_generator	extension	generator	available	2 parameters
OK	example_generator	/.../plugins/trex-example-generator/src/trex_example_generator/fake_designer.py
Validated 1 backend extension(s).
```

`trex-backend list --json` also shows the parameter bounds and target support.
`trex-backend validate` runs the preflight hook of every loaded plugin and stops at
the first failure, so the explicit list above checks only the new plugin.

The same two variables, without installing, also make `trex-backend list` and
`trex prepare` see the plugin. Do not install packages into an environment that a
running campaign uses.

### 7. Enable it in a campaign

Commit the package: `trex prepare` refuses a checkout with uncommitted changes.

```bash
git add plugins/trex-example-generator
git commit -m "Add example_generator plugin"
```

Start from a copy of the CD45 example as in the
[minimal first run](first_run.md) (`$STUDY_DIR` with
`CD45.pdb`, `installation.env` and `run.archive_root` filled in) and make three
edits.

**`campaign.yaml`**: add the family to `run.enabled_families`
(`structure_refilter` stays, so every design gets the canonical AF2 evaluation):

```yaml
run:
  enabled_families:
    - complexa_beam
    - proteinmpnn_redesign
    - example_generator
    - structure_refilter
```

**`runtime_registry.json`**: add an execution contract under `"methods"`. It sets
what the LLMs may ask of this method in this campaign; each range must lie inside
the bounds of `method.json` (field meanings:
[runtime registry](running.md#runtime-registry)):

```json
"example_generator": {
  "execution_contract": {
    "native_parameters": {
      "num_designs": {"type": "integer", "minimum": 1, "maximum": 8},
      "composition": {"enum": ["helical", "polar"]}
    },
    "output_bound_semantics": {"kind": "qualified_exact_parameter_bound",
                               "parameter": "num_designs", "default": 2},
    "control_support": {"stop": true, "extend_current_process_lease": false,
                        "checkpoint_resume": false, "change_running_sample_count": false},
    "length_domain": {"minimum": 40, "maximum": 80}
  }
}
```

**`methods_runtime`**: a registry that selects any plugin must also name a
`methods_runtime` file with the native runtime entries of the plugins that read one
(see each plugin README). The toy reads none, so the file is empty:

```bash
echo '{"methods": {}}' > "$STUDY_DIR/methods_runtime.json"
sha256sum "$STUDY_DIR/methods_runtime.json"
```

and add at the top level of `runtime_registry.json`, with the absolute path and
the printed hash:

```json
"methods_runtime": {"path": "/absolute/path/to/study/methods_runtime.json",
                    "sha256": "<sha256sum output>"}
```

Then check and prepare as in the [first run](first_run.md), adding `--require-method` so that prepare
fails if the method is not selected:

```bash
trex prepare --config "$STUDY_DIR/campaign.yaml" \
  --runtime-registry "$STUDY_DIR/runtime_registry.json" \
  --installation-profile "$STUDY_DIR/installation.env" \
  --runs-root "$RUNS_ROOT" --run-id cd45-example-generator \
  --require-method example_generator \
  --provider-max-attempts 500 --cpus-per-task 8 --mem-gb 64 \
  --account YOUR_SLURM_ACCOUNT --partition YOUR_GPU_PARTITION --gpu-type h100
```

Prepare prints `"status": "prepared"` with
`"selected": ["complexa_beam", "example_generator", "proteinmpnn_redesign"]`. A
method without a valid contract is listed under `"unavailable"` with the reason.
The prepared run loads the plugin from its frozen copy:
`RUN_DIR/runtime.env` puts `RUN_DIR/source/plugins/trex-example-generator/src` on
`PYTHONPATH` and lists `trex_example_generator.adapter:ADAPTER` in
`TREX_BACKEND_PLUGINS`.

Before a long campaign with a real method, run a short campaign and check that the
command, the parsed records and the canonical AF2 hand-off work
([monitor](running.md#monitor-and-stop)).

### What the LLMs see

For each enabled method the Planner and Supervisor receive an entry under
`task_context.methods` with two parts:

- **Current settings**, from the execution contract: `native_parameters` (the only
  values the LLMs may request), `output_bound_semantics`, `control_support`,
  whether the method needs a parent design, and whether it can run now. The
  Planner proposes jobs by family name and these parameter names, so choose names
  that say what they do.
- **Description**, from the method's card: `role`, `inputs`, `outputs`,
  `mechanism` and `interpretation_limit`, two to four sentences in total. Cards are
  part of T-REX, not of the plugin package: `trex/data/config/methods/<family>.json`
  with a `structural` variant ([bindcraft2.json](../trex/data/config/methods/bindcraft2.json)
  is an example), listed under `families` and `profiles.structural.families` in
  `trex/data/config/methods/index.json`; `python scripts/sync_method_card_views.py`
  then fills in its `card_sha256`. A family without a card, such as
  `example_generator`, is shown with its settings only; the `notes` text of
  `method.json` is not shown.

Native scores reach the LLMs as advisory summaries of the `<family>_` metrics named
in `advisory_scores`, next to the canonical AF2 results of the same designs.

## Reference

### `method.json` fields

| Field | Content |
|---|---|
| `schema` | `trex.backend-manifest.v1`, or `trex.backend-manifest.v2` for a [qualified](#qualification-receipts) plugin. (`trex.native-method.v1` is the `NativeMethod` format, see below) |
| `family` | Family name used in `run.enabled_families`, the registry and the LLM context |
| `role` | `generator` (de novo), `seq_redesign` or `refilter` (both need a parent design; a refilter is advisory only) |
| `runtime_bucket_id`, `cost_class`, `notes` | Labels recorded with the method; `cost_class` and `notes` are not shown to the LLMs |
| `setup` | Your installation settings (paths, versions; never credentials), passed to every hook |
| `parameters` | `{"type": "integer" or "number", "min", "max"}` or `{"type": "enum", "values": [...]}`, each with an optional `default`. These bound everything the LLMs can request. If leaving a setting out means native autotuning, do not declare a default |
| `work_budget` | `{"parameters": [...], "cap": n}`: integer parameters (each with a default) whose product is the work size of one launch, at most `cap`. Actual cost comes from measured worker time |
| `execution` | `hard_ceiling_seconds` (60 s to 7 days, default 7200) and optional `incremental_parse_interval_seconds` (at least 10; set it only if `parse_output` can read partial output) |
| `advisory_scores` | Native score names (without the `<family>_` prefix) and `increase` or `decrease`. When the object is not empty, only these metrics are summarized for the LLMs; when it is empty, every `<family>_` metric is. Completion counts are not quality scores |
| `target_support` | `min_chains`, `max_chains`, `conditioning` (`structure` or `sequence`), `hotspots` (`required`, `optional`, `unsupported` or `not_conditioned`), `forbidden_surfaces` (bool). A target outside this is reported as unavailable, never cropped. Required for v2 |
| `evidence_kind` | `native_diagnostic`, or `independent_evaluation` for a refilter that re-predicts a parent with another model. Required for v2 |
| `requires_exact_binder_length`, `length_range` | For a generator that takes one binder length per launch: `true` and the inclusive native range. The candidate builder then picks one length deterministically from the campaign seed and proposal, inside the campaign search range and this range, and the adapter receives it as `length_range == (L, L)` |
| `qualification` | v2 only: `{"receipt_env": "TREX_<FAMILY>_QUALIFICATION"}` |

The exact length is enforced at dispatch (`trex/length_policy.py`): a launch of such a method without one integer `binder_length` inside the qualified, native and campaign length domains is refused, never clipped. `trex prepare` checks only the receipt's qualified length domain; a receipt without a `binder_length` rule takes that rule from this domain.

### What the host checks

`adapter_from_manifest` wraps the hooks. On each launch it records the requested and
effective settings, the input and source hashes and the manifest in
`trex_method_manifest.json`, and it rejects: a changed `method.json` or hook source
(reload and re-test), settings outside the declared bounds or work cap, an output
directory outside `output_root`, a modified target or parent file, records with a
wrong family, target or lineage, duplicate IDs, non-finite metrics, and metrics named
like the canonical scores (`pLDDT`, `iPAE`, `binder_scRMSD`). Keep outputs and
receipts outside the plugin source tree.

### Qualification receipts

With `trex.backend-manifest.v2` (the `--package --qualified` skeleton), preflight and every
launch require an operator-written receipt named by `TREX_<FAMILY>_QUALIFICATION`:
schema `trex.backend-qualification.v1`, `status: passed`, the exact `family`,
`identity_sha256` of `ADAPTER.qualification_identity()`, `checks` with
`native_execution`, `input_mapping`, `output_identity`, `archive_replay`,
`cost_accounting`, `llm_evidence` and, for non-refilter roles,
`canonical_followup` all `true`, and `evidence_files` mapping absolute paths of
retained artifacts to their SHA256. `ADAPTER.prepare_qualification(context)` builds
a first smoke command without a receipt and does not run it. No command marks the
checks as passed; repeat the qualification after any runtime change. v2 also requires
the `runtime_identity` hook.

### Other skeletons and `NativeMethod`

- `trex-backend init` without options writes one adapter module that builds a
  `BackendAdapter` directly; `--declarative` writes `method.json` plus a hooks
  module. Both are single directories for `TREX_BACKEND_PLUGINS` experiments;
  `trex prepare` only loads packages under `plugins/`.
- `NativeMethod` (`trex.native-method.v1`; used by the ESMFold2, ESMFold2-R,
  GuideFlip, PXDesign, Protenix, RFD4-Proteina and RFdiffusion3 plugins) is a
  ready-made adapter for tools
  run through a worker that writes a completion marker: one count parameter plus
  enum parameters, no forbidden surfaces, a pinned upstream commit, and a native
  runtime entry in `methods_runtime`. For these families
  `trex-methods check FAMILY` runs the preflight and
  `trex-methods prepare ...` writes an inspectable worker command without
  launching it.

### Re-adding a removed built-in method

A method that is no longer built in, such as BindCraft v1, can be added back the
same way: a package under `plugins/` whose adapter wraps the upstream command line,
an entry in `run.enabled_families` and an execution contract. The family name must
not collide with a family that is still built in. The
[BindCraft2 plugin](../plugins/trex-bindcraft2/README.md) is a complete adapter for
the closest related tool.

### Tests

Run the plugin tests together with the T-REX suite from the checkout. The suite
expects the development extras and every package under `plugins/` installed. Use a
separate pip-based development environment, as in
[CONTRIBUTING](../CONTRIBUTING.md#run-the-checks), not `.venv-serving`, which has no pip:

```bash
python3 -m venv .venv-dev && source .venv-dev/bin/activate
python -m pip install -e '.[dev,qwen]'
python -m pip install $(for plugin in plugins/*/; do printf -- '-e %s ' "$plugin"; done)
python -m pytest -q trex/tests plugins/trex-example-generator/tests
```

CPU tests do not establish GPU throughput, model suitability, LLM behaviour or
experimental binding.

# Claude Code CLI operation

Planner and Supervisor run through noninteractive Claude Code (`claude --print`).
The deterministic controller owns evidence, validation, tool execution, worker
admission, feedback and archive state. A bounded repair or re-invocation may
correct malformed role output; it does not invent scientific choices.

## Installation and authentication

1. Install Claude Code 2.1.284 or later using the official instructions:
   https://code.claude.com/docs/en/setup
2. Run `claude auth login`, choose your Claude subscription, and check it with
   `claude auth status`. T-REX calls the CLI with subscription credentials only:
   API-key, Bedrock, Vertex and Foundry routing are not accepted, and the runner
   removes `ANTHROPIC_*` and other provider override variables from the CLI
   environment.
3. In the campaign YAML select `llm.profile: opus5_32k_medium` or
   `sonnet55_32k_medium` and `run.llm_gpu: null`. Set `TREX_CLAUDE_BINARY` in the
   installation profile to the output of `command -v claude`. `trex prepare` resolves
   it on the host that runs prepare and pins the resolved executable (and its version)
   into the run, so that path must be readable from the compute nodes.

A Claude-only controller needs only T-REX's base dependencies; it does not call
vLLM or an API SDK. Subscription availability, model access and provider rate
limits apply.

```yaml
llm:
  profile: opus5_32k_medium
  binary: claude
  max_cost_usd: null   # no monetary cap; a number caps the provider-reported cost
```

Both profiles select medium effort with thinking, a 32,768 output-token ceiling
and a 600 s per-call timeout; Claude Code exposes no temperature. Output tokens are
capped through `CLAUDE_CODE_MAX_OUTPUT_TOKENS`. A numeric `max_cost_usd` is a
ceiling on the cumulative API-equivalent cost the CLI reports, not an invoice;
with a numeric cap, an attempt whose cost cannot be resolved blocks further paid
calls. The cap is frozen when the run is prepared.

The runner rejects a response that reports a different model in `modelUsage` and
records it as an error, because Claude Code can route requests to another model.
Such routing or refusals are not bypassed. See the official
[model configuration](https://code.claude.com/docs/en/model-config).

## Compute nodes

A successful call on a login node does not prove that compute nodes can reach the
Claude service.

- **Credentials.** The CLI login must be readable on the compute nodes (for example
  a shared home directory). Alternatively, create a long-lived token with
  `claude setup-token` and store it with `bash scripts/store_claude_token_file.sh`
  (default `~/.config/trex/claude-oauth-token`, mode 600); then set
  `TREX_CLAUDE_TOKEN_FILE` to that file's path in the installation profile. The
  token value itself is never exported to workers.
- **Which process sees credentials.** Slurm forwards the submitting shell's
  environment to the job by default (`--export=ALL`), so a credential variable set
  there (for example `CLAUDE_CODE_OAUTH_TOKEN` or an `ANTHROPIC_*` key) reaches the
  controller. The controller passes none on: every worker and third-party process
  (native backends, plugins, observations, the local vLLM server) runs with the
  controller's environment minus every `CLAUDE_*`, `ANTHROPIC_*`, `*_TOKEN` and
  `*_KEY` variable (`trex/backends/process_management.py`). The Claude CLI call keeps
  `CLAUDE_CODE_OAUTH_TOKEN` and `CLAUDE_CONFIG_DIR`, drops every other `ANTHROPIC_*`
  and `CLAUDE_*` variable, and re-reads the token file at every call. Prefer the token
  file to an exported token, and keep unrelated secrets out of the submitting shell.
- **Network.** If compute nodes reach the internet only through an environment
  module, set `TREX_CLAUDE_PROXY_MODULE=<module>` in the installation profile;
  `launch.sbatch` loads it before the controller starts. Do not load it on a login
  node.

If authentication fails repeatedly during a run, the controller writes
`llm_auth_stop_*.json` and `planning_fault.json` into the archive and pauses planning:
approved work keeps running and planning is retried with a growing delay (up to 15
minutes) until a call authenticates again.

## Connectivity smoke

`slurm/claude_cli_smoke.slurm` makes real subscription calls for both roles with
a synthetic one-design campaign and runs both role validators; it starts no GPU
work. It does not read the installation profile. From the checkout:

```bash
export TREX_REPO_ROOT="$PWD"
export TREX_CONTROLLER_PYTHON="$PWD/.venv-serving/bin/python"
export TREX_SMOKE_OUT="$PWD/runs/cli_smoke_1"      # a new directory each time
export TREX_SMOKE_MODEL=claude-opus-5 TREX_SMOKE_THINKING=1 TREX_SMOKE_EFFORT=medium
export TREX_SMOKE_CAPTURE_THINKING=1 TREX_SMOKE_MAX_TOKENS=32768 TREX_SMOKE_TIMEOUT=600
# export TREX_CLAUDE_PROXY_MODULE=<module>         # if your compute nodes need it
# export TREX_CLAUDE_BINARY=/absolute/path/to/claude  # if claude is not on their PATH
sbatch --account YOUR_ACCOUNT --partition YOUR_CPU_PARTITION \
  --export=ALL slurm/claude_cli_smoke.slurm
```

It saves raw text, parsed outputs, usage and a summary. To check the LLM calls of
any archive:

```bash
python scripts/llm_health.py /absolute/path/to/archive --min-ok 1 --json
```

Health requires at least one actual call per role (`--min-calls`, default 1) and,
with `--min-ok 1`, every call to parse; skipped and reused decisions are not calls. Valid abstentions and fallback records are reported separately.

## Isolation and records

Every call uses a temporary working directory, a system-prompt file and stdin for
the user prompt. Safe mode, empty tool and MCP lists, disabled skills and hooks,
noninteractive permissions and disabled session persistence prevent the model from
executing tools. A reported tool use, internal multi-turn continuation or model
substitution is recorded as a rejected response. Timeouts kill the whole
subprocess group. After a permanent failure the decision starts no new work;
approved work keeps running and planning is retried. There is no fallback to another
model or to rule-based allocation.

With thinking capture, `provider_usage.thinking_summaries` keeps the summaries the
CLI exposes; redacted blocks are counted without storing their contents. These are
model outputs, not a complete record of the model's computation.

`provider_usage` in `llm_call_records.jsonl` includes the CLI version, binary
path, model IDs, session IDs, attempts, cache tokens and token limits; input-token
totals include uncached, cache-read and cache-creation input. The CLI's USD value
is an API-equivalent estimate. Remote model weights have no local hash, so
provenance records the provider, CLI version and model ID instead. Subscription
identifiers and credentials are not archived. Run provenance uses schema
`trex.run-provenance`.

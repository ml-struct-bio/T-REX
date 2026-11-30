#!/usr/bin/env bash
#SBATCH --job-name=trex-claude-smoke
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
set -euo pipefail
: "${TREX_REPO_ROOT:?set TREX_REPO_ROOT}"
: "${TREX_CONTROLLER_PYTHON:?set TREX_CONTROLLER_PYTHON}"
: "${TREX_SMOKE_OUT:?set TREX_SMOKE_OUT to a new directory}"
cd "${TREX_REPO_ROOT}"
export PYTHONPATH="${TREX_REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export PS1="${PS1:-}"
if [[ -n "${TREX_CLAUDE_PROXY_MODULE:-}" ]]; then
  # The same module prelude as the generated launch.sbatch (trex/campaign_entry.py).
  command -v module >/dev/null 2>&1 || { [[ ! -r /etc/profile.d/modules.sh ]] || source /etc/profile.d/modules.sh; }
  command -v module >/dev/null 2>&1 || { echo "[FATAL] TREX_CLAUDE_PROXY_MODULE is set but the environment-module command is unavailable" >&2; exit 4; }
  module load "${TREX_CLAUDE_PROXY_MODULE}"
fi
SMOKE_ARGS=(--out "${TREX_SMOKE_OUT}")
if [[ -n "${TREX_SMOKE_MODEL:-}" ]]; then SMOKE_ARGS+=(--model "${TREX_SMOKE_MODEL}"); fi
if [[ -n "${TREX_SMOKE_TIMEOUT:-}" ]]; then SMOKE_ARGS+=(--timeout "${TREX_SMOKE_TIMEOUT}"); fi
if [[ -n "${TREX_SMOKE_MAX_TOKENS:-}" ]]; then SMOKE_ARGS+=(--max-tokens "${TREX_SMOKE_MAX_TOKENS}"); fi
if [[ "${TREX_SMOKE_THINKING:-0}" == "1" ]]; then SMOKE_ARGS+=(--thinking); fi
if [[ -n "${TREX_SMOKE_EFFORT:-}" ]]; then SMOKE_ARGS+=(--effort "${TREX_SMOKE_EFFORT}"); fi
if [[ "${TREX_SMOKE_CAPTURE_THINKING:-0}" == "1" ]]; then SMOKE_ARGS+=(--capture-thinking); fi
if [[ -n "${TREX_SMOKE_EVIDENCE_ARCHIVE:-}" ]]; then
  SMOKE_ARGS+=(--evidence-archive "${TREX_SMOKE_EVIDENCE_ARCHIVE}")
fi
"${TREX_CONTROLLER_PYTHON}" scripts/smoke_claude_cli.py "${SMOKE_ARGS[@]}"
"${TREX_CONTROLLER_PYTHON}" scripts/llm_health.py "${TREX_SMOKE_OUT}" --min-ok 1

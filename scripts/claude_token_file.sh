#!/usr/bin/env bash
# Source from a submission wrapper or Slurm batch script. Never print the token.

trex_load_claude_token_file() {
  # Validate the private token file and export its *path* only. The token value
  # is never exported: every Claude CLI call re-reads this file
  # (trex/llm/auth.py load_token_file), so no worker, plugin or served model process
  # inherits the credential through the batch environment.
  # A traced shell would disclose the checks below. Keep tracing disabled.
  set +x
  local token_file="${1:?Claude token file path is required}"
  local owner mode token

  if [[ ! -f "${token_file}" || -L "${token_file}" || ! -r "${token_file}" ]]; then
    echo "[FATAL] Claude token file must be a readable regular file, not a symlink: ${token_file}" >&2
    return 1
  fi
  owner="$(stat -c '%u' -- "${token_file}")" || return 1
  mode="$(stat -c '%a' -- "${token_file}")" || return 1
  if [[ "${owner}" != "$(id -u)" || ! "${mode}" =~ ^[0-7]{3,4}$ ]] || (( (8#${mode} & 077) != 0 )); then
    echo "[FATAL] Claude token file must be owned by the job user and inaccessible to group/others: ${token_file}" >&2
    return 1
  fi

  token="$(< "${token_file}")"
  if [[ -z "${token}" || "${token}" =~ [[:space:]] ]]; then
    echo "[FATAL] Claude token file must contain exactly one nonempty token without whitespace" >&2
    return 1
  fi
  unset token
  export TREX_CLAUDE_TOKEN_FILE="${token_file}"
}

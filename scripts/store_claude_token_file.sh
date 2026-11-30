#!/usr/bin/env bash
# Run interactively on a trusted login node. Never pass the token as an argument.
set +x
set -euo pipefail

if (( $# > 1 )) || { (( $# == 1 )) && [[ "$1" != --replace ]]; }; then
  echo "Usage: bash scripts/store_claude_token_file.sh [--replace]" >&2
  exit 2
fi

token_file="${TREX_CLAUDE_TOKEN_FILE:-${HOME}/.config/trex/claude-oauth-token}"
token_dir="$(dirname -- "${token_file}")"
umask 077
install -d -m 700 -- "${token_dir}"
if [[ ( -e "${token_file}" || -L "${token_file}" ) && "${1:-}" != --replace ]]; then
  echo "[FATAL] Token file already exists; use --replace to rotate it: ${token_file}" >&2
  exit 2
fi
if [[ -L "${token_file}" ]]; then
  echo "[FATAL] Refusing to replace a symlink: ${token_file}" >&2
  exit 2
fi

IFS= read -r -s -p 'Paste Claude setup-token (hidden): ' token </dev/tty
printf '\n' >/dev/tty
if [[ -z "${token}" || "${token}" =~ [[:space:]] ]]; then
  echo "[FATAL] Expected one nonempty token without whitespace" >&2
  exit 2
fi

temporary="$(mktemp "${token_file}.tmp.XXXXXXXX")"
trap 'if [[ -n "${temporary:-}" && -e "${temporary}" ]]; then rm -f -- "${temporary}"; fi' EXIT
printf '%s' "${token}" > "${temporary}"
unset token
chmod 600 -- "${temporary}"
mv -- "${temporary}" "${token_file}"
temporary=''
trap - EXIT
echo "Token stored privately at ${token_file}; token value was not printed."

"""Bounded, tool-free Claude Code calls using Claude subscription authentication.

The controller owns memory, output validation and execution. No API SDK, API
key, local model server or resumed conversation is used. Admin policy applies.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import List, Optional

from .base import LLMClient, LLMResponse
from .auth import ClaudeAuthenticationError, is_authentication_error, load_token_file, redact_credentials

DEFAULT_MODEL = "claude-cli/claude-opus-5"
MIN_CLI_VERSION = (2, 1, 284)
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


def thinking_is_mandatory(model: str) -> bool:
    name = model.removeprefix("claude-cli/")
    return name.startswith(("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-"))


def subscription_environment() -> dict[str, str]:
    """Keep subscription credentials, remove inherited API/provider overrides."""
    keep = {"CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CONFIG_DIR"}
    env = {
        key: value
        for key, value in os.environ.items()
        if key in keep or (key != "MAX_THINKING_TOKENS"
                           and not key.startswith(("ANTHROPIC_", "CLAUDE_", "CLAUDECODE")))
    }
    env.update(
        {
            "DISABLE_AUTOUPDATER": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_MAX_RETRIES": "0",
        }
    )
    load_token_file(env)
    return env


def resolve_binary(binary: str | None = None) -> str:
    found = shutil.which(binary or os.environ.get("TREX_CLAUDE_BINARY", "claude"))
    if not found:
        raise RuntimeError(
            "Claude Code executable missing; install it and run `claude auth login`."
        )
    return str(Path(found).resolve())


@functools.lru_cache(maxsize=8)
def _version(binary: str, mtime_ns: int) -> str:
    env = subscription_environment()
    version = subprocess.run(
        [binary, "--version"],
        capture_output=True,
        text=True,
        timeout=20,
        env=env,
        stdin=subprocess.DEVNULL,
    )
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", version.stdout)
    if (
        version.returncode
        or not match
        or tuple(map(int, match.groups())) < MIN_CLI_VERSION
    ):
        raise RuntimeError(
            "Claude Code >= 2.1.284 is required for the isolated subscription runner."
        )
    return match.group(0)


def _inspect(binary: str, mtime_ns: int) -> dict:
    version = _version(binary, mtime_ns)
    env = subscription_environment()
    auth = subprocess.run(
        [binary, "--safe-mode", "--setting-sources", "", "auth", "status"],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        stdin=subprocess.DEVNULL,
    )
    try:
        status = json.loads(auth.stdout)
    except (ValueError, TypeError) as exc:
        raise ClaudeAuthenticationError(
            "Claude authentication: cannot read status; check token file or subscription login."
        ) from exc
    if (
        auth.returncode
        or not status.get("loggedIn")
        or status.get("authMethod") not in {"claude.ai", "oauth_token"}
        or status.get("apiProvider") != "firstParty"
    ):
        raise ClaudeAuthenticationError(
            "Claude authentication: subscription login is required; API and cloud-provider authentication are disabled."
        )
    if env.get("TREX_CLAUDE_TOKEN_FILE") and status["authMethod"] != "oauth_token":
        raise ClaudeAuthenticationError(
            "Claude authentication: configured token file was not selected by the CLI"
        )
    # Never retain email, organization identifiers, or credentials.
    return {
        "provider": "claude_cli",
        "binary": binary,
        "cli_version": version,
        "credential_source": "token_file" if env.get("TREX_CLAUDE_TOKEN_FILE") else "environment_or_cli_login",
        "auth_method": status["authMethod"],
        "api_provider": status["apiProvider"],
        "subscription_type": status.get("subscriptionType"),
        "tools": [],
        "safe_mode": True,
        "session_persistence": False,
        "temperature": None,
        "temperature_supported": False,
        "auth_billing_profile": "subscription_oauth",
        "API_credit_supported": False,
        "rate_limit_status": "not_exposed_by_auth_status",
        "actual_billed_charge": None,
        "subscription_allowance": None,
        "billing_status": "subscription_usage_not_itemized",
        "tool_config": {"tools": [], "mcp_servers": {}, "hooks_disabled": True,
                        "setting_sources": [], "slash_commands_disabled": True,
                        "permission_mode": "dontAsk", "max_turns": 1},
    }


def cli_metadata(binary: str | None = None) -> dict:
    resolved = resolve_binary(binary)
    return dict(_inspect(resolved, Path(resolved).stat().st_mtime_ns))


class ClaudeCLIError(RuntimeError):
    """Provider failure with auditable attempted-call metadata."""

    def __init__(
        self, message: str, *, usage: dict | None = None, retryable: bool = False
    ):
        super().__init__(message)
        self.usage = usage or {}
        self.retryable = retryable


class ClaudeCLIStopped(ClaudeCLIError):
    """The controller ended the call (``provider_calls.stop_all``): failed, cost unknown, not retried."""


def merge_usage(first: dict | None, second: dict | None) -> dict:
    """Aggregate attempts without adding session IDs or overwriting metadata."""
    result = dict(first or {})
    numeric = {
        "input_tokens",
        "output_tokens",
        "uncached_input_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
        "cost_usd",
        "attempt_count",
        "thinking_blocks",
        "redacted_thinking_blocks",
    }
    for key, value in (second or {}).items():
        if key in numeric:
            # A missing attempt cost makes the total unknown; it is never zero.
            previous = result.get(key, 0)
            result[key] = None if previous is None or value is None else previous + value
        elif key in {"session_ids", "resolved_models", "attempt_errors", "thinking_summaries",
                     "cli_observed_models", "cli_stop_reasons"}:
            result[key] = list(dict.fromkeys([*result.get(key, []), *value]))
        elif key == "attempt_failures":
            result[key] = [*result.get(key, []), *value]
        else:
            result[key] = value
    if "cost_usd" in result:
        result["cost_status"] = "unknown_or_partial" if result["cost_usd"] is None else "reported_API_equivalent_estimate"
        result["API_equivalent_estimate"] = result["cost_usd"]
    return result


class ClaudeCLIClient(LLMClient):
    def __init__(
        self,
        model: str = DEFAULT_MODEL.split("/", 1)[1],
        *,
        timeout: float = 180.0,
        max_retries: int = 1,
        binary: Optional[str] = None,
        enable_thinking: bool = False,
        effort: str | None = None,
        capture_thinking: bool = False,
        **kwargs,
    ):
        super().__init__(model)
        if not model.startswith("claude-") or any(c.isspace() for c in model):
            raise ValueError(
                "Use a full Claude model ID, such as claude-opus-5."
            )
        self.binary = resolve_binary(binary)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        if type(enable_thinking) is not bool or type(capture_thinking) is not bool:
            raise ValueError("enable_thinking and capture_thinking must be booleans")
        if effort is not None and effort not in EFFORT_LEVELS:
            raise ValueError(f"effort must be one of {EFFORT_LEVELS}")
        self.enable_thinking = enable_thinking
        self.thinking_enabled = enable_thinking or thinking_is_mandatory(model)
        self.effort = effort
        self.capture_thinking = capture_thinking
        if (effort is not None or capture_thinking) and not self.thinking_enabled:
            raise ValueError("effort/capture_thinking require thinking to be enabled")
        if not math.isfinite(self.timeout) or self.timeout <= 0 or self.max_retries < 0:
            raise ValueError(
                "timeout must be positive and finite; max_retries must be nonnegative"
            )

    @staticmethod
    def _flatten(messages: List[dict]) -> str:
        if len(messages) == 1 and messages[0].get("role") == "user":
            return str(messages[0].get("content", ""))
        labels = {"user": "User", "assistant": "Assistant", "tool": "Tool result"}
        return (
            "The following is a prior conversation. Respond to the final User turn only.\n\n"
            + "\n\n".join(
                f"{labels.get(m.get('role'), 'User')}: {m.get('content', '')}"
                for m in messages
            )
        )

    def _argv(self, system_file: Path) -> List[str]:
        argv = [
            self.binary,
            "--print",
            "--output-format",
            "stream-json" if self.capture_thinking else "json",
            "--model",
            self.model,
            "--safe-mode",
            "--setting-sources",
            "",
            "--settings",
            json.dumps({"forceLoginMethod": "claudeai", "disableAllHooks": True,
                        "alwaysThinkingEnabled": self.thinking_enabled,
                        "showThinkingSummaries": self.capture_thinking}),
            "--strict-mcp-config",
            "--mcp-config",
            '{"mcpServers":{}}',
            "--tools",
            "",
            "--disallowed-tools",
            "*",
            "--disable-slash-commands",
            "--permission-mode",
            "dontAsk",
            "--no-session-persistence",
            "--max-turns",
            "1",
            "--system-prompt-file",
            str(system_file),
        ]
        if self.capture_thinking:
            argv.extend(["--verbose", "--include-partial-messages"])
        if self.effort is not None:
            argv.extend(["--effort", self.effort])
        return argv

    def _decode_output(self, stdout: str) -> tuple[dict | None, dict]:
        """Keep only CLI-exposed summaries; never retain opaque redacted blocks."""
        if not self.capture_thinking:
            return json.loads(stdout), {}
        result = None
        summaries: list[str] = []
        observed_models: set[str] = set()
        stops: set[str] = set()
        turn_stops: list[str] = []  # one message_delta stop per provider turn, in order
        thinking_blocks = redacted_blocks = 0
        for line in stdout.splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("CLI stream event must be an object")
            if event.get("type") == "result":
                if result is not None:
                    raise ValueError("Multiple CLI result events")
                result = event
            elif event.get("type") == "assistant":
                message = event.get("message") or {}
                if isinstance(message.get("model"), str):
                    observed_models.add(message["model"])
                if isinstance(message.get("stop_reason"), str):
                    stops.add(message["stop_reason"])
                for block in message.get("content", []):
                    if block.get("type") == "thinking":
                        thinking_blocks += 1
                        value = block.get("thinking")
                        if isinstance(value, str) and value.strip():
                            summaries.append(value)
                    elif block.get("type") == "redacted_thinking":
                        redacted_blocks += 1
            elif event.get("type") == "stream_event":
                value = event.get("event") or {}
                if value.get("type") == "message_delta":
                    stop = (value.get("delta") or {}).get("stop_reason")
                    if isinstance(stop, str):
                        stops.add(stop)
                        turn_stops.append(stop)
                    for iteration in (value.get("usage") or {}).get("iterations", []):
                        if isinstance(iteration.get("model"), str):
                            observed_models.add(iteration["model"])
        return result, {"thinking_blocks": thinking_blocks,
                        "redacted_thinking_blocks": redacted_blocks,
                        "thinking_summaries": summaries,
                        "cli_observed_models": sorted(observed_models),
                        "cli_stop_reasons": sorted(stops),
                        "cli_turn_stop_reasons": turn_stops}

    @staticmethod
    def _complete_multi_turn(turns, data: dict, thinking_usage: dict, text) -> bool:
        """A multi-turn CLI result is usable only when every turn's stop was observed,
        no turn (nor the final result) ended at max_tokens, and the final text is exactly one
        complete JSON object. Schema validity is then checked by the role's own validator."""
        turn_stops = thinking_usage.get("cli_turn_stop_reasons")
        if type(turns) is not int or turns < 2 or not isinstance(turn_stops, list) or len(turn_stops) < turns:
            return False
        stops = {*turn_stops, *thinking_usage.get("cli_stop_reasons", []), str(data.get("stop_reason") or "")}
        if "max_tokens" in stops:
            return False
        try:
            return isinstance(json.loads(text.strip()), dict)
        except (ValueError, AttributeError):
            return False

    @staticmethod
    def _run(argv: list[str], prompt: str, cwd: str, env: dict, timeout: float):
        from .provider_calls import registered
        with subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=cwd,
            env=env,
            start_new_session=True,
        ) as proc, registered(proc.pid) as call:
            try:
                stdout, stderr = proc.communicate(prompt, timeout=timeout)
            except BaseException:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.communicate()
                raise
            if call["stopped"]:
                raise ClaudeCLIStopped("Claude call stopped by the controller shutdown; it authorizes nothing")
            return subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)

    def chat(
        self,
        messages: List[dict],
        system: str = "",
        tools: Optional[List[dict]] = None,
        max_tokens: int = 4096,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        if tools:
            raise NotImplementedError("This runner is tool-free; T-REX owns execution.")
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer")
        call_started = time.monotonic()
        metadata = cli_metadata(self.binary)
        env = subscription_environment()
        env.update(
            {
                "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_tokens),
            }
        )
        if not self.thinking_enabled:
            env["MAX_THINKING_TOKENS"] = "0"
        usage = {
            "attempt_count": 0,
            "resolved_model_status": "unknown",
            "attempt_errors": [],
            "attempt_failures": [],
            "execution": {
                **metadata,
                "requested_model": self.model,
                "max_output_tokens": max_tokens,
                "requested_temperature": temperature,
                "thinking_requested": self.enable_thinking,
                "thinking_enabled": self.thinking_enabled,
                "thinking_mandatory": thinking_is_mandatory(self.model),
                "effort_requested": self.effort,
                "capture_thinking": self.capture_thinking,
                "timeout_s": self.timeout,
                "max_retries": self.max_retries,
            },
        }
        prompt = self._flatten(messages)
        with tempfile.TemporaryDirectory(prefix="trex-claude-") as workdir:
            system_file = Path(workdir) / "system.txt"
            system_file.write_text(
                system or "Return only the requested response.", encoding="utf-8"
            )
            argv = self._argv(system_file)
            normalized_argv = ["<system_prompt_file>" if arg == str(system_file) else arg for arg in argv]
            usage["execution"]["resolved_argv"] = normalized_argv
            usage["execution"]["resolved_config_sha256"] = hashlib.sha256(
                json.dumps(normalized_argv, separators=(",", ":")).encode()
            ).hexdigest()
            for attempt in range(self.max_retries + 1):
                # Final status belongs to this attempt; previous failures remain
                # in attempt_failures/attempt_errors and cumulative cost accounting.
                for key in ("failure_kind", "timeout_scope", "rejected_public_text", "stop_reason",
                            "resolved_model", "cli_turn_limit_status"):
                    usage.pop(key, None)
                usage["resolved_model_status"] = "unknown"
                response, data, thinking_usage = None, None, {}
                provider_budget = None
                provider_token = None
                attempt_usage = None
                error = None
                try:
                    from ..execution.deadline import remaining_call_seconds
                    remaining = remaining_call_seconds(self.timeout - (time.monotonic() - call_started))
                    load_token_file(env)
                    if os.environ.get("TREX_PROVIDER_BUDGET_ROOT"):
                        from ..execution.provider_budget import ProviderBudget
                        provider_budget = ProviderBudget(os.environ["TREX_PROVIDER_BUDGET_ROOT"])
                        try:
                            provider_token = provider_budget.reserve(prompt=system + "\n" + prompt, max_output_tokens=max_tokens)
                        except ValueError as exc:
                            raise ClaudeCLIError(str(exc)) from exc
                    attempt_argv = list(argv)
                    if provider_token:
                        allowance = provider_budget.allowance(provider_token)
                        if allowance is not None:
                            # Never increase a smaller bounded-probe allowance.
                            if "--max-budget-usd" in attempt_argv:
                                i = attempt_argv.index("--max-budget-usd") + 1
                                allowance = min(allowance, float(attempt_argv[i]))
                                attempt_argv[i] = str(allowance)
                            else:
                                attempt_argv.extend(["--max-budget-usd", str(allowance)])
                    actual_argv = ["<system_prompt_file>" if arg == str(system_file) else arg
                                   for arg in attempt_argv]
                    usage["execution"]["resolved_argv"] = actual_argv
                    usage["execution"]["resolved_config_sha256"] = hashlib.sha256(
                        json.dumps(actual_argv, separators=(",", ":")).encode()).hexdigest()
                    proc = self._run(attempt_argv, prompt, workdir, env, remaining)
                    try:
                        data, thinking_usage = self._decode_output(proc.stdout)
                        usage = merge_usage(usage, thinking_usage)
                    except (ValueError, TypeError, AttributeError):
                        data = None
                    from .call_outcome import termination_failure
                    failure = termination_failure(
                        data.get("stop_reason") if isinstance(data, dict) else None,
                        thinking_usage.get("cli_stop_reasons", []))
                    if failure is not None:
                        usage["failure_kind"] = failure
                    if isinstance(data, dict):
                        # A malformed token envelope must not erase a valid spend
                        # receipt. Unreported/invalid spend remains unresolved.
                        from ..execution.provider_budget import ProviderBudget
                        reported_cost = data.get("total_cost_usd")
                        if ProviderBudget._valid_cost(reported_cost):
                            attempt_usage = {"cost_usd": reported_cost}
                        try:
                            response = self._parse(data)
                            attempt_usage = response.usage
                        except (
                            ValueError,
                            TypeError,
                            AttributeError,
                            OverflowError,
                        ) as exc:
                            usage["attempt_count"] += 1
                            usage = merge_usage(usage, attempt_usage or {"cost_usd": None})
                            raise ClaudeCLIError(
                                "Malformed Claude CLI usage envelope"
                            ) from exc
                        usage = merge_usage(usage, response.usage)
                    else:
                        data = {}
                        response = None
                        usage = merge_usage(usage, {"cost_usd": None})
                    usage["attempt_count"] += 1
                    if failure is not None:
                        raise ClaudeCLIError("Claude refused the request (including internal CLI generation)"
                                             if failure == "refusal" else
                                             "Truncated Claude output cannot authorize a decision")
                    resolved = sorted(set((response.usage or {}).get("resolved_models", []) if response else [])
                                      | set(thinking_usage.get("cli_observed_models", [])))
                    usage["resolved_models"] = resolved
                    if any(not re.fullmatch(re.escape(self.model) + r"(?:-\d{8})?", name) for name in resolved):
                        usage["resolved_model_status"] = "mismatch" if len(resolved) == 1 else "unknown"
                        if len(resolved) != 1:
                            usage["failure_kind"] = "identity_unverified"  # never a transient provider error
                        detail = "Model substitution" if len(resolved) == 1 else "Resolved model ambiguous"
                        raise ClaudeCLIError(f"{detail}: requested {self.model}, observed {resolved}")
                    if (
                        proc.returncode
                        or response is None
                        or data.get("is_error")
                        or data.get("subtype", "success") != "success"
                    ):
                        detail = str(
                            (data or {}).get("result")
                            or (data or {}).get("errors")
                            or proc.stderr
                            or "invalid CLI JSON envelope"
                        )
                        detail = redact_credentials(detail, env)[:800]
                        retryable = any(
                            word in detail.lower()
                            for word in (
                                "overloaded",
                                "529",
                                "502",
                                "503",
                                "connection",
                                "network",
                                "temporar",
                                "enotfound",
                                "econnreset",
                            )
                        )
                        raise ClaudeCLIError(detail, retryable=retryable)
                    if len(resolved) != 1:
                        usage["resolved_model_status"] = "unknown"
                        usage["failure_kind"] = "identity_unverified"  # never a transient provider error
                        raise ClaudeCLIError("Resolved model unknown or ambiguous; action dispatch is not qualified")
                    usage["resolved_model_status"] = "verified"
                    usage["resolved_model"] = resolved[0]
                    if not isinstance(response.text, str) or not response.text.strip():
                        usage.setdefault("failure_kind", "empty_response")
                        raise ClaudeCLIError("Claude returned no final text")
                    # CLI 2.1.284 can internally continue a token-limited answer
                    # despite --max-turns 1, returning only its final fragment.
                    # Do not stitch prose into JSON or authorize a partial action.
                    # A multi-turn result is kept only when no turn hit
                    # max_tokens and the final text is one complete JSON object.
                    turns = data.get("num_turns")
                    usage["cli_turn_limit_status"] = (
                        "verified" if type(turns) is int and turns == 1
                        else "multi_turn_complete_object"
                        if self._complete_multi_turn(turns, data, thinking_usage, response.text)
                        else "unqualified")
                    if usage["cli_turn_limit_status"] == "unqualified":
                        usage["rejected_public_text"] = response.text
                        usage["failure_kind"] = "cli_turn_contract"
                        raise ClaudeCLIError("CLI response violates the isolated one-turn contract; final result may be a continuation fragment")
                    response.thinking = "\n\n".join(usage.get("thinking_summaries", []))
                    response.usage = usage
                    return response
                except subprocess.TimeoutExpired:
                    usage["attempt_count"] += 1
                    usage = merge_usage(usage, {"cost_usd": None})
                    usage["failure_kind"] = "timeout"
                    usage["timeout_scope"] = "provider_process"
                    error = ClaudeCLIError(
                        f"Claude timed out after {self.timeout}s", retryable=True
                    )
                except TimeoutError as exc:
                    # Planning deadline reached before or during the call budget.
                    usage["failure_kind"] = "timeout"
                    usage["timeout_scope"] = getattr(exc, "reason_code", "call_timeout")
                    error = ClaudeCLIError(f"Claude call deadline: {exc}")
                except OSError as exc:
                    usage["attempt_count"] += 1
                    error = ClaudeCLIError(f"Cannot launch Claude Code: {exc}")
                except ClaudeCLIStopped as exc:
                    usage["attempt_count"] += 1
                    usage = merge_usage(usage, {"cost_usd": None})
                    usage["failure_kind"] = "stopped"
                    error = exc
                except ClaudeCLIError as exc:
                    public_text = response.text if response is not None else (data or {}).get("result")
                    if isinstance(public_text, str):
                        usage["rejected_public_text"] = redact_credentials(public_text, env)
                    error = exc
                except ClaudeAuthenticationError as exc:
                    error = ClaudeCLIError(str(exc))
                    usage["failure_kind"] = "authentication"
                except BaseException as exc:
                    # An interrupted call is unresolved, never a free or completed
                    # attempt. SIGKILL remains recoverable as a reserved receipt.
                    error = exc
                    raise
                finally:
                    if provider_token:
                        provider_budget.finish(provider_token, usage=attempt_usage,
                                               failure=str(error) if error is not None else None)
                usage["attempt_errors"].append(str(error))
                authentication_error = is_authentication_error(str(error))
                if authentication_error:
                    usage["failure_kind"] = "authentication"
                usage["attempt_failures"].append({"attempt": attempt + 1,
                    **{key: usage[key] for key in ("failure_kind", "timeout_scope", "stop_reason",
                        "resolved_model_status", "rejected_public_text") if key in usage}})
                if authentication_error:
                    previous_token = env.get("CLAUDE_CODE_OAUTH_TOKEN")
                    try:
                        load_token_file(env)
                    except ClaudeAuthenticationError as exc:
                        # Retain the completed attempt and its original 401 when
                        # a credential is removed or invalidated during rotation.
                        raise ClaudeCLIError(str(exc), usage=usage) from exc
                    # Retry only a rotated credential within the existing retry
                    # and call-time budget, never repeat an unchanged 401.
                    error.retryable = bool(
                        env.get("TREX_CLAUDE_TOKEN_FILE")
                        and env.get("CLAUDE_CODE_OAUTH_TOKEN") != previous_token
                    )
                    if error.retryable:
                        usage["credential_rotation_retry"] = True
                if not error.retryable or attempt == self.max_retries:
                    raise ClaudeCLIError(
                        str(error), usage=usage, retryable=error.retryable
                    ) from error
                time.sleep(max(0, min(2 ** (attempt + 1), 10, self.timeout - (time.monotonic() - call_started))))
        raise AssertionError("unreachable")

    def _parse(self, data: dict) -> LLMResponse:
        reported = data.get("usage")
        if reported is not None and not isinstance(reported, dict):
            raise ValueError("Malformed CLI usage object")
        usage = reported or {}

        def count(key: str, absent):
            value = usage.get(key)
            if value is None:
                return absent
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"Invalid CLI token count {key}")
            return int(value)

        # Missing counts stay unknown; cache fields are optional zero-valued
        # counters only when the usage object itself was reported.
        uncached = count("input_tokens", None)
        read = count("cache_read_input_tokens", 0 if reported is not None else None)
        write = count("cache_creation_input_tokens", 0 if reported is not None else None)
        output = count("output_tokens", None)
        input_total = (None if uncached is None or read is None or write is None
                       else uncached + read + write)
        models = sorted(set((data.get("modelUsage") or {}).keys()) | {
            row["model"] for row in (reported or {}).get("iterations", [])
            if isinstance(row, dict) and isinstance(row.get("model"), str)})
        # CLI-reported metadata is useful for auditing actual model limits, but
        # is not a serving-tokenizer measurement or pre-call admission receipt.
        capacities = {}
        for name, record in (data.get("modelUsage") or {}).items():
            record = record if isinstance(record, dict) else {}
            capacities[name] = {
                "context_window_tokens": record.get("contextWindow")
                    if type(record.get("contextWindow")) is int and record["contextWindow"] > 0 else None,
                "max_output_tokens": record.get("maxOutputTokens")
                    if type(record.get("maxOutputTokens")) is int and record["maxOutputTokens"] > 0 else None,
                "source": "cli_modelUsage_report",
                "precall_admission_verified": False,
            }
        cost = data.get("total_cost_usd")
        if cost is not None:
            if isinstance(cost, bool) or not math.isfinite(float(cost)) or float(cost) < 0:
                raise ValueError("Invalid reported API equivalent cost")
            cost = float(cost)
        return LLMResponse(
            text=data.get("result") or "",
            tool_calls=[],
            stop_reason=data.get("stop_reason") or data.get("subtype") or "end_turn",
            model=models[0] if len(models) == 1 else "unknown",
            usage={
                "input_tokens": input_total,
                "uncached_input_tokens": uncached,
                "cache_read_input_tokens": read,
                "cache_creation_input_tokens": write,
                "output_tokens": output,
                "stop_reason": data.get("stop_reason"),
                "cli_num_turns": data.get("num_turns"),
                "cost_usd": cost,
                "API_equivalent_estimate": cost,
                "actual_billed_charge": None,
                "subscription_allowance": None,
                "billing_status": "subscription_usage_not_itemized",
                "cost_status": "unknown_or_partial" if cost is None else "reported_API_equivalent_estimate",
                "session_ids": [data["session_id"]] if data.get("session_id") else [],
                "resolved_models": models,
                "model_capacity_report": capacities,
            },
        )

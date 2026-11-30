"""Finite subscription-call authority, independent of worker GPU accounting."""
from __future__ import annotations

import json
import math
import time
import uuid
from pathlib import Path

from ..identity import atomic_json, digest, exclusive_lock


class ProviderAdmissionDenied(ValueError):
    """No provider call was admitted; existing decisions retain their own authority."""

    def __init__(self, message, *, reason):
        super().__init__(message)
        self.reason = reason


class ProviderBudget:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "provider_budget.json"
        self.lock = self.root / "provider_budget.lock"

    def initialize(self, limits):
        expected = {"max_attempts", "max_output_tokens_per_call", "max_prompt_bytes"}
        if (not expected <= set(limits) or set(limits) - expected - {"max_cost_usd"}
                or any(type(limits[k]) is not int or limits[k] <= 0 for k in expected)):
            raise ValueError("Explicit positive provider call/token/prompt limits required")
        if "max_cost_usd" in limits and not self._valid_cost(limits["max_cost_usd"], positive=True):
            raise ValueError("Provider max_cost_usd must be finite and positive")
        with exclusive_lock(self.lock):
            if self.path.exists():
                if json.loads(self.path.read_text())["limits"] != limits:
                    from ..identity import ResumeConfigurationChanged
                    raise ResumeConfigurationChanged("Provider ceilings changed on resume")
            else:
                atomic_json(self.path, {"schema": "trex.provider-budget.v1", "limits": limits, "attempts": {}})

    @staticmethod
    def _valid_cost(value, *, positive=False):
        return (type(value) in (int, float) and math.isfinite(value)
                and (value > 0 if positive else value >= 0))

    @classmethod
    def _cost_state(cls, state):
        cap = state["limits"].get("max_cost_usd")
        costs, unresolved = [], []
        for token, attempt in state["attempts"].items():
            usage = attempt.get("usage")
            value = usage.get("cost_usd") if isinstance(usage, dict) else None
            if attempt["status"] == "reserved" or not cls._valid_cost(value):
                unresolved.append(token)
            else:
                costs.append(value)
        spent = math.fsum(costs)
        return {"max_cost_usd": cap, "reported_cost_usd": spent,
                "unresolved_attempts": unresolved,
                "remaining_cost_usd": None if cap is None else max(0.0, cap - spent),
                "admission_blocked": cap is not None and (bool(unresolved) or spent >= cap)}

    def cost_state(self):
        """Reported API equivalent, not an invoice or a bound on in-flight cost."""
        with exclusive_lock(self.lock):
            return self._cost_state(json.loads(self.path.read_text()))

    def allowance(self, token):
        """The remaining authority frozen atomically when this attempt reserved."""
        with exclusive_lock(self.lock):
            return json.loads(self.path.read_text())["attempts"][token].get("max_cost_usd")

    def reserve(self, *, prompt, max_output_tokens):
        with exclusive_lock(self.lock):
            state = json.loads(self.path.read_text())
            limits = state["limits"]
            cost = self._cost_state(state)
            if cost["admission_blocked"]:
                raise ProviderAdmissionDenied(
                    "Provider monetary admission blocked: ceiling reached or unresolved attempt cost",
                    reason="unresolved_cost" if cost["unresolved_attempts"] else "cost_ceiling")
            if len(state["attempts"]) >= limits["max_attempts"]:
                raise ProviderAdmissionDenied("Frozen provider call/token/prompt ceiling reached",
                                              reason="attempt_limit")
            if (max_output_tokens > limits["max_output_tokens_per_call"]
                    or len(prompt.encode()) > limits["max_prompt_bytes"]):
                raise ValueError("Frozen provider call/token/prompt ceiling reached")
            token = str(uuid.uuid4())
            state["attempts"][token] = {"status": "reserved", "created_at": time.time(),
                "input_sha256": digest(prompt), "prompt_bytes": len(prompt.encode()),
                "max_output_tokens": max_output_tokens, "usage": None}
            if cost["max_cost_usd"] is not None:
                state["attempts"][token]["max_cost_usd"] = cost["remaining_cost_usd"]
            atomic_json(self.path, state)
            return token

    def exhausted(self):
        with exclusive_lock(self.lock):
            state = json.loads(self.path.read_text())
            return (len(state["attempts"]) >= state["limits"]["max_attempts"]
                    or self._cost_state(state)["admission_blocked"])

    def finish(self, token, *, usage, failure=None):
        with exclusive_lock(self.lock):
            state = json.loads(self.path.read_text())
            attempt = state["attempts"][token]
            result = {"usage": usage, "failure": failure, "status": "complete" if failure is None else "incomplete"}
            if attempt["status"] != "reserved":
                if any(attempt[k] != v for k, v in result.items()):
                    raise ValueError("Provider attempt receipt changed")
                return
            attempt.update(result)
            atomic_json(self.path, state)


def reinvocation_allowed(root) -> bool:
    """One informed same-tick re-invocation only while frozen provider authority remains.

    Without a configured provider budget (fixed qualification fixtures) the
    per-call timeout is the only bound; adaptive modes always configure one.
    """
    budget = ProviderBudget(root)
    return not budget.path.exists() or not budget.exhausted()

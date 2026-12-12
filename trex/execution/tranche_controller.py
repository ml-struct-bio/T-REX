"""Sequence-tranche adapter for the existing event-driven controller.

Native rows remain in the archive. Only admitted obligations are projected to
canonical AF2 candidates; this module never asks an LLM or creates a second loop.
"""
from __future__ import annotations

import copy
import json
import os
import re
import socket
import time
import uuid
from dataclasses import replace
from pathlib import Path

from ..af2_observation import file_sha256, verify_observation
from ..identity import (RecordRef, StorageWriteError, archive_uuid, atomic_json, af2_evaluation_key, digest,
                        exclusive_lock, pose_identity, storage_write, transient_failure)
# Defined in the low-level trex.observations.evaluation; re-exported here under the same names.
from ..observations.evaluation import (ADMINISTRATIVE_REASONS, EvaluationFailure, _DETERMINISTIC_TRACEBACK,  # noqa: F401
                                       _PROCESS_FAILURES, classify_evaluation_failure, evaluator_profile)
from ..output_identity import chain_sequences, resolve_output_chains
from ..schemas import ActionCandidate, LaunchDecision, ResultRecord, to_jsonable
from ..campaign_profiles import COMPLEXA_INLINE_SOURCE
from ..candidate_hypotheses import candidate_hypothesis_ids, candidate_hypothesis_refs
from .tranches import TrancheLedger
from .worker_accounting import read_unless_absent
from ..llm.context_blocks import DEFAULT_TOTAL_KB  # one definition of the 100 KB context target
from .production import ADAPTIVE_MODES, PRODUCTION_MODE, validate_activation


DEFAULT_RECENT_WINDOW_H = 1.5


# Optional ``trex.tranche-controller`` keys whose value is an open policy
# decision. Absent keys take the documented fail-closed default; the
# frozen archive config records the explicit value (or its absence) for resume.
# Documented in docs/running.md.
CONFIG_OPTIONS = {
    "evaluator_outage_consecutive_failures": {
        "type": "integer 1..1024", "default": 1, "default_source": "default_fail_closed",
        "meaning": ("Consecutive evaluator-wide L failures (evaluator_infrastructure/io/"
                    "evaluator_identity) before new generation stops until a verified L success"),
        "decision": "open; the production value is an operator choice in the campaign configuration"},
    "proton.release_unused_if_no_eligible_parent_after_gpu_h": {
        "type": "finite number >= 0 (worker GPU-h spent)", "default": None,
        "default_source": "never_released_on_this_ground",
        "meaning": ("Return the unused pH reservation once spent worker GPU-h reaches this value "
                    "and the measured PH-admissible parent count is 0 with no registered plan"),
        "decision": "open; no fixed rule decides when no-eligible-parent becomes final"},
    "proton.release_on_lane_unavailable_after_s": {
        "type": "finite number >= 0 (seconds of continuously observed recoverable lane unavailability)",
        "default": None, "default_source": "never_released_on_this_ground",
        "meaning": ("Return the unused pH reservation once a recoverable lane-level unavailability "
                    "(registry/evidence integrity, receipt/runtime drift, backend) has persisted this long; "
                    "configuration unavailability (no capability, unqualified receipt, plugin not loaded) "
                    "releases immediately; campaign stop and operator release-ph always apply"),
        "decision": "fail closed: absent keeps pH protected through transient failures; "
                    "the production value is an operator choice in the campaign configuration"},
    "proton.release_on_lane_unavailable_max_gap_s": {
        "type": "finite number > 0 (seconds between two sampled unavailable observations)",
        "default": "release_on_lane_unavailable_after_s / 4", "default_source": "derived_fail_closed",
        "meaning": ("Lane reviews are sampled at ticks; a larger gap between two unavailable observations "
                    "leaves continuity unproven, so the unavailability episode restarts (at least ~4 samples per window)"),
        "decision": "operational parameter; the production value may be set in the campaign configuration"},
    "evaluator_canary": {
        "type": "object {min_interval_s: number >= 60, max_per_outage: positive integer or null}",
        "default": {"min_interval_s": "max(600, canonical_evaluation_attempt_cap_s)", "max_per_outage": None},
        "default_source": "shared_campaign_budget",
        "meaning": ("While evaluator_outage_consecutive_failures has degraded the evaluator and no admitted L is "
                    "left to drain, one accounting-only canonical-L canary on the frozen qualification input runs at "
                    "a time; a verified receipt restores health. Retries use the shared campaign budget and "
                    "deadline; an explicit count limit (max_per_outage) is also supported for operator configurations"),
        "decision": "operational parameter (bounded cost, health only from verified evidence); "
                    "the production value may be set in the campaign configuration"},
    "zero_approval_replan_after_s": {
        "type": "finite number > 0", "default": 60, "default_source": "default_bounded",
        "meaning": ("After a planning tick that approved nothing, the next Planner/Supervisor tick waits "
                    "for a state change (worker completion, new result, barrier/health/budget change) or this "
                    "many seconds; workers keep being reaped and approved work dispatched meanwhile"),
        "decision": "operational parameter; the production value may be set in the campaign configuration"},
    "planning_mode": {
        "type": "'async' | 'sync'", "default": "async", "default_source": "default_async_planning",
        "meaning": ("async: a Planner/Supervisor or control-review call runs in a background thread while "
                    "the controller keeps reaping workers and dispatching admitted L and approved launches; "
                    "sync: the call blocks the loop (kept as an ablation). At most one "
                    "LLM decision is in flight either way"),
        "decision": "asynchronous planning with a sync/async switch"},
    "recent_window_h": {
        "type": "finite number > 0 (hours of wall time)", "default": DEFAULT_RECENT_WINDOW_H,
        "default_source": "default_recent_window",
        "meaning": ("'Recent' evidence (new SU, rates, near misses, axis statistics, the state label's "
                    "inputs) covers the results archived in this many hours of wall time; recent rates divide by "
                    "that window's worker-wall GPU-h, the objective's denominator (a fixed 60-record "
                    "window reads the record-GPU-h rate 1.3-2x high)"),
        "decision": ("Default 1.5 h, about a 6 worker-GPU-h route window at four workers, so one "
                     "launch of a slow family (PXDesign ~1 h, BindCraft2 ~1.9 GPU-h) fits the window. On "
                     "six 12 h pMHC runs a 30-minute window showed zero SU while 3 h showed SU in 19% of "
                     "family-ticks (1.5 h: 11%). Refreshed at existing ticks; a target/campaign may "
                     "explicitly override it. Not a planning interval.")},
    "context_budget_kb": {
        "type": "finite number > 0 (KB)", "default": DEFAULT_TOTAL_KB, "default_source": "default_context_budget",
        "meaning": ("Byte budget of the dynamic LLM context blocks L+W+E+A per call (trex.llm.context_blocks; "
                    "the static system/contract block S is measured separately); 60 and 180 are the ablations. "
                    "The whole-request ceiling (provider_limits / trex.llm.context_limits) still applies"),
        "decision": "five-block context, default ~100 KB"},
}
MIN_CANARY_INTERVAL_S = 60.
PLANNING_MODES = ("async", "sync")


def _config_options(config) -> None:
    """Type-check the open policy options; never repair or default silently."""
    from ..qualification.policy import required
    required(config)
    if config.get('lease_overrun_policy') not in {None, 'budget_only', 'operator_acknowledgement'}:
        raise ValueError('Unknown lease_overrun_policy')
    if config.get('evaluation_tail_policy', 'automatic') not in ('automatic', 'supervisor'):
        raise ValueError('Unknown evaluation_tail_policy')
    if config.get('evaluation_reservation') not in {None, 'cap', 'measured'}:
        raise ValueError('Unknown evaluation_reservation')
    from .acceptance_scope import reuses_target_qualification
    reuses_target_qualification(config)
    from .tranches import evaluation_tranche_size
    evaluation_tranche_size(config)
    from ..observations.automatic import AutomaticObservationPolicy
    AutomaticObservationPolicy.parse(config.get('automatic_observation'))
    outage = config.get("evaluator_outage_consecutive_failures")
    if outage is not None and (type(outage) is not int or not 1 <= outage <= 1024):
        raise ValueError("evaluator_outage_consecutive_failures must be an integer in 1..1024 (absent = 1, fail closed)")
    proton = config.get("proton") or {}
    from ..proton.geometry_admission import selected_policy
    selected_policy(config)
    from ..observations.geometry import review_required
    review_required(config)
    for key in ("release_unused_if_no_eligible_parent_after_gpu_h", "release_on_lane_unavailable_after_s"):
        value = proton.get(key)
        if value is not None and (type(value) not in (int, float) or not value >= 0 or value == float("inf")):
            raise ValueError(f"proton.{key} must be a finite number >= 0 or absent")
    gap = proton.get("release_on_lane_unavailable_max_gap_s")
    if gap is not None and (type(gap) not in (int, float) or not gap > 0 or gap == float("inf")):
        raise ValueError("proton.release_on_lane_unavailable_max_gap_s must be a finite number > 0 or absent")
    if "stage_b_preparation" in proton:
        from ..proton.preparation import STAGE_B_MODES
        if proton["stage_b_preparation"] not in STAGE_B_MODES:
            raise ValueError(f"proton.stage_b_preparation must be one of {STAGE_B_MODES} or absent")
    canary = config.get("evaluator_canary")
    if canary is not None:
        if not isinstance(canary, dict) or set(canary) - {"min_interval_s", "max_per_outage"}:
            raise ValueError("evaluator_canary accepts only min_interval_s and max_per_outage")
        interval, count = canary.get("min_interval_s"), canary.get("max_per_outage")
        if interval is not None and (type(interval) not in (int, float) or not MIN_CANARY_INTERVAL_S <= interval < float("inf")):
            raise ValueError(f"evaluator_canary.min_interval_s must be a finite number >= {MIN_CANARY_INTERVAL_S:g}")
        if count is not None and (type(count) is not int or count < 1):
            raise ValueError("evaluator_canary.max_per_outage must be a positive integer or null")
    replan = config.get("zero_approval_replan_after_s")
    if replan is not None and (type(replan) not in (int, float) or not 0 < replan < float("inf")):
        raise ValueError("zero_approval_replan_after_s must be a finite number > 0")
    planning_mode(config)
    recent_window_h(config)
    context_budget_kb(config)
    from ..execution_example_config import execution_example_counts
    execution_example_counts(config.get("execution_example_counts"))


def context_budget_kb(config) -> float:
    """KB budget of the dynamic context blocks (default ``context_blocks.DEFAULT_TOTAL_KB``, 100)."""
    value = config.get("context_budget_kb", DEFAULT_TOTAL_KB)
    if type(value) not in (int, float) or not 0 < value < float("inf"):
        raise ValueError("context_budget_kb must be a finite number > 0 or absent")
    return value


def recent_window_h(config) -> float:
    """Common wall-time observation window; explicit values override the 1.5 h default."""
    value = config.get("recent_window_h", DEFAULT_RECENT_WINDOW_H)
    if type(value) not in (int, float) or not 0 < value < float("inf"):
        raise ValueError("recent_window_h must be a finite number > 0 or absent")
    return float(value)


def planning_mode(config) -> str:
    """'async' (default) or 'sync' LLM decisions in the tranche loop."""
    mode = config.get("planning_mode", "async")
    if mode not in PLANNING_MODES:
        raise ValueError(f"planning_mode must be one of {PLANNING_MODES} or absent")
    return mode


def canary_policy(config) -> dict:
    canary = config.get("evaluator_canary") or {}
    return {"min_interval_s": float(canary.get("min_interval_s", max(600., float(config["canonical_evaluation_attempt_cap_s"])))),
            "max_per_outage": canary.get("max_per_outage"),
            "source": "config" if config.get("evaluator_canary") else "shared_campaign_budget"}


def replan_after_s(config) -> float:
    return float(config.get("zero_approval_replan_after_s", 60.))


OBSERVATION_PREFIX = "tranche_obs_"
CANARY_PREFIX = "tranche_canary_"


def active(archive):
    return getattr(archive, "_sequence_tranche_controller", None) if archive is not None else None


def recorded_process_absence(process) -> str | None:
    """Why a recorded worker identity is proven gone, or None (alive or not provable here).

    The basis scripts/tranche_operator.py uses for fencing, without remote evidence: a
    process recorded on another node, or an attempt without an acknowledged process,
    stays for the operator. Workers start their own session, so a surviving process
    group (pgid = pid) also counts as alive."""
    if not process or process.get("node") != socket.gethostname():
        return None
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        boot = None
    if boot is not None and process.get("boot_id") not in (None, boot):
        return "node_rebooted_since_launch"
    try:
        pid = int(process["pid"])
    except (KeyError, TypeError, ValueError):
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] != "Z" and int(fields[19]) == process.get("start_ticks"):
            return None
    except (OSError, IndexError, ValueError):
        pass
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return "same_node_process_and_group_absent"
    except OSError:
        return None
    return None


def requested():
    return os.environ.get("TREX_EVALUATION_POLICY", "legacy") == "sequence_evaluation_batches"


class StaleEvaluationCandidate(ValueError):
    """A materialized L candidate no longer matches its obligation/attempt (drop it, never fail the L)."""


def failure_signature(slot, exc) -> str | None:
    """Normalized deterministic traceback line of a failed L worker (or None).

    Numbers, hex addresses and paths are masked so the same evaluator-wide
    error on different inputs yields one signature."""
    if not isinstance(exc, EvaluationFailure) or exc.failure_class != "missing_receipt":
        return None
    try:
        from .failure_evidence import classify_worker_failure
        code = getattr(getattr(slot, "proc", None), "returncode", None)
        bins, _ = classify_worker_failure(slot, return_code=code if code is not None else -1)
    except Exception:  # noqa: BLE001 - evidence only
        return None
    match = _DETERMINISTIC_TRACEBACK.search(bins.get("failure_excerpt", "") or "")
    if not match:
        return None
    line = (bins["failure_excerpt"][match.start():].splitlines() or [""])[0]
    line = re.sub(r"(?:/[^\s:'\"]+)+", "<path>", line)
    line = re.sub(r"0x[0-9a-fA-F]+|\d+(?:\.\d+)?", "#", line)
    return line[:300]


def _contiguous(part, whole) -> bool:
    """Residue-name tuples: is ``part`` a contiguous run within ``whole``?"""
    return f"|{'|'.join(part)}|" in f"|{'|'.join(whole)}|"


def _one_letter_chain_sequences(residue_mapping) -> dict:
    """``{chain: one-letter sequence}`` from a frozen target's residue mapping."""
    from Bio.SeqUtils import seq1
    chains: dict = {}
    for entry in residue_mapping or []:
        chain, _, _, resname = entry["pdb"]
        chains.setdefault(chain, []).append(seq1(resname, undef_code="X"))
    return {chain: "".join(letters) for chain, letters in chains.items()}


# The target-copy predicate lives with the native boundary; re-exported here for
# existing callers.
from ..native.target_copy import TARGET_COPY_MIN_LENGTH, target_copy_chain  # noqa: E402,F401


def final_mismatch_label(path, target_pdb, target_chains, exc) -> str:
    """Name truncated/rescoped versus residue-changed target copies explicitly."""
    if "Native sequence differs" in str(exc):
        return "binder_sequence_mismatch"
    # The binder itself reproduces the target. The checks below ask whether the
    # output's TARGET chains match the frozen target; none of them asks this.
    if "binder reproduces target chain" in str(exc):
        return "binder_is_target_copy"
    try:
        reference = chain_sequences(target_pdb)
        output = chain_sequences(path)
    except Exception:  # noqa: BLE001 - unreadable structures keep the generic label
        return "invalid_final"
    expected = [reference[c] for c in target_chains if c in reference]
    if len(output) - 1 < len(expected):
        return "target_scope_mismatch"
    for binder in output:
        rest = [seq for chain, seq in output.items() if chain != binder]
        if len(rest) != len(expected):
            continue
        if sorted(map(len, rest)) == sorted(map(len, expected)) and sorted(rest) != sorted(expected):
            return "target_sequence_mismatch"
        if all(any(_contiguous(a, b) or _contiguous(b, a) for b in expected) for a in rest) and sorted(rest) != sorted(expected):
            return "target_scope_mismatch"
    return "target_scope_mismatch" if len(output) - 1 != len(expected) else "invalid_final"


class TrancheController:
    def __init__(self, archive, *, target, target_pdb: Path, config: dict):
        self.archive, self.target, self.target_pdb = archive, target, Path(target_pdb)
        self.archive.bind_target(target.target_id)
        config = dict(config)
        policy_source = archive.root / "tranche_controller_config.json"
        from ..evaluation_policy import resolve
        if policy_source.is_file():
            saved = json.loads(policy_source.read_text())
            if "resolved_evaluation_policy" not in saved or "observation_profile" not in saved:
                raise ValueError("Frozen controller config lacks its current evaluation policy binding")
            config.setdefault("resolved_evaluation_policy", saved["resolved_evaluation_policy"])
            config.setdefault("observation_profile", saved["observation_profile"])
            from ..backends.af2 import SEED_CONFIG_KEY
            if SEED_CONFIG_KEY in saved:
                config.setdefault(SEED_CONFIG_KEY, saved[SEED_CONFIG_KEY])
        else:
            config.setdefault("observation_profile", "canonical_af2_target_aligned")
            if "resolved_evaluation_policy" not in config:
                config["resolved_evaluation_policy"] = resolve(config["observation_profile"]).document()
        self.config = config
        if config.get("schema") != "trex.tranche-controller":
            raise ValueError("Missing current tranche controller config")
        _config_options(config)
        from ..observations.automatic import validate_binding
        validate_binding(config.get('automatic_observation'), (config.get('campaign') or {}).get('observation_protocols', {}))
        if config.get("mode") not in {"fixed_qualification", *ADAPTIVE_MODES}:
            raise ValueError("Unknown sequence-tranche execution mode")
        if config["mode"] == "adaptive_qualification" and config.get("explicit_adaptive_qualification") is not True:
            # Qualification-only capabilities never execute from an ordinary campaign config.
            raise ValueError("adaptive_qualification requires the explicit qualification flag")
        self.adaptive = config["mode"] in ADAPTIVE_MODES
        if config["mode"] == PRODUCTION_MODE:
            validate_activation(config)
            if config.get("target_constraint_sha256") != digest(to_jsonable(target)):
                raise ValueError("Production target constraint/hotspots differ from activation")
        if self.adaptive:
            from ..campaign_profiles import goal_profile
            goal_profile()  # profile validation: raises on an unsupported or unknown value
            if not config.get("campaign"):
                raise ValueError("Adaptive execution requires frozen campaign context/capabilities")
        from ..af2_protocol import selected_observation_profile
        from ..campaign_profiles import (CANONICAL_OBSERVATION_PROFILES, STRUCTURAL_PROFILES, goal_profile,
                                         observation_for_goal)
        self.observation_profile = config.get("observation_profile", "canonical_af2_target_aligned")
        if self.observation_profile not in CANONICAL_OBSERVATION_PROFILES:
            raise ValueError("Unknown controller observation profile")
        from ..evaluation_policy import validate_binding, is_default
        self.evaluation_policy = validate_binding(config, self.observation_profile)
        from ..backends.af2 import frozen_campaign_seed
        # The frozen campaign seed of the per-candidate canonical L seed rule (None: seed 0).
        self.campaign_seed = frozen_campaign_seed(config)
        if self.observation_profile in STRUCTURAL_PROFILES:
            if selected_observation_profile() != self.observation_profile:
                raise ValueError("Observation profile environment/config mismatch")
            if self.adaptive and observation_for_goal(goal_profile()) != self.observation_profile:
                raise ValueError("Campaign/observation profile mismatch")
        if config.get("proton"):
            # A pH lane must bind the frozen solver profile of its own
            # campaign direction (target-frame: the implicit profile).
            from ..proton.profiles import require_controller_profile
            require_controller_profile(self.observation_profile, config["proton"])
        self.target_profile = config["target_profile"]
        if self.target_profile["structure_sha256"] != file_sha256(self.target_pdb):
            raise ValueError("Frozen target structure differs from configured target")
        if self.target_profile["target_id"] != target.target_id:
            raise ValueError("Target ID mismatch")
        if self.target_profile["target_chains"] != target.chain_ids:
            raise ValueError("Target chain profile mismatch")
        sequences = chain_sequences(self.target_pdb)
        selected = {c: list(sequences[c]) for c in target.chain_ids}
        if self.target_profile["sequence_sha256"] != digest(selected):
            raise ValueError("Frozen target sequence hash mismatch")
        if self.target_profile["mapping_sha256"] != digest(self.target_profile["residue_mapping"]):
            raise ValueError("Frozen target residue mapping hash mismatch")
        # One-letter sequences of the frozen target, for the target-copy guard in
        # `_row`. Derived from `residue_mapping`, which the two checks around this line
        # bind to `mapping_sha256` and to the exact PDB residue order, so the guard is
        # measured against the hash-validated target and not a re-read of the file.
        self.target_chain_sequences = _one_letter_chain_sequences(
            self.target_profile["residue_mapping"])
        from Bio.PDB import PDBParser
        model = PDBParser(QUIET=True).get_structure("target", str(self.target_pdb))[0]
        actual_map = [[c, r.id[1], r.id[2].strip(), r.resname] for c in target.chain_ids
                      for r in model[c] if r.id[0] == " " and "CA" in r]
        if [m["pdb"] for m in self.target_profile["residue_mapping"]] != actual_map:
            raise ValueError("Target mapping does not cover exact PDB residue order")
        self.evaluator = config["evaluator_profile"]
        self.optional_lanes = {}
        if config["mode"] == PRODUCTION_MODE:
            from . import campaign_runtime
            from ..methods.spec import method_lane
            caps = campaign_runtime.capabilities(self)
            # The same lane policy as production activation and the
            # resolver (MethodSpec.lane): core methods must be executable; optional-lane
            # drift never blocks core start/resume.
            core = {f: c for f, c in caps.items() if method_lane(f) == "core"}
            # A fresh start stays strict (every core method must be executable); a
            # resume (restart) of an existing campaign ledger needs at least one
            # executable core method: a drifted family stays non-executable with its typed
            # reason and is re-verified every tick.
            resuming = TrancheLedger(archive.root).path.exists()
            if not core or not (any if resuming else all)(c["executable"] for c in core.values()):
                raise ValueError("Production configured a non-executable core method")
            for family, cap in sorted(core.items()):
                if not cap["executable"]:
                    print(f"[core_method] {family} unavailable at controller resume: "
                          f"{cap.get('unavailable_reason')}; other core methods continue", flush=True)
            self.optional_lanes = {f: {"executable": bool(c.get("executable")),
                                       "availability": c.get("availability"),
                                       "unavailable_reason": c.get("unavailable_reason"),
                                       "unavailable_class": c.get("unavailable_class")}
                                   for f, c in caps.items() if method_lane(f) == "optional"}
            for family, lane in self.optional_lanes.items():
                if not lane["executable"]:
                    print(f"[optional_lane] {family} unavailable at controller start: "
                          f"{lane['unavailable_reason']}; core campaign continues", flush=True)
        self.ledger = TrancheLedger(archive.root)
        fresh_campaign = not self.ledger.path.exists()
        if fresh_campaign and config.get("proton") and config["mode"] == PRODUCTION_MODE:
            # Preflight: a pH lane whose configuration can never execute in this
            # mode (no capability, receipt status not allowed, a receipt not bound
            # to its solver profile) would otherwise return the reservation
            # irreversibly at the first tick. Refuse the fresh start before any ledger
            # file exists, so a retry with the same configuration is refused again.
            from .campaign_runtime import PROTON_FAMILY
            lane = self.optional_lanes.get(PROTON_FAMILY)
            entry = (config.get("campaign") or {}).get("capabilities", {}).get(PROTON_FAMILY)
            if entry is None or (lane is not None and lane.get("unavailable_class") == "configuration"):
                raise ValueError("Production pH lane is configured (proton.limits) but its capability can never "
                                 "execute in this mode: " + (lane or {}).get("unavailable_reason", "no capability entry")
                                 + "; fix the configuration or remove the pH lane before starting")
        if config.get("proton"):
            # Validate the blinding/calibration policy before any ledger write.
            from ..proton.blinding import policy as tau_blinding_policy
            tau_blinding_policy(config, self.observation_profile)
        from .tranches import evaluation_tranche_size
        self.ledger.initialize(total_gpu_h=config["total_gpu_h"],
            lease_overrun_policy=config.get('lease_overrun_policy'),
            evaluation_reservation=config.get('evaluation_reservation'),
            evaluation_tail_policy=config.get('evaluation_tail_policy', 'automatic'),
            evaluation_tranche_size=evaluation_tranche_size(config),
            L_cap_gpu_h=config["canonical_evaluation_attempt_cap_s"] / 3600,
            target_profile_sha256=digest(self.target_profile), evaluator_profile_sha256=digest(self.evaluator),
            evaluation_policy_sha256=(None if is_default(self.evaluation_policy)
                                      else self.evaluation_policy.document()['sha256']))
        if config.get("proton"):
            self.ledger.configure_ph(config["proton"]["limits"], L_cpu_threads=config["proton"]["L_cpu_threads"])
            # Freeze the blinding/calibration policy; new campaigns default to off.
            from ..proton.blinding import configure as configure_tau_blinding
            configure_tau_blinding(self.ledger, config, self.observation_profile)
        outage = config.get("evaluator_outage_consecutive_failures")
        # An unspecified threshold fails closed (the first evaluator-wide failure blocks new generation).
        self.ledger.configure_evaluator_outage(consecutive_failures=1 if outage is None else outage,
                                               source="default_fail_closed" if outage is None else "config")
        self.qualification_canary_input = None
        self.origin = archive_uuid(archive.root)
        frozen = archive.root / "tranche_controller_config.json"
        with exclusive_lock(archive.root / "tranche_controller_config.lock"):
            if frozen.exists() and json.loads(frozen.read_text()) != config:
                from ..identity import ResumeConfigurationChanged
                raise ResumeConfigurationChanged("Tranche controller config changed on resume")  # deterministic start failure
            if not frozen.exists():
                atomic_json(frozen, config)
        archive._sequence_tranche_controller = self
        if self.adaptive:
            from .provider_budget import ProviderBudget
            ProviderBudget(archive.root).initialize(config["campaign"]["provider_limits"])
            os.environ["TREX_PROVIDER_BUDGET_ROOT"] = str(archive.root)

    def qualify_evaluator(self, report_path: Path | None):
        from ..qualification.policy import required
        if not required(self.config):
            source = self.config.get("evaluator_canary_input")
            if source is not None:
                frozen = dict(source)
                for path_key, hash_key in (("path", "file_sha256"), ("reference_path", "reference_sha256")):
                    path = self._freeze(Path(source[path_key]))
                    if file_sha256(path) != source[hash_key]:
                        raise ValueError("Configured canary input/reference changed")
                    frozen[path_key] = str(path)
                self.qualification_canary_input = frozen
            self.ledger.initialize_unverified_evaluator(profile_sha256=digest(self.evaluator))
            return
        report = json.loads(report_path.read_text())
        verify_observation(report, report_path.parent)
        from ..evaluation_policy import is_default
        if is_default(self.evaluation_policy):
            self._verify_evaluator(report)
        else:
            self._verify_evaluator(report, qualification=True)
        receipt = file_sha256(report_path)
        # The qualification input is the frozen canary input for a later runtime outage.
        try:
            source = self._freeze(Path(report["input_pdb"]))
            reference = self._freeze(Path(report["metric_audit"]["metric_reference_pdb"]))
            if file_sha256(source) != report["execution_input"]["input_sha256"]:
                raise ValueError("qualification input changed since its report")
            self.qualification_canary_input = {
                "path": str(source), "file_sha256": file_sha256(source), "reference_path": str(reference),
                "reference_sha256": file_sha256(reference), "qualification_receipt_sha256": receipt}
            from .acceptance_scope import reuses_target_qualification
            if reuses_target_qualification(self.config):
                # A software-health canary may belong to a previously tested target.
                # Use its verified INPUT partition, never prediction chain labels
                # or the current campaign target. It cannot earn L/strict/SU.
                self.qualification_canary_input["chain_map"] = {
                    "target_chains": report["target_chain"].split(","),
                    "binder_chain": report["binder_chain"]}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.qualification_canary_input = None
            print(f"[evaluator_canary] qualification input unavailable for canaries: {exc}", flush=True)
        self.ledger.qualify_evaluator(receipt_sha256=receipt, healthy=True)

    def canonical_seed(self, obligation_id):
        """AF2 seed of this obligation's canonical L (0 under the seed-zero rule)."""
        if getattr(self, "campaign_seed", None) is None:
            return 0
        from ..backends.af2 import canonical_l_seed
        return canonical_l_seed(obligation_id, self.campaign_seed)

    def canonical_model(self, obligation_id):
        """AF2-Multimer model of this obligation's canonical L (model_1 outside the drawing rule)."""
        from ..af2_models import CANDIDATE_HASH_MODEL_RULE, DEFAULT_MODEL, model_rule
        if (getattr(self, "campaign_seed", None) is None
                or model_rule(getattr(self, "observation_profile", None)) != CANDIDATE_HASH_MODEL_RULE):
            return DEFAULT_MODEL
        from ..backends.af2 import canonical_l_model
        return canonical_l_model(obligation_id, self.campaign_seed)

    def l_model(self, obligation_id, state=None):
        """AF2-Multimer model of this obligation's canonical L.

        Its own draw (``canonical_model``), except the L of a Proton paired arm: it uses the model
        of its parent's canonical L, so a paired comparison holds the model fixed (a parent without
        a campaign obligation, an imported one, was measured on model_1).
        """
        from ..af2_models import CANDIDATE_HASH_MODEL_RULE, DEFAULT_MODEL, model_rule
        if (getattr(self, "campaign_seed", None) is None
                or model_rule(getattr(self, "observation_profile", None)) != CANDIDATE_HASH_MODEL_RULE):
            return DEFAULT_MODEL
        from ..proton.tau_calibration import _parent_obligations
        state = state if state is not None else self.ledger._read_view()
        parents, seen, oid = None, set(), obligation_id
        while True:
            obligation = state["obligations"].get(oid) or {}
            batch = state["batches"].get(obligation.get("batch_id")) or {}
            if batch.get("admission_mode") != "paired_block":
                return self.canonical_model(oid)
            if parents is None:
                parents = _parent_obligations(state)
            seen.add(oid)
            oid = parents.get((batch.get("paired_contract") or {}).get("origin_parent_key"))
            if oid is None:
                return DEFAULT_MODEL
            if oid in seen:
                raise ValueError("Proton parent lineage of a canonical L is cyclic")

    def l_report_expectation(self, obligation_id, state=None) -> dict:
        """``_verify_evaluator`` keywords of this obligation's canonical L report (seed and model);
        empty under the seed-zero rule (seed 0, model_1)."""
        if getattr(self, "campaign_seed", None) is None:
            return {}
        return {"expected_seed": self.canonical_seed(obligation_id),
                "expected_model": self.l_model(obligation_id, state)}

    def _verify_evaluator(self, report, *, qualification=False, expected_seed=0,
                          expected_model="model_1_multimer_v3"):
        from ..af2_protocol import refilter_protocol
        expected = refilter_protocol("af2_refold", model_names=[expected_model],
                                     num_recycles=3, use_initial_guess=True)
        if report.get("scoring_protocol") != expected:
            raise ValueError("Canonical L cannot use an advisory prediction protocol")
        # Paths in upstream provenance are locators. Compare content, not mount.
        actual = evaluator_profile(report)
        if actual != self.evaluator:
            raise ValueError("Observed evaluator differs from frozen evaluator profile")
        if not qualification and getattr(self, 'evaluation_policy', None) is not None:
            from ..evaluation_policy import from_document
            if report.get('resolved_evaluation_policy') is None:
                raise ValueError('Canonical report lacks its current evaluation policy binding')
            measured = from_document(report['resolved_evaluation_policy'])
            if measured != self.evaluation_policy:
                raise ValueError('Observation strict policy differs from the frozen campaign')
        if (report["execution_input"]["seed"] != expected_seed
                or report.get("observation_profile") != getattr(self, "observation_profile", "canonical_af2_target_aligned")):
            raise ValueError("Not a canonical observation with its frozen seed")

    def inline_evaluated_launch(self, candidate) -> bool:
        """A Complexa launch under the inline profile: judged by its own AF2 check (settings pinned at launch)."""
        from ..campaign_profiles import complexa_inline_profile
        return complexa_inline_profile(self.observation_profile) and candidate.method_family.startswith("complexa_")

    def reserve_candidates(self, candidates: list[ActionCandidate], *, request_id: str):
        launches = []
        for candidate in candidates:
            if candidate.method_family == "structure_refilter":
                raise ValueError("Canonical evaluations must originate from admitted obligations")
            lease = candidate.config_delta.get("resource_lease")
            if not isinstance(lease, dict):
                raise ValueError("Every generation action needs an explicit resource lease")
            launches.append({"candidate_id": candidate.candidate_id,
                             "native_cap_gpu_h": lease["max_worker_gpu_h"],
                             "lease_expires_at": lease["lease_expires_at"],
                             **({"native_max_outputs": lease["verified_max_outputs"]}
                                if "verified_max_outputs" in lease else {}),
                             **({"evaluation_source": COMPLEXA_INLINE_SOURCE}
                                if self.inline_evaluated_launch(candidate) else {})})
            if candidate.method_family == "proton_pottsmpnn_redesign":
                from ..proton.registry import execution_contract
                from ..proton.contracts import request_arms
                authority = execution_contract(self, candidate)
                if candidate.intent_contract.get('proton_execution') != authority:
                    raise ValueError('Proton execution identity changed since planning')
                launches[-1].update(native_cpu_threads=authority['request']['cpu_threads'],
                                    native_max_outputs=len(request_arms(authority['request'])))
        result = self.ledger.reserve_wave(request_id=request_id, launches=launches,
                                          families={c.candidate_id: c.method_family for c in candidates})
        self.ledger.materialize_pilot_budgets()
        return result

    def _freeze(self, path: Path) -> Path:
        # An absent native structure is an invalid final; any other read
        # error is retried, never a permanent invalid final.
        raw = read_unless_absent(path)
        import hashlib
        sha = hashlib.sha256(raw).hexdigest()
        directory = self.archive.root / "frozen_inputs"
        frozen = directory / f"{sha}{path.suffix.lower()}"
        with storage_write("frozen input"):
            directory.mkdir(exist_ok=True)
            with exclusive_lock(directory / ".freeze.lock"):
                if frozen.exists():
                    if file_sha256(frozen) != sha:
                        raise ValueError("Frozen input corrupted")
                else:
                    with frozen.open("xb") as handle:
                        try:
                            handle.write(raw)
                            handle.flush()
                            os.fsync(handle.fileno())
                        except BaseException:
                            frozen.unlink()  # a retry must not find a torn copy
                            raise
        return frozen

    @staticmethod
    def _frozen_read(read, *args, **kwargs):
        """Read a frozen copy or the target structure (controller-owned).

        A transient I/O error is retried (StorageWriteError), never an invalid final. The
        chain-identity reader reports an unreadable file as a ChainIdentityError caused by the
        OSError. A missing file or a permission error remains an invalid final."""
        try:
            with storage_write("frozen input read"):
                return read(*args, **kwargs)
        except ValueError as exc:
            if isinstance(exc.__cause__, OSError) and transient_failure(exc.__cause__):
                raise StorageWriteError(f"frozen input read: {exc.__cause__}") from exc
            raise

    def _row(self, record: ResultRecord, ordinal: int):
        ref = RecordRef(self.origin, "result", record.result_id, digest(to_jsonable(record)))
        path = self._freeze(Path(record.artifacts.get("pdb_path") or record.artifacts["cif_path"]))
        mapping = self._frozen_read(resolve_output_chains, path, self.target_pdb, tuple(self.target.chain_ids))
        identity = self._frozen_read(pose_identity, path, target_chains=tuple(mapping["target_chains"]),
                                     binder_chain=mapping["binder_chain"])
        actual_sequence = identity["chain_sequences"][mapping["binder_chain"]]
        for key in ("binder_sequence", "mpnn_sequence", "designed_sequence"):
            expected = record.bins.get(key) or record.artifacts.get(key)
            if expected and str(expected).strip().upper() != actual_sequence:
                raise ValueError("Native sequence differs from saved binder structure")
        # Refuse a native final whose binder is a verbatim copy of the target.
        # This runs at admission, before the canonical L reservation, so the AF2 spend
        # is saved as well as the generation spend. The ResultRecord is untouched and
        # `observe_generation` turns this into a typed `reject_invalid_final` receipt
        # plus a `tranche_invalid_finals/` sidecar, so the design stays visible and
        # method health stays truthful -- it is never silently dropped.
        copied = target_copy_chain(actual_sequence, self.target_chain_sequences)
        if copied is not None:
            raise ValueError(f"binder reproduces target chain {copied} verbatim "
                             f"({len(actual_sequence)} of "
                             f"{len(self.target_chain_sequences[copied])} residues)")
        reference = self._freeze(Path(record.artifacts.get("metric_reference_pdb") or path))
        reference_identity = self._frozen_read(pose_identity, reference, target_chains=tuple(mapping["target_chains"]),
                                               binder_chain=mapping["binder_chain"])
        request_identity = {"schema": "trex.preparation-request.v1", "molecule": identity["molecule_key"],
                            "target": self.target_profile, "input_pose": identity,
                            "metric_reference": reference_identity, "evaluator": self.evaluator,
                            "seed": self._request_seed(), "preparation": "af2_refold_input_pdb_wildtype"}
        from ..evaluation_policy import is_default
        if not is_default(self.evaluation_policy):
            request_identity['evaluation_policy_sha256'] = self.evaluation_policy.document()['sha256']
        return {"source_ref": ref.to_dict(), "molecule_key": identity["molecule_key"],
                **({"design_key": record.bins["proton_design_key"]} if record.bins.get("proton_design_key") else {}),
                **({"inline_evaluation_status": record.bins["inline_evaluation_status"],
                    "inline_canonical_primary": record.bins.get("canonical_primary") == "true"}
                   if record.bins.get("inline_evaluation_status") else {}),
                "request_key": digest(request_identity), "ordinal": ordinal,
                "native_final_emission_ordinal": record.bins.get("final_emission_ordinal"),
                # Keep the adapter's provenance for the native order.
                **({"native_final_emission_ordinal_source": record.bins["final_emission_ordinal_source"]}
                   if record.bins.get("final_emission_ordinal_source") else {}),
                "frozen_input": {"path": str(path), "file_sha256": self._frozen_read(file_sha256, path),
                                 "reference_path": str(reference),
                                 "reference_sha256": self._frozen_read(file_sha256, reference),
                                 "pose_sha256": identity["pose_sha256"], "identity": identity,
                                 "reference_identity": reference_identity, "chain_map": mapping,
                                 "request_identity": request_identity}}

    def _request_seed(self):
        """Seed of a preparation request: 0, or the name of the per-candidate hash rule
        (its value depends on the obligation id, which this request key defines)."""
        if getattr(self, "campaign_seed", None) is None:
            return 0
        from ..backends.af2 import CANDIDATE_HASH_SEED_RULE
        return CANDIDATE_HASH_SEED_RULE

    def observe_generation(self, candidate, *, cumulative_gpu_h, final):
        """Replay archive rows after any partial write; admitted input never moves.

        Adapters may provide final_emission_ordinal. Without it, simultaneously
        observed finals use content-hash order (explicit import compatibility
        ordering), never native score or accepted/rejected preference.
        """
        state = self.ledger._read_view()
        batch = state["batches"][candidate.candidate_id]
        cpu_charge = {}
        if 'cpu_cap_core_h' in batch:
            authority = candidate.intent_contract["proton_execution"]
            cpu_charge = {"cumulative_cpu_core_h": cumulative_gpu_h * authority["request"]["cpu_threads"]}
        # The common worker watermark measures elapsed wall-time. Native CPU work
        # charges allocated core-hours; its downstream AF2 attempts charge GPUs.
        if batch.get('native_resource') == 'cpu':
            cumulative_gpu_h = 0.
        if not batch["batch_sealed"]:
            self.ledger.charge_generation(candidate.candidate_id, cumulative_gpu_h=cumulative_gpu_h, final=False, **cpu_charge)
        existing = {RecordRef(**r["source_ref"]).key for r in batch["final_rows"]}
        existing.update(batch.get("invalid_finals", {}))
        existing.update(RecordRef(**e["source_ref"]).key for e in batch.get("paired_inadmissible", {}).values())
        inputs, inadmissible = [], []
        with storage_write("archive read result_records.jsonl"):  # Retried
            records = list(self.archive.iter_records(ResultRecord, copy_records=False))
        for record in records:
            if record.method_family != candidate.method_family or candidate.candidate_id not in record.parent_ids:
                continue
            if (batch.get("admission_mode") == "paired_block" and record.exit_status == "ok"
                    and record.bins.get("proton_arm_status") == "inadmissible"):
                ref = RecordRef(self.origin, "result", record.result_id, digest(to_jsonable(record)))
                if ref.key in existing:
                    continue
                try:
                    inadmissible.append(self._paired_inadmissible(batch, record, ref))
                except StorageWriteError:
                    raise  # A transient receipt read is retried, not an invalid final
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    # Unverifiable terminal endpoint: kept with a reason; the arm stays missing.
                    self.ledger.reject_invalid_final(candidate.candidate_id, source_ref=ref.to_dict(),
                                                     reason=f"inadmissible_endpoint_unverified: {exc}")
                continue
            if record.exit_status != "ok" or record.bins.get("accounting_only"):
                continue
            if not (record.artifacts.get("pdb_path") or record.artifacts.get("cif_path")):
                continue
            if RecordRef(self.origin, "result", record.result_id, digest(to_jsonable(record))).key in existing:
                continue
            try:
                inputs.append(self._row(record, 0))
            except StorageWriteError:
                raise  # A failed write is retried, not an invalid final
            except (OSError, ValueError, KeyError) as exc:
                # Keep native evidence and a reason; malformed structures are not
                # biological negatives and do not enter the AF2 queue.
                invalid_ref = RecordRef(self.origin, "result", record.result_id, digest(to_jsonable(record))).to_dict()
                label = final_mismatch_label(Path(record.artifacts.get("pdb_path") or record.artifacts["cif_path"]),
                                             self.target_pdb, tuple(self.target.chain_ids), exc)
                # The sidecar is stored first; a failed write is retried
                # (once the ledger records the invalid final, a replay skips this row).
                directory = self.archive.root / "tranche_invalid_finals"
                with storage_write("invalid final sidecar"):
                    directory.mkdir(exist_ok=True)
                    atomic_json(directory / f"{digest([self.origin, record.result_id])}.json",
                        {"source_ref": invalid_ref,
                         "batch_id": candidate.candidate_id, "reason": str(exc), "status": label})
                self.ledger.reject_invalid_final(candidate.candidate_id, source_ref=invalid_ref, reason=f"{label}: {exc}")
        # Persist a monotonic adapter observation ordinal. A group without native
        # ordinals (e.g. an import) has no native order proof; receipts retain that limitation.
        native_order = all(r["native_final_emission_ordinal"] is not None for r in inputs)
        inputs.sort(key=lambda r: ((int(r["native_final_emission_ordinal"]) if native_order else 0),
                                  r["frozen_input"]["pose_sha256"], RecordRef(**r["source_ref"]).key))
        offset = max((r["ordinal"] for r in batch["final_rows"]), default=-1) + 1
        for n, row in enumerate(inputs):
            row["ordinal"] = offset + n
            row["emission_order_source"] = ("native_final_emission_order_v1" if native_order
                                            else "legacy_adapter_first_observation_content_hash_ties")
        if inadmissible:
            self.ledger.record_paired_inadmissible(candidate.candidate_id, arms=inadmissible)
        if inputs:
            self.ledger.offer(candidate.candidate_id, rows=inputs)
        from ..decision_rule_profiles import a5x_decision_rules
        # The ``a5x_decision_rules`` switch is read only when the final charge closes the launch.
        self.ledger.charge_generation(candidate.candidate_id, cumulative_gpu_h=cumulative_gpu_h, final=final,
                                      full_launch_evaluation=a5x_decision_rules() if final else True, **cpu_charge)

    @staticmethod
    def _paired_inadmissible(batch, record, ref):
        """A paired-block over-cap endpoint verified against its hash-bound native receipt."""
        from ..identity import molecule_key
        bins, artifacts = record.bins, record.artifacts
        key = bins.get("proton_design_key")
        if key not in batch["paired_design_keys"] or bins.get("comparison_group_id") != batch["paired_group_id"]:
            raise ValueError("inadmissible endpoint outside the reserved paired block")
        if artifacts.get("pdb_path") or artifacts.get("cif_path"):
            raise ValueError("inadmissible endpoint carries a structure")
        # One protected read; a missing receipt stays unverified.
        raw = read_unless_absent(Path(artifacts["proton_receipt"]))
        import hashlib
        if hashlib.sha256(raw).hexdigest() != artifacts["proton_receipt_sha256"]:
            raise ValueError("native receipt changed")
        receipt = json.loads(raw)
        if (receipt.get("status") != "inadmissible" or receipt.get("design_key") != key
                or receipt.get("inadmissible_reason") != bins.get("inadmissible_reason")
                or receipt.get("canonical_sequence") != bins.get("binder_sequence")):
            raise ValueError("native receipt disagrees with the archived inadmissible row")
        return {"design_key": key, "source_ref": ref.to_dict(), "inadmissible_reason": receipt["inadmissible_reason"],
                "native_receipt_sha256": artifacts["proton_receipt_sha256"],
                "molecule_key": molecule_key(receipt["canonical_sequence"])}

    def evaluation_candidates(self):
        state = self.ledger._read_view()
        candidates = []
        for oid, obs in state["obligations"].items():
            if obs["status"] != "queued":
                continue
            attempt = len(obs["attempts"]) + 1
            source = state["batches"].get(obs["batch_id"], {}).get("approved_candidate") or None
            source_refs = candidate_hypothesis_refs(source) if source is not None else []
            paired = state["batches"].get(obs["batch_id"], {}).get("admission_mode") == "paired_block"
            model = self.l_model(oid, state) if paired else None
            candidates.append(ActionCandidate(candidate_id=f"tranche_L_{oid}_a{attempt}",
                hypothesis_refs=list(source_refs), parent_result_id=obs["source_ref"]["local_id"],
                method_family="structure_refilter", config_delta={"tranche_obligation_id": oid,
                    "source_ref": dict(obs["source_ref"]), "request_key": obs["request_key"], "attempt": attempt,
                    # A paired arm's L runs its parent's L model (never shown to the LLMs).
                    **({"af2_model": model} if model is not None and model != self.canonical_model(oid) else {})},
                refilter_role="canonical_score_conversion"))
        return candidates

    def canary_candidates(self):
        """Queued accounting-only evaluator canaries (frozen qualification input)."""
        state = self.ledger._read_view()
        out = []
        for cid, canary in sorted(state.get("evaluator_canaries", {}).items()):
            if canary["status"] != "queued":
                continue
            out.append(ActionCandidate(
                candidate_id=f"{CANARY_PREFIX}{cid}_a1", hypothesis_refs=[], parent_result_id=None,
                method_family="structure_refilter",
                config_delta={"evaluator_canary_id": cid, "attempt": 1,
                              "input_sha256": canary["input"]["file_sha256"]}))
        return out

    # A materialized candidate is replayed by identity; display-only fields (for
    # example an observation's request-linked hypothesis IDs) may change later.
    IDENTITY_FIELDS = ("method_family", "parent_result_id", "config_delta", "refilter_role")

    @classmethod
    def _same_identity(cls, archived, candidate) -> bool:
        return all(getattr(archived, f, None) == getattr(candidate, f, None) for f in cls.IDENTITY_FIELDS)

    def queue_evaluations(self, pending):
        # One durable ledger is the outbox. Rebuilding after a controller restart
        # produces the same candidate/launch payload; no random IDs or duplicate L.
        existing = {c.candidate_id: c for c in self.archive.iter_records(ActionCandidate, copy_records=False)}
        launches = {x.candidate_id for x in self.archive.iter_records(LaunchDecision, copy_records=False)}
        ids = []
        for candidate in self.evaluation_candidates() + self.canary_candidates() + self.observation_candidates():
            cid = candidate.candidate_id
            if cid in existing:
                recorded = existing[cid]
                if not self._same_identity(recorded, candidate):
                    raise ValueError("Materialized evaluation candidate changed")
            if cid not in existing:
                self.archive.append(candidate)
            if cid not in launches:
                self.archive.append(LaunchDecision(launch_id=f"launch:{cid}", tick_id="tranche_evaluation",
                    candidate_id=cid, status="selected", mode=None,
                    system_reason=(
                        "Reserved evaluator health canary on frozen input"
                        if candidate.config_delta.get("evaluator_canary_id") else
                        "Reserved admitted advisory observation"
                        if candidate.config_delta.get("observation_id") else
                        "Reserved mandatory evaluation; independent of native filter status")))
            ids.append(cid)
        selected = set(ids)
        pending[:] = ids + [cid for cid in pending if cid not in selected
                            and not cid.startswith(("tranche_L_", OBSERVATION_PREFIX, CANARY_PREFIX))]
        return ids

    # ------------------------------------------------------------------
    # Advisory observations (trex.observations): dispatch/ingest hooks.
    # ------------------------------------------------------------------

    def observation_candidates(self):
        from ..observations.dispatch import candidates
        return copy.deepcopy(candidates(self.ledger._read_view()))

    def observation_cap_s(self, candidate):
        from ..observations.ledger import records
        record = records(self.ledger.read())[candidate.config_delta["observation_id"]]
        return record["attempt_cap_gpu_h"] * 3600

    def _guarded_observation(self, candidate, launch):
        from ..observations import ledger as observation_ledger
        from ..observations.dispatch import check_candidate
        from .dispatch import PermanentDispatchSkip
        oid = candidate.config_delta["observation_id"]
        check_candidate(self.ledger.read(), candidate)
        token = str(uuid.uuid4())
        observation_ledger.claim(self.ledger, oid, token=token)
        try:
            outcome = launch()
        except PermanentDispatchSkip as exc:
            observation_ledger.finish(self.ledger, oid, token=token, cumulative_gpu_h=0.,
                                      failure_reason=f"permanent_dispatch_skip: {exc}", failure_class="input_invalid")
            raise
        except Exception:
            # Process creation may already have happened: hold, never duplicate.
            observation_ledger.hold(self.ledger, oid, reason="observation dispatch raised after atomic claim")
            raise
        if outcome is None:
            observation_ledger.finish(self.ledger, oid, token=token, cumulative_gpu_h=0.,
                                      failure_reason="dispatch_returned_no_process", failure_class="evaluator_infrastructure")
            return None
        try:
            pid = outcome[0].pid
            stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            observation_ledger.acknowledge(self.ledger, oid, token=token, process={
                "pid": pid, "start_ticks": int(stat[19]), "node": socket.gethostname(),
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()})
        except Exception as exc:
            print(f"[observation_process_ack] {type(exc).__name__}: {exc}; worker remains tracked", flush=True)
        return outcome

    def frozen_parent(self, candidate):
        canary_id = candidate.config_delta.get("evaluator_canary_id")
        if canary_id:
            canary = self.ledger._read_view().get("evaluator_canaries", {}).get(canary_id)
            if canary is None or canary["input"]["file_sha256"] != candidate.config_delta.get("input_sha256"):
                raise StaleEvaluationCandidate("Canary candidate has no matching ledger record")
            frozen = canary["input"]
            with storage_write("frozen input read"):  # Transient errors are retried
                for path, sha in [(frozen["path"], frozen["file_sha256"]),
                                  (frozen["reference_path"], frozen["reference_sha256"])]:
                    if file_sha256(Path(path)) != sha:
                        raise ValueError("Frozen canary input/reference changed")
            return copy.deepcopy(frozen)
        oid = candidate.config_delta["tranche_obligation_id"]
        state = self.ledger._read_view()
        obs = state["obligations"][oid]
        if candidate.config_delta["request_key"] != obs["request_key"] or candidate.config_delta["source_ref"] != obs["source_ref"]:
            raise StaleEvaluationCandidate("Evaluation candidate/obligation mismatch")
        expected_attempt = len(obs["attempts"]) + (1 if obs["status"] == "queued" else 0)
        if candidate.config_delta["attempt"] != expected_attempt:
            raise StaleEvaluationCandidate("Evaluation candidate belongs to a different attempt")
        ref = RecordRef(**obs["source_ref"])
        if ref.archive_id != self.origin:
            raise ValueError("External parent requires an explicitly registered import snapshot")
        # The archive and the frozen inputs are controller storage; a
        # transient error is retried (a dispatch still sees an OSError), a missing file is not.
        with storage_write("archive read result_records.jsonl"):
            sources = [r for r in self.archive.iter_records(ResultRecord, copy_records=False) if r.result_id == ref.local_id]
        if len(sources) != 1 or digest(to_jsonable(sources[0])) != ref.row_sha256:
            raise ValueError("Evaluation source row revision mismatch")
        from .tranches import obligation_frozen_input
        frozen = obligation_frozen_input(state, obs)
        with storage_write("frozen input read"):
            for path, sha in [(frozen["path"], frozen["file_sha256"]),
                              (frozen["reference_path"], frozen["reference_sha256"])]:
                if file_sha256(Path(path)) != sha:
                    raise ValueError("Frozen evaluation input/reference changed")
        return copy.deepcopy(frozen)

    def _pre_claim_failure(self, oid, candidate, token):
        """A deterministic dispatch precondition failed before the atomic claim.

        A stale candidate is only dropped (the current attempt's candidate is
        rebuilt from the ledger). An input that can never be evaluated (source
        row revision, frozen input/reference changed, foreign parent) becomes a
        terminal ``input_invalid`` incomplete; an unreadable frozen file is
        ``io`` (one transient attempt), so the obligation never loops queued."""
        from .dispatch import PermanentDispatchSkip
        try:
            self.frozen_parent(candidate)
            return None
        except StaleEvaluationCandidate as exc:
            return PermanentDispatchSkip(f"stale_evaluation_candidate: {exc}")
        except OSError as exc:
            failure_class, exc_text = "io", f"{type(exc).__name__}: {exc}"
        except (ValueError, KeyError, TypeError) as exc:
            failure_class, exc_text = "input_invalid", f"{type(exc).__name__}: {exc}"
        self.ledger.finish_evaluation(oid, token=token, cumulative_gpu_h=0.,
                                      failure_reason=f"pre_claim_dispatch_validation_failed: {exc_text}"[:500],
                                      failure_class=failure_class)
        return PermanentDispatchSkip(f"pre_claim_{failure_class}: {exc_text}")

    def _guarded_canary(self, candidate, launch):
        from .dispatch import PermanentDispatchSkip
        canary_id = candidate.config_delta["evaluator_canary_id"]
        token = str(uuid.uuid4())
        try:
            self.frozen_parent(candidate)
        except StaleEvaluationCandidate as exc:
            raise PermanentDispatchSkip(f"stale_canary_candidate: {exc}") from exc
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.ledger.claim_canary(canary_id, token=token)
            self.ledger.finish_canary(canary_id, token=token, cumulative_gpu_h=0., verified=False,
                                      reason=f"canary_input_unavailable: {type(exc).__name__}: {exc}")
            raise PermanentDispatchSkip(f"canary_input_unavailable: {exc}") from exc
        self.ledger.claim_canary(canary_id, token=token)
        try:
            outcome = launch()
        except PermanentDispatchSkip as exc:
            self.ledger.finish_canary(canary_id, token=token, cumulative_gpu_h=0., verified=False,
                                      reason=f"permanent_dispatch_skip: {exc}")
            raise
        except Exception as exc:
            # A process may exist; the canary has no scientific value, so it is
            # closed failed and charged its full cap (never retried as the same attempt).
            self.ledger.finish_canary(canary_id, token=token, cumulative_gpu_h=self.ledger.read()["L_cap_gpu_h"],
                                      verified=False, reason=f"launch_raised_charged_cap: {type(exc).__name__}: {exc}")
            raise
        if outcome is None:
            self.ledger.finish_canary(canary_id, token=token, cumulative_gpu_h=0., verified=False,
                                      reason="dispatch_returned_no_process")
            return None
        try:
            pid = outcome[0].pid
            stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            self.ledger.acknowledge_canary_process(canary_id, token=token, process={
                "pid": pid, "start_ticks": int(stat[19]), "node": socket.gethostname(),
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()})
        except Exception as exc:
            print(f"[evaluator_canary_ack] {type(exc).__name__}: {exc}; worker remains tracked", flush=True)
        return outcome

    def guarded_dispatch(self, candidate, launch):
        from .dispatch import PermanentDispatchSkip
        if candidate.config_delta.get("observation_id"):
            return self._guarded_observation(candidate, launch)
        if candidate.config_delta.get("evaluator_canary_id"):
            return self._guarded_canary(candidate, launch)
        oid = candidate.config_delta.get("tranche_obligation_id")
        token = str(uuid.uuid4())
        if oid:
            # input_invalid / io recorded before claim_evaluation; never a silent re-queue.
            skip = self._pre_claim_failure(oid, candidate, token)
            if skip is not None:
                raise skip
            token = str(uuid.uuid4())
            self.ledger.claim_evaluation(oid, token=token)
        else:
            released = self.ledger.release_undispatchable().get(candidate.candidate_id)
            if released:
                raise PermanentDispatchSkip("released_unstarted: " + released)
            closed = self.ledger._read_view()["batches"].get(candidate.candidate_id)
            if closed is not None and closed["batch_sealed"]:
                raise PermanentDispatchSkip("generation batch closed: " + closed["dispatch_state"])
            try:
                if candidate.method_family == "proton_pottsmpnn_redesign":
                    from ..proton.registry import execution_contract
                    if candidate.intent_contract.get("proton_execution") != execution_contract(self, candidate):
                        raise ValueError("Proton registered authority changed before dispatch")
                if self.adaptive:
                    from .campaign_runtime import validate_parent
                    batch = self.ledger._read_view()["batches"][candidate.candidate_id]
                    if batch.get("approved_candidate") != to_jsonable(candidate):
                        raise ValueError("Candidate changed after resource approval")
                    validate_parent(self, candidate)
                    if file_sha256(self.target_pdb) != self.target_profile["structure_sha256"]:
                        raise ValueError("Target geometry changed after planning")
            except ValueError as exc:
                # Deterministic authority/identity failure: this member can never start.
                self.ledger.release_unstarted(candidate.candidate_id, reason=f"dispatch_validation_failed: {exc}"[:500],
                                              process_absence="never_dispatched")
                raise PermanentDispatchSkip(f"released_unstarted: dispatch_validation_failed: {exc}") from exc
            self.ledger.dispatch_generation(candidate.candidate_id, token=token)
        try:
            outcome = launch()
        except PermanentDispatchSkip as exc:
            # This attempt failed before any process creation and can be closed safely.
            if oid:
                self.ledger.finish_evaluation(oid, token=token, cumulative_gpu_h=0., failure_reason=f"permanent_dispatch_skip: {exc}",
                                              failure_class="input_invalid")
            else:
                self.ledger.release_unstarted(candidate.candidate_id, token=token, reason="permanent_dispatch_skip",
                                                  process_absence="raised_before_process_creation")
            raise
        except Exception as exc:
            # Process creation may already have occurred. An L attempt is held
            # until recovery proves absence (no duplicate L). A generation batch
            # is closed without retry, so an untracked process is never duplicated.
            # CPU native work keeps its claim and CPU reservation until recovery
            # proves process absence and settles the measured/worst-case CPU cost.
            if oid:
                self.ledger.hold_uncertain_attempt(oid, reason="dispatch raised after atomic claim")
            elif candidate.candidate_id not in self.ledger.native_cpu_resources():
                self.ledger.release_unstarted(candidate.candidate_id, token=token,
                                                  reason=f"launch_exception: {type(exc).__name__}: {exc}"[:500],
                                                  process_absence="unverified_launch_raised_without_handle")
            raise
        if outcome is None:
            if oid:
                self.ledger.finish_evaluation(oid, token=token, cumulative_gpu_h=0., failure_reason="dispatch_returned_no_process",
                                              failure_class="evaluator_infrastructure")
            else:
                self.ledger.release_unstarted(candidate.candidate_id, token=token, reason="dispatch_returned_no_process",
                                                  process_absence="dispatch_returned_none")
            return None
        if oid:
            try:
                pid = outcome[0].pid
                stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                process = {"pid": pid, "start_ticks": int(stat[19]), "node": socket.gethostname(),
                           "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}
                self.ledger.acknowledge_process(oid, token=token, process=process)
            except Exception as exc:
                # Never lose a launched process because its acknowledgement write
                # failed. Return it to the existing worker pool for wait/drain.
                # The already durable claim fences restart duplicates.
                print(f"[tranche_process_ack] {type(exc).__name__}: {exc}; worker remains tracked", flush=True)
        return outcome

    def _verified_evaluation(self, candidate, output_dir):
        obs = self.ledger._read_view()["obligations"][candidate.config_delta["tranche_obligation_id"]]
        report_path = Path(output_dir) / "af2_refilter_result.json"
        try:
            # Our runner's receipt, one protected read (no separate stat);
            # a transient I/O error is retried, not a failed L.
            report = json.loads(read_unless_absent(report_path, text=True))
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            raise EvaluationFailure("missing_receipt", "AF2 process produced no receipt") from None
        except StorageWriteError:
            raise
        except (OSError, ValueError) as exc:
            raise EvaluationFailure("io", f"Unreadable/truncated AF2 receipt: {exc}") from exc
        try:
            # ipTM is not a strict axis; the parser records an ipTM problem
            # (ph_admission_status=incomplete) and the L stands on its strict axes.
            # Its artifact reads (frozen metric reference, confidence) follow the
            # one rule, as the receipt read above: a transient I/O error is retried, not a failed L.
            with storage_write("AF2 observation artifact read"):
                metrics = verify_observation(report, report_path.parent, iptm_problems=[])
        except StorageWriteError:
            raise
        except (OSError,) as exc:
            raise EvaluationFailure("io", str(exc)) from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise EvaluationFailure("receipt", f"AF2 receipt verification failed: {exc}") from exc
        seed = self.canonical_seed(candidate.config_delta["tranche_obligation_id"])
        try:
            # Seed-zero campaigns keep the one-argument call (the default expected seed 0, model_1).
            self._verify_evaluator(report, **self.l_report_expectation(candidate.config_delta["tranche_obligation_id"]))
        except (ValueError, KeyError, TypeError) as exc:
            raise EvaluationFailure("evaluator_identity", str(exc)) from exc
        frozen = self.frozen_parent(candidate)
        if report["execution_input"]["input_sha256"] != frozen["file_sha256"]:
            raise ValueError("AF2 receipt belongs to a different input")
        with storage_write("frozen input read"):  # The evaluated frozen copy
            evaluated_sha = file_sha256(Path(report["input_pdb"]))
        if evaluated_sha != frozen["file_sha256"]:
            raise ValueError("Actual evaluated input changed")
        audit = report["metric_audit"]
        if audit["metric_reference_sha256"] != frozen["reference_sha256"]:
            raise ValueError("AF2 receipt belongs to a different metric reference")
        # The one AF2 evaluation-key rule shared with every observation.
        key = af2_evaluation_key(molecule=obs["molecule_key"], target_profile=self.target_profile,
                                 input_pose_sha256=frozen["pose_sha256"], audit=audit,
                                 reference_pose_sha256=frozen["reference_identity"]["pose_sha256"],
                                 evaluator=self.evaluator, seed=seed,
                                 evaluation_policy_sha256=report['execution_input'].get('evaluation_policy_sha256'))
        return key, metrics

    def annotate_result(self, record, candidate, output_dir):
        """Freeze authority *before* archive append; a bad join cannot mint SU."""
        if candidate.config_delta.get("evaluator_canary_id"):
            # Evaluator health evidence only; never L, strict, SU or a parent.
            bins = {**record.bins, "archive_id": self.origin, "evaluator_canary": "true",
                    "evaluator_canary_id": candidate.config_delta["evaluator_canary_id"],
                    "evaluation_status": "evaluator_canary", "canonical_evaluation_class": "not_L_evaluator_canary",
                    "canonical_primary": "false", "ph_admission_status": "not_parent_lineage"}
            return replace(record, bins=bins, metrics={"canary_" + k: v for k, v in record.metrics.items()})
        if candidate.config_delta.get("observation_id") and not record.bins.get("accounting_only"):
            from ..observations.ingest import annotate
            return annotate(self, record, candidate, output_dir)
        bins = {**record.bins, "archive_id": self.origin}
        oid = candidate.config_delta.get("tranche_obligation_id")
        if not oid and not record.bins.get("accounting_only") and self._complexa_inline_row(record):
            return self._annotate_inline(record, bins)
        if not oid or record.bins.get("accounting_only"):
            return replace(record, bins=bins)
        try:
            key, raw = self._verified_evaluation(candidate, output_dir)
            if record.bins.get("evaluation_status") != "complete":
                raise ValueError("Parser did not establish a complete observation")
            expected = {"pLDDT": raw["plddt"]*100, "iPAE": raw["i_pae"], "binder_scRMSD": raw["binder_scrmsd_ca"]}
            from ..success_criteria import canonical_metrics_valid
            if not canonical_metrics_valid(record.metrics) or any(abs(record.metrics[k]-v) > 1e-6 for k,v in expected.items()):
                raise ValueError("Parsed row differs from its raw AF2 receipt")
            obligation = self.ledger._read_view()["obligations"][oid]
            primary = obligation.get("canonical_primary", True)
            bins.update(evaluation_key=key, tranche_obligation_id=oid, canonical_primary=str(primary).lower(),
                        molecule_key=obligation["molecule_key"])
            source_id = obligation["source_ref"]["local_id"]
            with storage_write("archive read result_records.jsonl"):
                source = next(r for r in self.archive.iter_records(ResultRecord, copy_records=False) if r.result_id == source_id)
            if source.bins.get("inline_evaluation_status") == "complete":
                raise ValueError("Canonical L of a design already judged by Complexa's own AF2 check")
            for field in ("proton_design_key", "comparison_group_id", "proton_lambda", "proton_solver_seed",
                          "origin_parent_key", "root_ref", "experimental_pH_selectivity",
                          "proton_canonical_edit_count", "proton_noncenter_acid_state_count",
                          "proton_normalization_stability_axis", "proton_normalization_selective_axis"):
                if field in source.bins:
                    bins[field] = copy.deepcopy(source.bins[field])
            if "proton_native_diagnostics_json" in source.artifacts:
                bins["proton_native_diagnostics_ref"] = json.dumps(obligation["source_ref"], sort_keys=True)
            # Alternate poses in a matched block still require L, but cannot
            # replace the canonical primary or mint additional strict/SU credit.
            return replace(record, bins=bins,
                metrics=record.metrics if primary else {"advisory_" + k: v for k, v in record.metrics.items()})
        except StorageWriteError:
            raise  # Retried, never archived as an incomplete L
        except (OSError, ValueError, KeyError, TypeError) as exc:
            bins.update(evaluation_status="incomplete", canonical_evaluation_class="unavailable", ph_admission_status="incomplete",
                        tranche_obligation_id=oid, evaluation_identity_error=str(exc), canonical_primary="false")
            return replace(record, bins=bins, metrics={"unverified_"+k: v for k,v in record.metrics.items()})

    def _complexa_inline_row(self, record) -> bool:
        """A Complexa final whose launch-pinned own AF2 check is its strict measurement."""
        from ..campaign_profiles import COMPLEXA_INLINE_SCORE_SOURCE, complexa_inline_profile
        return (complexa_inline_profile(self.observation_profile) and record.exit_status == "ok"
                and record.method_family.startswith("complexa_")
                and record.bins.get("strict_score_source") == COMPLEXA_INLINE_SCORE_SOURCE
                and record.bins.get("scoring_protocol_status") == "complexa_inline_launch_pinned")

    def _annotate_inline(self, record, bins):
        """Judge a Complexa final from its own AF2 metrics after the admission checks of ``_row``.

        The same structure, chain, sequence and target-copy checks as the admission of a final
        run first; the row then carries its verified chain map, molecule key and strict class
        under the bound policy. A failed check removes the strict axes (the complexa_native_*
        values stay) and records why.
        """
        from ..campaign_profiles import COMPLEXA_INLINE_SOURCE
        from ..evaluation_policy import record_binding
        from ..output_identity import annotate_output_identity
        from ..success_criteria import canonical_metrics_valid, is_strict_success
        try:
            row = self._row(record, 0)
            mapped = annotate_output_identity(replace(record, bins=bins), target_pdb=self.target_pdb,
                                              target_chains=tuple(self.target.chain_ids))
            if (mapped.bins.get("output_chain_identity") != "verified"
                    or mapped.bins.get("binder_chain") != row["frozen_input"]["chain_map"]["binder_chain"]
                    or mapped.bins.get("target_chains") != ",".join(row["frozen_input"]["chain_map"]["target_chains"])):
                raise ValueError("Complexa output chain map differs from its admission chain map")
            if not canonical_metrics_valid(record.metrics):
                raise ValueError("Complexa inline AF2 metrics are missing or invalid")
            if record.bins.get("inline_binder_chain") != mapped.bins.get("binder_chain"):
                # The strict RMSD is the binder self-aligned fit computed from the receipt's
                # prediction for the verified binder chain (af2_protocol.inline_binder_aligned_rmsd).
                raise ValueError("Complexa inline binder-aligned RMSD is missing or not of the verified binder chain")
        except StorageWriteError:
            raise  # Retried, never archived as a failed inline evaluation
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failed = {k: v for k, v in bins.items() if k != "strict_score_source"}
            failed.update(inline_evaluation_status="failed", inline_evaluation_error=str(exc)[:500],
                          canonical_evaluation_class="unavailable", canonical_primary="false")
            return replace(record, bins=failed, metrics={k: v for k, v in record.metrics.items()
                                                         if k not in ("pLDDT", "iPAE", "binder_scRMSD", "ipTM")})
        strict = is_strict_success(record.metrics, policy=self.evaluation_policy.values)
        primary = self._inline_primary(row)
        judged = {**mapped.bins, "molecule_key": row["molecule_key"], "observation_profile": self.observation_profile,
                  "evaluation_source": COMPLEXA_INLINE_SOURCE, "inline_evaluation_status": "complete",
                  "evaluation_status": "complete", "canonical_evaluation_class": "strict" if strict else "valid_nonstrict",
                  "canonical_primary": str(primary).lower(), **record_binding(self.evaluation_policy)}
        return replace(record, bins=judged, artifacts=mapped.artifacts)

    def _inline_primary(self, row) -> bool:
        """Whether this Complexa final is its molecule's canonical primary, as the ledger will record it.

        Primary unless the ledger already holds the molecule under another obligation, or a final
        annotated earlier as the primary of the same molecule awaits admission (finals of one
        launch are annotated before the launch's finals are admitted).
        """
        from ..campaign_profiles import COMPLEXA_INLINE_SOURCE
        state = self.ledger._read_view()
        claim = state["claims"].get(row["molecule_key"])
        if claim is not None:
            return claim == digest([state["archive_id"], row["request_key"]])
        with storage_write("archive read result_records.jsonl"):
            return not any((r.bins or {}).get("molecule_key") == row["molecule_key"]
                           and (r.bins or {}).get("evaluation_source") == COMPLEXA_INLINE_SOURCE
                           and (r.bins or {}).get("canonical_primary") == "true"
                           for r in self.archive.iter_records(ResultRecord, copy_records=False))

    def _settle_canary(self, slot, *, cumulative_gpu_h, final):
        if not final:
            return
        candidate = slot.cand
        canary_id = candidate.config_delta["evaluator_canary_id"]
        canary = self.ledger.read().get("evaluator_canaries", {}).get(canary_id)
        if canary is None or not canary["attempts"]:
            raise ValueError("No claimed canary matches this worker")
        attempt = canary["attempts"][-1]
        if attempt.get("finish_sha256"):
            if abs(cumulative_gpu_h - attempt["charged_gpu_h"]) > 1e-10:
                raise ValueError("Terminal canary replay changed measured cost")
            return
        verified, reason = False, None
        try:
            report_path = Path(slot.out_dir) / "af2_refilter_result.json"
            # No receipt stays an unverified canary; an I/O error is retried.
            report = json.loads(read_unless_absent(report_path, text=True))
            # Its artifact and evaluator reads follow the same rule (retried).
            with storage_write("evaluator canary verification read"):
                verify_observation(report, report_path.parent)
                self._verify_evaluator(report)
            if report["execution_input"]["input_sha256"] != canary["input"]["file_sha256"]:
                raise ValueError("Canary receipt belongs to a different input")
            if report["metric_audit"]["metric_reference_sha256"] != canary["input"]["reference_sha256"]:
                raise ValueError("Canary receipt belongs to a different metric reference")
            partition = canary["input"].get("chain_map")
            if partition is not None and (report.get("target_chain") != ",".join(partition["target_chains"])
                                           or report.get("binder_chain") != partition["binder_chain"]):
                raise ValueError("Canary receipt belongs to a different input chain partition")
            verified, reason = True, "verified_canonical_evaluator_receipt"
        except StorageWriteError:
            raise  # The canary stays unsettled; the settlement is retried
        except (OSError, ValueError, KeyError, TypeError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
        self.ledger.finish_canary(canary_id, token=attempt["token"], cumulative_gpu_h=cumulative_gpu_h,
                                  verified=verified, reason=reason)

    def settle(self, slot, *, cumulative_gpu_h, final):
        candidate = slot.cand
        if candidate.config_delta.get("evaluator_canary_id"):
            return self._settle_canary(slot, cumulative_gpu_h=cumulative_gpu_h, final=final)
        if candidate.config_delta.get("observation_id"):
            from ..observations.ingest import settle
            return settle(self, slot, cumulative_gpu_h=cumulative_gpu_h, final=final)
        oid = candidate.config_delta.get("tranche_obligation_id")
        if not oid:
            return self.observe_generation(candidate, cumulative_gpu_h=cumulative_gpu_h, final=final)
        if not final:
            return
        obs = self.ledger._read_view()["obligations"][oid]
        attempt_index = candidate.config_delta["attempt"] - 1
        if attempt_index < 0 or attempt_index >= len(obs["attempts"]):
            raise ValueError("No admitted attempt matches this worker")
        attempt = obs["attempts"][attempt_index]
        if attempt.get("finish_sha256"):
            if abs(cumulative_gpu_h - attempt["charged_gpu_h"]) > 1e-10:
                raise ValueError("Terminal attempt replay changed measured cost")
            return
        if attempt_index != len(obs["attempts"]) - 1:
            raise ValueError("Stale worker cannot settle a newer attempt")
        token = attempt["token"]
        receipt, key, reason, signature = None, None, None, None
        try:
            key, _ = self._verified_evaluation(candidate, slot.out_dir)
            with storage_write("archive read result_records.jsonl"):
                rows = [r for r in self.archive.iter_records(ResultRecord, copy_records=False)
                        if candidate.candidate_id in r.parent_ids and r.bins.get("evaluation_status") == "complete"]
            if len(rows) != 1 or rows[0].bins.get("evaluation_key") != key:
                raise EvaluationFailure("receipt", "Missing unique complete parsed AF2 row")
            receipt = RecordRef(self.origin, "result", rows[0].result_id, digest(to_jsonable(rows[0]))).to_dict()
        except StorageWriteError:
            raise  # The attempt stays unsettled; the settlement is retried
        except (OSError, ValueError, KeyError, TypeError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            failure_class = classify_evaluation_failure(slot, exc)
            if failure_class == "input_invalid":
                signature = failure_signature(slot, exc)  # Evaluator-wide if it repeats
            receipt, key = None, None
        self.ledger.finish_evaluation(oid, token=token, cumulative_gpu_h=cumulative_gpu_h,
                                     receipt_ref=receipt, evaluation_key=key, failure_reason=reason,
                                     **({"failure_class": failure_class} if reason else {}),
                                     **({"failure_signature": signature} if signature else {}))

    def defer_reason(self, pool, candidate):
        """reserved_wave_l_priority_v1: ready L sorts first; no idle worker is held back."""
        if candidate.config_delta.get("tranche_obligation_id") or candidate.config_delta.get("evaluator_canary_id"):
            return None
        state = self.ledger._read_view()
        if candidate.config_delta.get("observation_id"):
            # Approved observations drain like admitted L despite a lease overrun.
            if candidate.method_family == "observation_af2" and state["evaluator_health"] not in {"healthy", "degraded"}:
                return "observation:af2_evaluator_unavailable"
            return None
        batch = state["batches"].get(candidate.candidate_id)
        if batch is not None and batch["batch_sealed"]:
            return None  # guarded_dispatch drops a closed/released member permanently
        if batch is None or batch["dispatch_state"] != "reserved":
            return "tranche:no_current_generation_lease"
        from .tranches import generation_block_reason
        blocked = generation_block_reason(state)
        if blocked:
            return ("tranche:evaluator_unavailable_new_generation_blocked" if blocked.startswith("evaluator_health")
                    else "tranche:" + blocked if blocked.startswith('campaign_')
                    else "tranche:lease_overrun_unacknowledged_new_generation_blocked")
        return None

    def dispatch_order(self, candidates_by_id):
        """Dispatch order: admitted L (with evaluator canaries and tau-calibration repeats),
        then reserved paired pH pilot, then other approved work."""
        batches = self.ledger._read_view()["batches"]
        def key(cid):
            candidate = candidates_by_id.get(cid)
            if candidate is None:
                return 3
            if candidate.config_delta.get("tranche_obligation_id") or candidate.config_delta.get("evaluator_canary_id"):
                return 0
            if candidate.config_delta.get("kind") == "ph_calibration_L":
                return 0  # tau calibration seed repeats run at canonical-L priority
            if batches.get(cid, {}).get("admission_mode") == "paired_block":
                return 1
            return 2
        return key

    def canonical_priority_ids(self, pending, candidates_by_id) -> list[str]:
        """Pending work at canonical-L priority (``dispatch_order`` 0): admitted L,
        evaluator canaries and tau-calibration repeats. The controller dispatches these before
        the evidence-only probe and planning, so no committed L-priority work waits behind them."""
        key = self.dispatch_order(candidates_by_id)
        return [cid for cid in pending if key(cid) == 0]

    def outage_drain_complete(self, *, busy: bool) -> bool:
        """During an LLM outage, whether nothing admitted is left to drain.

        No worker is busy (running leases and L have ended), no admitted canonical L is
        queued/running/held, and no committed tau-calibration repeat is outstanding.
        Approved but never-started generation is not drained: it stays reserved for a
        resume and its lease rules apply."""
        state = self.ledger._read_view()
        return (not busy and not self.ledger._barrier(state)["active_obligation_ids"]
                and not self.calibration_outstanding(state))

    def quarantine_settled_incompletes(self) -> list[str]:
        """Auto-quarantine of settled terminal incompletes (L and blocking observations) only.

        Called by ``maintain`` and before the sequence-tranche drain check (an
        ``administrative_no_budget`` closure must not hold ``drain_complete``). It never admits,
        releases or dispatches work.
        """
        from ..observations.ledger import auto_quarantine as observation_quarantine
        return self.ledger.auto_quarantine() + observation_quarantine(self.ledger)

    def maintain(self):
        """Release undispatchable reserved members; quarantine settled terminal incompletes."""
        released = self.ledger.release_undispatchable()
        quarantined = self.quarantine_settled_incompletes()
        tails = self.ledger.admit_deferred_tails()
        for request_id, outcome in tails.items():
            print(f"[sequence_tranche] deferred tail request {request_id}: {outcome}", flush=True)
        for bid, reason in released.items():
            print(f"[sequence_tranche] released unstarted {bid}: {reason}; reservation refunded, round sealed", flush=True)
        if quarantined:
            print(f"[sequence_tranche] auto quarantine after health/reservation checks: {quarantined}", flush=True)
        preparation = self.service_proton_preparation()
        canary = self.service_evaluator_canary()
        # Tau calibration: blinded completions, committed calibration repeats, calibration receipt.
        tau = self.service_ph_tau()
        return {"released_unstarted": released, "auto_quarantined": quarantined,
                **({"deferred_tails": tails} if tails else {}),
                **({"proton_preparation": preparation} if preparation is not None else {}),
                **({"evaluator_canary": canary} if canary is not None else {}),
                **({"ph_tau": tau} if tau is not None else {})}

    def idle_backfill(self, free_slots: int) -> list[dict]:
        """Free workers with nothing queued evaluate unevaluated finals, one each.

        Each admission is ``TrancheLedger.idle_backfill`` (single tail rule; quota up to
        the remaining free workers, so one batch's round can fill several of them); its
        strict notion is the archived L row's ``canonical_evaluation_class``, the label the decision episodes
        count per batch (``strict_canonical_evaluation_visible``). Nothing eligible, or a refusal of a one-final
        round by the tail rule or the budget (ReservationRejected/TailRejected, both
        ValueError), admits nothing more in this call; a refusal never raises into the loop."""
        from .tranches import IDLE_BACKFILL
        if free_slots <= 0 or self.ledger._backfill_choice(self.ledger._read_view(), frozenset()) is None:
            return []
        strict = frozenset(r.result_id for r in self.archive.iter_records(ResultRecord, copy_records=False)
                           if (r.bins or {}).get("canonical_evaluation_class") == "strict")
        admitted, remaining = [], free_slots
        while remaining > 0:
            # One round admits up to the remaining idle workers for the chosen batch (an
            # admitted round makes that batch ineligible until its L drains). A refusal
            # (e.g. the budget near its ceiling) retries one fewer at a time, so the largest
            # admissible round is taken; a refused transaction writes nothing.
            try:
                for quota in range(remaining, 0, -1):
                    try:
                        result = self.ledger.idle_backfill(strict_receipts=strict, quota=quota)
                        break
                    except ValueError:
                        if quota == 1:
                            raise
            except ValueError as exc:
                reason = f"{type(exc).__name__}: {exc}"[:300]
                if reason != getattr(self, "_idle_backfill_refusal", None):
                    print(f"[{IDLE_BACKFILL}] refused: {reason}", flush=True)
                self._idle_backfill_refusal = reason
                break
            if result is None:
                break
            self._idle_backfill_refusal = None
            admitted.append(result)
            remaining -= max(1, len(result["obligation_ids"]))
            print(f"[{IDLE_BACKFILL}] {result['batch_id']}: strict {result['strict_L']}/{result['complete_L']} "
                  f"completed L; admitted {result['obligation_ids']} ({result['request_id']})", flush=True)
        return admitted

    def idle_backfill_running(self) -> set[str]:
        """Admitted canonical L not yet terminal that an idle-worker backfill admitted."""
        from .tranches import ACTIVE_OBLIGATION_STATUSES, IDLE_BACKFILL
        state = self.ledger._read_view()
        return {oid for oid, o in state["obligations"].items() if o["status"] in ACTIVE_OBLIGATION_STATUSES
                and str((state["rounds"].get(o.get("round_id")) or {}).get("request_id", "")).startswith(
                    IDLE_BACKFILL + ":")}

    def service_ph_tau(self):
        """Tau-calibration hook: record blinded lambda>0 completions, admit the tau calibration
        repeats committed by reserved Stage A blocks (pH lane, canonical-L dispatch priority)
        and write the calibration receipt (trex.proton.tau_calibration). Called by
        ``maintain`` (repeats are committed work and drain like L).
        Lane failures are reported, never raised into the core loop."""
        if not self.config.get("proton"):
            return None
        from ..proton.tau_calibration import service
        try:
            return service(self)
        except Exception as exc:  # noqa: BLE001
            print(f"[ph_tau] {type(exc).__name__}: {exc}; core campaign continues", flush=True)
            return {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:500]}

    def calibration_outstanding(self, state=None) -> list[str]:
        """Admitted tau-calibration repeats not yet terminal (the stop/drain exit waits for them)."""
        from ..proton.tau_calibration import outstanding
        return outstanding(state if state is not None else self.ledger._read_view())

    def service_evaluator_canary(self, now: float | None = None):
        """Request a canary when the evaluator-outage rule degraded the evaluator and no admitted L can restore it."""
        state = self.ledger._read_view()
        if state["evaluator_health"] != "degraded":
            return None
        source = getattr(self, "qualification_canary_input", None)
        if source is None:
            return {"status": "unavailable", "reason": "no_frozen_input_for_canary"}
        policy = canary_policy(self.config)
        clock = time.time() if now is None else now
        if clock >= state.get('allocation_deadline_epoch', float('inf')) or state.get('allocation_closed_at') is not None:
            return {'status': 'unavailable', 'reason': 'allocation_deadline_reached'}
        from .tranches import ReservationRejected
        try:
            result = self.ledger.request_evaluator_canary(canary_input=source, min_interval_s=policy["min_interval_s"],
                                                          max_per_outage=policy["max_per_outage"], now=now)
        except ReservationRejected as exc:
            return {'status': 'waiting', 'reason': 'canary_budget_unavailable', 'detail': str(exc)}
        if result.get("status") == "queued":
            print(f"[evaluator_canary] queued {result['canary_id']} (evaluator degraded, no admitted L left)", flush=True)
        return result

    # ------------------------------------------------------------------
    # Typed wait state instead of a controller exception
    # ------------------------------------------------------------------

    def wait_state(self, *, busy: bool, pending: list, provider_exhausted: bool = False) -> dict | None:
        """Why the campaign cannot plan or dispatch now, with the action that resolves it.

        Returns None while there is running or queued work. The controller
        records the state and keeps polling (reaping, L/observation drain,
        canary, operator receipts) rather than ending the campaign."""
        if busy or pending:
            return None
        from .tranches import drain_complete
        state = self.ledger._read_view()
        barrier = self.ledger._barrier(state)
        # With nothing busy and nothing queued, outstanding committed L is a
        # genuine stall an operator resolves (held attempt, unstarted round), so the
        # typed wait state keeps the drain terms as well as the safety terms. It only
        # records a diagnosis; it never gates planning.
        if drain_complete(barrier) and not provider_exhausted:
            return None
        reasons = []
        if state["evaluator_health"] != "healthy":
            canaries = [c for c in state.get("evaluator_canaries", {}).values()
                        if c["created_at"] >= (state.get("evaluator_degraded") or {}).get("since", 0.)]
            reasons.append({"kind": "evaluator_outage", "health": state["evaluator_health"],
                            "canaries_this_outage": len(canaries),
                            "action": "automatic canary within the shared budget/deadline; inspect frozen input/runtime if unavailable"})
        if barrier.get("blocking_overruns"):
            reasons.append({"kind": "lease_overrun_unacknowledged", "keys": barrier["blocking_overruns"][:8],
                            "action": "operator: scripts/tranche_operator.py ack-overrun"})
        held = [oid for oid, o in state["obligations"].items() if o["status"] in {"held", "running"}]
        if held:
            reasons.append({"kind": "L_attempt_unresolved", "obligation_ids": held[:8],
                            "action": "operator: resolve-held (process absence proven by fencing)"})
        if barrier["unquarantined_incomplete_ids"]:
            reasons.append({"kind": "incomplete_L_awaiting_quarantine", "count": len(barrier["unquarantined_incomplete_ids"]),
                            "action": "automatic quarantine once the evaluator is healthy; operator quarantine"})
        if barrier["blocking_observation_ids"]:
            reasons.append({"kind": "blocking_observation_unresolved", "observation_ids": barrier["blocking_observation_ids"][:8],
                            "action": "operator: resolve-observation-held / quarantine"})
        claimed = [b for b, x in state["batches"].items() if x["dispatch_state"] == "claimed" and not x["batch_sealed"]]
        if claimed:
            reasons.append({"kind": "claimed_generation_unresolved", "batch_ids": claimed[:8],
                            "action": "operator: release-claimed"})
        if barrier["open_round_ids"] and not reasons:
            reasons.append({"kind": "open_round", "round_ids": barrier["open_round_ids"][:8],
                            "action": "await native finals"})
        if provider_exhausted:
            reasons.append({"kind": "provider_authority_exhausted", "action": "no further planning; operator decision"})
        return {"schema": "trex.tranche-wait-state.v1", "state": "waiting_for_resolution",
                "ledger_revision": state["revision"], "reasons": reasons,
                "meaning": "No running or queued work; the controller keeps polling instead of ending the campaign."}

    def record_wait_state(self, wait: dict | None) -> bool:
        """Persist the current wait state when it changes; True if it changed."""
        path = self.archive.root / "tranche_wait_state.json"
        body = None if wait is None else {k: v for k, v in wait.items() if k != "ledger_revision"}
        previous = getattr(self, "_last_wait", "unset")
        if body == previous:
            return False
        self._last_wait = body
        atomic_json(path, {"recorded_at": time.time(), "wait": wait})
        if wait is not None:
            print("[tranche_wait] " + "; ".join(f"{r['kind']} -> {r['action']}" for r in wait["reasons"]), flush=True)
        return True

    def service_proton_preparation(self):
        """Advance or start one charged Stage A center preparation.

        Only for adaptive campaigns with a pH lane; ``trex.proton.preparation``
        decides (``proton.auto_prepare_stage_a``, lane gate, budget). Lane
        failures are reported, never raised into the core loop.
        """
        if not self.config.get("proton") or not self.adaptive:
            return None
        from ..proton.preparation import service
        try:
            result = service(self)
        except Exception as exc:  # noqa: BLE001
            result = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
            print(f"[proton_preparation] {result['reason']}; core campaign continues", flush=True)
        if result.get("status") == "launched":
            print(f"[proton_preparation] launched {result.get('job_id')} parent={result.get('parent_key')} "
                  f"families={result.get('families')}", flush=True)
        return result

    @staticmethod
    def measured_eligible_parents(supply: dict) -> int | None:
        """Return the measured PH-admissible parent count, or None when unknown.

        ``pilot_budget.status == "no_eligible_parent"`` alone is never a measured zero:
        it is also reported when admission raised and the count is unknown.
        """
        entry = ((supply or {}).get("supply_summary") or {}).get("PH_admissible_parents")
        if not isinstance(entry, dict) or entry.get("status") != "measured":
            return None
        value = entry.get("value")
        return value if type(value) is int and value >= 0 else None

    @staticmethod
    def pending_numeric_tier_parents(supply: dict) -> int | None:
        """Release of a protected pH reservation: pending parent admissions, or None if unknown.

        Combine the measured review-required count with incomplete numeric-tier
        admissions. Missing counts remain unknown, so they cannot release a budget.
        """
        entry = ((supply or {}).get("supply_summary") or {}).get("PH_admissible_parents")
        if not isinstance(entry, dict) or entry.get("status") != "measured":
            return None
        by_status = entry.get("by_admission_status")
        awaiting = by_status.get("review_required", 0) if isinstance(by_status, dict) else None
        admissions = supply.get("admissions")
        if type(awaiting) is not int or not isinstance(admissions, list):
            return None
        tiered = sum(1 for a in admissions if isinstance(a, dict) and a.get("tier") in {"PH-P0", "PH-P1", "PH-P2"}
                     and a.get("status") in {"review_required", "incomplete"})
        return max(awaiting, tiered)

    def lane_unavailability(self, cap, supply):
        """Class of a lane-level pH unavailability, or None when the lane is usable.

        ``configuration``: no capability configured, a qualification status this
        mode does not allow, or a capability typed ``configuration`` (plugin not
        loaded): it cannot become available without a configuration change.
        ``recoverable``: the Proton registry projection says ``unavailable`` or the
        capability is unavailable for drift/integrity/backend reasons; it may
        return once files or runtime are restored. A merely non-executable lane
        (no registered plan yet) is not lane-level unavailability.
        """
        allowed = {"qualified", *({"qualification_only"} if self.config["mode"] == "adaptive_qualification" else ())}
        if cap is None:
            return {"class": "configuration", "detail": "capability_not_configured"}
        from ..qualification.policy import required
        if not required(self.config):
            allowed.add("not_requested")
        status = cap.get("qualification_status")
        if cap.get("unavailable_class") == "configuration" or (status is not None and status not in allowed):
            return {"class": "configuration", "detail": cap.get("unavailable_reason") or f"qualification_status={status}"}
        if supply.get("lane_status") == "unavailable" or cap.get("availability") == "unavailable":
            reasons = list(supply.get("lane_reasons") or [])
            if cap.get("availability") == "unavailable":
                reasons.append(str(cap.get("unavailable_reason") or "capability_unavailable"))
            return {"class": "recoverable", "detail": "; ".join(reasons) or "lane_unavailable", "reasons": reasons}
        if status is None:
            return {"class": "configuration", "detail": "capability_without_qualification_status"}
        return None

    def ph_lane_exhausted(self, state) -> dict | None:
        """Why the pH lane can admit no further paired block, or None while it still can.

        Evaluated only when no pH work is in flight (``_ph_commitment`` zero: no unsettled paired
        block, unfilled pH round, pending pH L/observation/calibration or reserved preparation
        job), so neither ground below can change back:
        * budget: the remaining pH GPU or CPU reservation cannot cover the cheapest complete block
          (frozen ``proton.pilot_block_caps`` + mandatory L + its calibration repeats if the panel
          is active), i.e. the reservation preflight would refuse every block;
        * caps: the frozen Stage caps (``budget.stage_admission``) refuse a block of a
          new parent and every (ledger parent, family) not yet reserved, except families whose
          preparation failed terminally under the current Proton source; Stage B families count
          only when Stage B preparation is enabled.
        No new threshold: a lane that could still run a block (e.g. an idle lane with an eligible
        parent) is never exhausted.
        """
        from .tranches import EPS, _ph_commitment, _ph_usage
        commitment = _ph_commitment(state)
        if commitment["gpu_h"] > EPS or commitment["cpu_core_h"] > EPS:
            return None
        caps = (self.config.get("proton") or {}).get("pilot_block_caps") or {}
        numeric = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
        if numeric(caps.get("native_gpu_h")) and numeric(caps.get("native_cpu_core_h")):
            from ..proton.budget import per_block_commitment
            from ..proton.tau_calibration import panel_commitment_rule
            block = per_block_commitment(state, native_gpu_cap_h=caps["native_gpu_h"],
                                         native_cpu_cap_core_h=caps["native_cpu_core_h"])
            panel = panel_commitment_rule(state)
            calibration = panel["per_block_gpu_h"] if panel else 0.
            need = {"gpu_h": block["gpu_h"] + calibration,
                    "cpu_core_h": block["cpu_core_h"] + calibration * state["ph_L_cpu_threads"]}
            usage, limits = _ph_usage(state), state["ph_limits"]
            remaining = {k: limits[k] - usage[k] for k in ("gpu_h", "cpu_core_h")}
            if any(need[k] > remaining[k] + EPS for k in need):
                return {"basis": "budget", "remaining_ph": remaining, "cheapest_block_commitment": need}
        from ..proton.budget import ledger_stage_a_blocks, stage_admission
        from ..proton.contracts import STAGE_A_FAMILIES, STAGE_B_FAMILIES
        from ..proton.preparation import stage_b_mode, terminal_family_failures
        if stage_admission(state, {"origin_parent_key": "ph2:new_parent", "family": STAGE_A_FAMILIES[0]})["allowed"]:
            return None
        parents = sorted(ledger_stage_a_blocks(state))
        families = list(STAGE_A_FAMILIES) + (list(STAGE_B_FAMILIES) if stage_b_mode(self.config)["enabled"] else [])
        terminal = terminal_family_failures(self)
        for parent in parents:
            for family in families:
                if ((parent, family) not in terminal
                        and stage_admission(state, {"origin_parent_key": parent, "family": family})["allowed"]):
                    return None
        return {"basis": "stage_caps", "stage_A_parents": len(parents), "families_checked": families,
                "terminal_preparation_failures": sorted(f"{p}:{f}" for p, f in terminal if p in parents)}

    def review_ph_reservation(self, context, *, now: float | None = None):
        """Release unused reservations for explicitly configured protected pH budgets.

        Shared campaign budgets bypass this path. The release settings distinguish
        persistent lane failures, measured absence of eligible/pending parents and
        exhausted paired work. Missing evidence never establishes a measured zero.
        The ledger owns resource charges and release state.
        """
        proton = self.config.get("proton")
        state = self.ledger.read()
        from .tranches import shared_goal_budget
        if shared_goal_budget(state.get("ph_limits")):
            return None  # no protected goal allocation to reclaim or close
        if not proton or not state.get("ph_limits") or state.get("ph_reservation_release"):
            return None
        now = time.time() if now is None else float(now)
        family = "proton_pottsmpnn_redesign"
        cap = context["capabilities"].get(family)
        supply = context.get("parent_supply") or {}
        eligible = self.measured_eligible_parents(supply)
        after = proton.get("release_unused_if_no_eligible_parent_after_gpu_h")
        after_s = proton.get("release_on_lane_unavailable_after_s")
        unavailable = self.lane_unavailability(cap, supply)
        recoverable = unavailable is not None and unavailable["class"] == "recoverable"
        episode = state.get("ph_lane_unavailable")
        gap = proton.get("release_on_lane_unavailable_max_gap_s")
        if gap is None and after_s is not None:
            gap = max(after_s / 4., 1.)  # >= ~4 sampled observations per persistence window
        if recoverable or episode is not None:
            # Every sampled review extends (or, after an unobserved gap, restarts) the episode.
            episode = self.ledger.observe_ph_lane(unavailable=recoverable, at=now, max_gap_s=gap,
                                                  reasons=unavailable.get("reasons", []) if recoverable else ())
        reason, persisted_s = None, None
        pending_parents = self.pending_numeric_tier_parents(supply)
        if unavailable is not None and unavailable["class"] == "configuration":
            reason = "lane_unavailable"
        elif recoverable:
            persisted_s = (episode.get("last_observed_at", now) - episode["since"]) if episode else 0.
            if after_s is not None and persisted_s >= after_s:
                reason = "lane_unavailable"  # persisted beyond the configured duration
        elif (eligible == 0 and pending_parents == 0 and not context.get("proton_plans")
              and after is not None and state["spent_gpu_h"] >= after):
            # Release only under explicit timing and measured absence of pending parents.
            reason = "no_eligible_parent"
        exhausted = None
        if reason is None and unavailable is None:
            exhausted = self.ph_lane_exhausted(state)
            if exhausted is not None:
                reason = "lane_exhausted"
        if reason is None:
            return None
        evidence = {"reason": reason, "capability": cap, "plans": len(context.get("proton_plans", [])),
                    **({"lane_exhausted": exhausted} if exhausted is not None else {}),
                    "lane_status": supply.get("lane_status"), "lane_reasons": supply.get("lane_reasons"),
                    "lane_unavailability": unavailable, "unavailable_since": episode["since"] if episode else None,
                    "unavailable_persisted_s": persisted_s, "release_on_lane_unavailable_after_s": after_s,
                    "PH_admissible_parents": eligible, "pending_numeric_tier_parents": pending_parents,
                    "unavailable_max_gap_s": gap,
                    "pilot_budget_status": (supply.get("pilot_budget") or {}).get("status"),
                    "admission_snapshot_id": supply.get("admission_snapshot_id"),
                    "release_threshold_gpu_h": after, "spent_gpu_h": state["spent_gpu_h"],
                    "ledger_revision": state["revision"], "snapshot_id": context["snapshot_id"]}
        return self.ledger.release_ph_reservation(request_id=f"ph_release:{reason}", reason=reason,
                                                  evidence_sha256=digest(evidence))

    def assert_recovery_settled(self):
        """Call after existing worker fencing/receipt salvage and before dispatch.

        A claimed launch without a matching end/process receipt is unresolved,
        not evidence that nothing ran. Stop and expose it rather than resetting
        claims, silently losing charges, or waiting until the allocation expires.
        Operator commands resolve every case (``resolve-held`` for a running or
        held L once fencing proves process absence, ``release-claimed``).
        Advisory observations and evaluator canaries never block a restart
        (``recover_auxiliary_attempts``).
        """
        state = self.ledger.read()
        evaluations = [oid for oid, obs in state["obligations"].items() if obs["status"] in {"running", "held"}]
        generations = [bid for bid, batch in state["batches"].items()
                       if batch["dispatch_state"] == "claimed" and not batch["batch_sealed"]]
        if evaluations or generations:
            raise RuntimeError(f"Unresolved dispatch claims require matching recovery receipts: generations={generations}, evaluations={evaluations}")

    def recover_auxiliary_attempts(self) -> dict:
        """Restart path for work that must not block the campaign.

        After worker fencing and receipt salvage, an advisory observation attempt
        still ``running`` or ``held`` has no receipt. When its recorded process
        is proven gone on this node, it is closed charged its full attempt cap
        (absence of measurement, like an unresolved canary), so its reservation does
        not stay blocked. The controller lost it through its own restart, so
        it is an administrative interrupt: queued again without consuming an
        attempt. Otherwise (alive, another node, no
        acknowledged process) a running attempt is moved to ``held`` (never
        duplicated; the operator resolves it with ``resolve-observation-held``).
        An unresolved evaluator canary is closed as failed and charged its full
        L cap (accounting-only work; absence of measurement)."""
        from ..observations import ledger as observation_ledger
        state = self.ledger.read()
        held, closed_observations = [], []
        for oid, record in observation_ledger.records(state).items():
            if record["status"] not in {"running", "held"} or not record["attempts"]:
                continue
            attempt = record["attempts"][-1]
            absence = recorded_process_absence(attempt.get("process"))
            if absence is not None:
                observation_ledger.finish(self.ledger, oid, token=attempt["token"],
                                          cumulative_gpu_h=record["attempt_cap_gpu_h"],
                                          failure_reason=f"restart_unresolved_observation_charged_cap: {absence}",
                                          failure_class="administrative_interrupt")
                closed_observations.append(oid)
            elif record["status"] == "running":
                observation_ledger.hold(self.ledger, oid, reason="restart: running observation attempt without receipt")
                held.append(oid)
        closed = []
        for cid, canary in state.get("evaluator_canaries", {}).items():
            if canary["status"] in {"running", "held"} and canary["attempts"]:
                self.ledger.finish_canary(cid, token=canary["attempts"][-1]["token"],
                                          cumulative_gpu_h=state["L_cap_gpu_h"], verified=False,
                                          reason="restart_unresolved_canary_charged_cap")
                closed.append(cid)
        if held or closed or closed_observations:
            print(f"[recovery] held observation attempts={held}; closed observation attempts="
                  f"{closed_observations}; closed canaries={closed}", flush=True)
        return {"held_observations": held, "closed_observations": closed_observations, "closed_canaries": closed}

    def finalized_worker_cost(self, candidate):
        """Return an already committed worker cost, or None for unsatisfied work."""
        state = self.ledger.read()
        oid = candidate.config_delta.get("tranche_obligation_id")
        if candidate.config_delta.get("evaluator_canary_id"):
            canary = state.get("evaluator_canaries", {}).get(candidate.config_delta["evaluator_canary_id"]) or {}
            attempts = canary.get("attempts", [])
            return attempts[-1]["charged_gpu_h"] if attempts and attempts[-1].get("finish_sha256") else None
        if candidate.config_delta.get("observation_id"):
            from ..observations.ledger import records as observation_records
            attempts = observation_records(state)[candidate.config_delta["observation_id"]]["attempts"]
            index = candidate.config_delta["attempt"] - 1
            if 0 <= index < len(attempts) and attempts[index].get("finish_sha256"):
                return attempts[index]["charged_gpu_h"]
            return None
        if oid:
            attempts = state["obligations"][oid]["attempts"]
            index = candidate.config_delta["attempt"] - 1
            if 0 <= index < len(attempts) and attempts[index].get("finish_sha256"):
                return attempts[index]["charged_gpu_h"]
        else:
            batch = state["batches"][candidate.candidate_id]
            if batch["batch_sealed"]:
                if batch.get('native_resource') == 'cpu':
                    return batch['charged_cpu_core_h'] / batch['native_cpu_threads']
                return batch["charged_gpu_h"]
        return None

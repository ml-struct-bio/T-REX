"""Tolerance (tau) calibration receipts and the prospective freeze manifest.

Two layers are kept separate; they are never summed or converted into tau by
a formula:

* ``sigma_eval``: the *same* canonical input/pose/target/weights/settings
  re-evaluated with the pre-specified evaluator seeds [0, 1, 2]; per-axis
  mean, sample SD (ddof=1) and all values. Zero spread means the protocol is
  seed-invariant (e.g. dropout off), not that the predictor is accurate.
* ``Delta_redesign``: parent vs its matched lambda0 redesign on the same seed
  set; includes a real sequence effect, so it is not evaluator noise and is
  not an automatic allowance for deterioration.

tau itself is an explicit operational tolerance chosen by a reviewer and bound
in a freeze manifest. The manifest is bound in the campaign ledger in the same
transaction that unblinds the lambda>0 L results (``trex.proton.blinding``);
its temporal status (prospective/retrospective) is derived from the ledger
facts, never from the manifest's own claim. Expansion is enabled only
by a verified, ledger-bound frozen manifest (and, for a retrospective one, only
by an explicit opt-in).
"""
from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

from ..af2_observation import file_sha256
from ..identity import atomic_json, digest, exclusive_lock, require_digest

EVALUATOR_SEEDS = (0, 1, 2)
TAU_AXES = ("pLDDT", "ipTM", "scRMSD")
RECORDED_AXES = ("pLDDT", "ipTM", "scRMSD", "iPAE")
PARENT_RELATIVE_REFERENCE = "canonical_L_evaluator_seed_0"
RECEIPT_SCHEMA = "trex.proton-tau-calibration.v1"
FREEZE_SCHEMA = "trex.proton-tau-freeze.v1"
# Typed reasons a frozen manifest/receipt cannot enable expansion (tau_status ``failure``):
#   integrity          unreadable, changed or self-inconsistent manifest/receipt
#   unbound_or_legacy  frozen without a required binding (no evaluator/target binding, lambda0
#                      controls not archive-resolved, absolute floor not STRUCTURAL_FLOOR)
#   foreign_scope      bound to another observation/solver/evaluator/target profile
TAU_FAILURE_KINDS = ("integrity", "unbound_or_legacy", "foreign_scope")


class TauEvidenceRejected(ValueError):
    """A calibration receipt or freeze manifest refused for a typed ``kind``."""

    def __init__(self, kind: str, message: str):
        if kind not in TAU_FAILURE_KINDS:
            raise ValueError(f"Unknown tau failure kind: {kind}")
        super().__init__(message)
        self.kind = kind


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _axis_summary(values):
    if len(values) < 2 or not all(_finite(v) for v in values):
        raise ValueError("Axis summary needs at least two finite values")
    return {"values": list(values), "n": len(values), "mean": statistics.fmean(values),
            "sample_sd_ddof1": statistics.stdev(values),
            "all_equal": all(v == values[0] for v in values)}


def _check_observation(obs):
    if not {"seed", "identity", "metrics", "ref"} <= set(obs):
        raise ValueError("Calibration observation needs seed, identity, metrics and receipt ref")
    if type(obs["seed"]) is not int:
        raise ValueError("Evaluator seed must be an integer")
    for axis in TAU_AXES:
        if not _finite(obs["metrics"].get(axis)):
            raise ValueError("Calibration observation lacks a finite gated axis")
    if obs["metrics"].get("iPAE") is not None and not _finite(obs["metrics"]["iPAE"]):
        raise ValueError("Nonfinite recorded iPAE")


def sigma_eval_entry(label: str, observations: list[dict]) -> dict:
    """Repeated evaluation of one identical input; only the evaluator seed differs."""
    for obs in observations:
        _check_observation(obs)
    seeds = sorted(o["seed"] for o in observations)
    if seeds != list(EVALUATOR_SEEDS):
        raise ValueError("sigma_eval requires exactly the pre-specified evaluator seeds [0, 1, 2]")
    identities = {digest(o["identity"]) for o in observations}
    if len(identities) != 1 or "seed" in observations[0]["identity"]:
        raise ValueError("sigma_eval inputs differ beyond the evaluator seed")
    ordered = sorted(observations, key=lambda o: o["seed"])
    axes = {}
    for axis in RECORDED_AXES:
        values = [o["metrics"].get(axis) for o in ordered]
        if axis == "iPAE" and any(v is None for v in values):
            axes[axis] = {"status": "unavailable", "role": "recorded_not_gating"}
            continue
        axes[axis] = _axis_summary(values)
    return {"label": label, "input_identity_sha256": identities.pop(), "seeds": list(EVALUATOR_SEEDS),
            "observation_refs": [o["ref"] for o in ordered], "axes": axes}


RESOLUTION = "archive_rows_v1"
RESOLVED_ARM_FIELDS = ("lambda", "solver_seed", "comparison_group_id", "design_key", "molecule_key",
                       "input_sha256", "source_ref", "native_receipt_sha256", "parent_registration_id",
                       "parent_molecule_key", "parent_input_sha256", "resolution")


def _float_or_none(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def resolve_control_arm(archive_root, *, design_key: str, ledger_state: dict, archive_results, origin: str) -> dict:
    """Resolve a claimed lambda0 control against archive rows.

    The arm is never self-declared: its lambda, solver seed and group come from
    the archived native Proton row of ``design_key`` (and the design key must be
    the frozen arm key of that group/arm); its molecule comes from the archived
    canonical sequence and native receipt; its evaluated input from the paired
    ledger row; its parent from the hash-bound parent registration that the
    group's registered plan names.
    """
    from ..identity import RecordRef, molecule_key
    from ..schemas import to_jsonable
    from .adapter import FAMILY
    from .cache import checked_json
    from .contracts import arm_key
    require_digest(design_key)
    natives = [r for r in archive_results if getattr(r, "method_family", None) == FAMILY
               and (getattr(r, "bins", None) or {}).get("proton_design_key") == design_key
               and r.bins.get("proton_arm_status", "complete") == "complete"]
    if len(natives) != 1:
        raise ValueError("Control design key does not resolve to exactly one archived native Proton arm")
    native = natives[0]
    bins, artifacts = native.bins, native.artifacts
    group = require_digest(bins.get("comparison_group_id"))
    if _float_or_none(bins.get("proton_lambda")) != 0.0:
        raise ValueError("Archived control arm is not lambda0 (proton_lambda)")
    try:
        seed = int(bins.get("proton_solver_seed"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Archived control arm lacks an integer solver seed") from exc
    if arm_key(group, {"lambda": 0.0, "solver_seed": seed}) != design_key:
        raise ValueError("Design key is not the frozen lambda0 arm of its comparison group")
    receipt = checked_json(artifacts["proton_receipt"], artifacts["proton_receipt_sha256"])
    control_molecule = molecule_key(bins["binder_sequence"])
    if (receipt.get("design_key") != design_key or receipt.get("comparison_group_id") != group
            or receipt.get("lambda") != 0 or receipt.get("solver_seed") != seed
            or receipt.get("status") != "complete" or receipt.get("molecule_key") != control_molecule
            or receipt.get("canonical_sequence") != bins["binder_sequence"]):
        raise ValueError("Native control receipt disagrees with its archived row")
    registration = checked_json(artifacts["parent_registration"], artifacts["parent_registration_sha256"])
    plan = json.loads((Path(archive_root) / "proton_registry" / "plans" / f"{group}.json").read_text())
    if plan.get("comparison_group_id") != group or plan.get("parent_id") != registration.get("registration_id"):
        raise ValueError("Control group's registered plan names another parent")
    parent_molecule = require_digest((registration.get("identity") or {}).get("molecule_key"))
    parent_input = require_digest((registration.get("frozen_parent") or {}).get("sha256"))
    source_ref = RecordRef(origin, "result", native.result_id, digest(to_jsonable(native))).to_dict()
    finals = [row for batch in ledger_state.get("batches", {}).values()
              if batch.get("admission_mode") == "paired_block" and batch.get("paired_group_id") == group
              for row in batch.get("final_rows", []) if row.get("design_key") == design_key]
    if len(finals) != 1 or finals[0].get("source_ref") != source_ref:
        raise ValueError("Control arm has no unique paired ledger row bound to its archived native row")
    if finals[0].get("molecule_key") != control_molecule:
        raise ValueError("Paired ledger row molecule differs from the archived control sequence")
    return {"lambda": 0, "solver_seed": seed, "comparison_group_id": group, "design_key": design_key,
            "molecule_key": control_molecule, "input_sha256": require_digest(finals[0]["frozen_input"]["file_sha256"]),
            "source_ref": source_ref, "native_receipt_sha256": artifacts["proton_receipt_sha256"],
            "parent_registration_id": registration["registration_id"], "parent_molecule_key": parent_molecule,
            "parent_input_sha256": parent_input, "resolution": RESOLUTION}


def delta_redesign_entry(label: str, parent: list[dict], control: list[dict], *, control_arm: dict) -> dict:
    """Parent vs its matched lambda0 redesign, same seed set and profile.

    ``control_arm`` must be the archive resolution of the control
    (``resolve_control_arm``); the observations must be of exactly that control
    molecule/input and of that arm's parent molecule/input.
    """
    if control_arm.get("lambda") != 0:
        raise ValueError("Delta_redesign uses only matched lambda0 redesigns, never lambda>0")
    if control_arm.get("resolution") != RESOLUTION or any(k not in control_arm for k in RESOLVED_ARM_FIELDS):
        raise ValueError("Delta_redesign control arm must be resolved from archive rows, not self-declared")
    for obs in parent + control:
        _check_observation(obs)
    for role, rows, molecule, input_sha in (
            ("lambda0 control", control, control_arm["molecule_key"], control_arm["input_sha256"]),
            ("parent", parent, control_arm["parent_molecule_key"], control_arm["parent_input_sha256"])):
        if any(o["identity"].get("molecule_key") != molecule or o["identity"].get("input_sha256") != input_sha
               for o in rows):
            raise ValueError(f"Delta_redesign {role} observations are not of the archive-resolved molecule/input")
    by_seed = {}
    for role, rows in (("parent", parent), ("control", control)):
        seeds = sorted(o["seed"] for o in rows)
        if seeds != list(EVALUATOR_SEEDS):
            raise ValueError("Delta_redesign requires the same evaluator seed set for parent and lambda0")
        if len({digest(o["identity"]) for o in rows}) != 1:
            raise ValueError("Delta_redesign rows of one molecule differ beyond the seed")
        for o in rows:
            by_seed.setdefault(o["seed"], {})[role] = o
    profile_keys = {"observation_profile", "evaluator_profile_sha256", "target_profile_sha256"}
    p_id, c_id = parent[0]["identity"], control[0]["identity"]
    if any(p_id.get(k) != c_id.get(k) for k in profile_keys) or any(p_id.get(k) is None for k in profile_keys):
        raise ValueError("Parent and lambda0 control must share the evaluator/target/observation profile")
    if p_id.get("molecule_key") == c_id.get("molecule_key"):
        raise ValueError("lambda0 control is the parent molecule; no redesign effect to measure")
    axes = {}
    for axis in RECORDED_AXES:
        per_seed = {}
        for seed in EVALUATOR_SEEDS:
            pv, cv = by_seed[seed]["parent"]["metrics"].get(axis), by_seed[seed]["control"]["metrics"].get(axis)
            per_seed[seed] = None if pv is None or cv is None else cv - pv
        if any(v is None for v in per_seed.values()):
            axes[axis] = {"status": "unavailable", "role": "recorded_not_gating"}
            continue
        values = [per_seed[s] for s in EVALUATOR_SEEDS]
        axes[axis] = {**_axis_summary(values), "per_seed_delta": {str(s): per_seed[s] for s in EVALUATOR_SEEDS},
                      "parent_relative_seed0_delta": per_seed[0]}
    return {"label": label, "comparison_group_id": control_arm.get("comparison_group_id"),
            "control_design_key": control_arm.get("design_key"), "solver_seed": control_arm.get("solver_seed"),
            "parent_refs": [o["ref"] for o in sorted(parent, key=lambda o: o["seed"])],
            "control_refs": [o["ref"] for o in sorted(control, key=lambda o: o["seed"])],
            "control_arm_resolution": {k: control_arm[k] for k in RESOLVED_ARM_FIELDS},
            "axes": axes, "interpretation": "observed sequence-redesign change; not evaluator noise"}


def calibration_receipt(*, sigma_eval: list[dict], delta_redesign: list[dict], observation_profile: str,
                        evaluator_profile_sha256: str, target_profile_sha256: str, solver_profile_sha256: str,
                        panel_manifest: dict, cost: dict) -> dict:
    """Bind the pre-specified original/lambda0 panel. No tau is computed here."""
    for value in (evaluator_profile_sha256, target_profile_sha256, solver_profile_sha256):
        require_digest(value)
    if not sigma_eval or not delta_redesign:
        raise ValueError("Calibration needs both sigma_eval and Delta_redesign entries")
    if panel_manifest.get("lambda_positive_included") is not False:
        raise ValueError("Calibration panel must exclude lambda>0 outcomes")
    _check_resolved_delta(delta_redesign)
    informative = {}
    for axis in TAU_AXES:
        informative[axis] = any(not e["axes"][axis]["all_equal"] for e in sigma_eval)
    receipt = {"schema": RECEIPT_SCHEMA, "observation_profile": observation_profile,
               "evaluator_profile_sha256": evaluator_profile_sha256,
               "target_profile_sha256": target_profile_sha256,
               "solver_profile_sha256": solver_profile_sha256,
               "evaluator_seeds": list(EVALUATOR_SEEDS), "sd_definition": "sample_sd_ddof1",
               "aggregate": "per_seed_values_with_mean_and_sample_sd",
               "parent_relative_reference": PARENT_RELATIVE_REFERENCE,
               "sigma_eval": sigma_eval, "Delta_redesign": delta_redesign,
               "seed_variability_informative": any(informative.values()),
               "per_axis_seed_variability_informative": informative,
               "zero_sigma_interpretation": ("seed-invariant protocol under this panel; not predictor accuracy. "
                                             "tau rationale must rest on lambda0 change, absolute floors and an "
                                             "explicit allowed deterioration"),
               "panel_manifest": panel_manifest, "cost": cost,
               "control_arm_resolution": RESOLUTION, "lambda_positive_verified_absent": True,
               "layers_summed": False, "tau": None,
               "experimental_pH_selectivity": "unmeasured"}
    receipt["receipt_id"] = digest(receipt)
    return receipt


def _check_resolved_delta(entries) -> None:
    """Every lambda0 control of the panel is archive-resolved, never declared."""
    for entry in entries:
        arm = entry.get("control_arm_resolution") or {}
        if (arm.get("resolution") != RESOLUTION or arm.get("lambda") != 0
                or any(k not in arm for k in RESOLVED_ARM_FIELDS)
                or arm.get("design_key") != entry.get("control_design_key")):
            raise TauEvidenceRejected("unbound_or_legacy",
                                      "Delta_redesign entry lacks an archive-resolved lambda0 control arm")


def verify_receipt(receipt: dict) -> dict:
    body = {k: v for k, v in receipt.items() if k != "receipt_id"}
    if receipt.get("schema") != RECEIPT_SCHEMA or digest(body) != receipt.get("receipt_id"):
        raise TauEvidenceRejected("integrity", "Calibration receipt identity mismatch")
    if receipt["tau"] is not None or receipt["layers_summed"] is not False:
        raise TauEvidenceRejected("integrity", "Calibration receipt must not derive tau")
    if receipt["evaluator_seeds"] != list(EVALUATOR_SEEDS):
        raise TauEvidenceRejected("unbound_or_legacy", "Calibration evaluator seed panel changed")
    if receipt.get("control_arm_resolution") != RESOLUTION:
        raise TauEvidenceRejected("unbound_or_legacy", "Calibration receipt predates archive-resolved lambda0 controls")
    _check_resolved_delta(receipt["Delta_redesign"])
    return receipt


def tau_root(archive_root: Path) -> Path:
    return Path(archive_root) / "proton_registry" / "tau"


VOLATILE_MANIFEST_FIELDS = ("frozen_at_unix", "manifest_id", "ledger_binding", "ledger_revision",
                            "blinding_status_before_freeze")


def freeze_tau(archive_root: Path, *, ledger, receipt_path: Path, tau: dict, rationale: str, reviewer: str,
               archive_results, absolute_floor: dict, evaluator_profile_sha256: str,
               target_profile_sha256: str, origin: str, allow_retrospective: bool = False,
               observation_profile: str | None = None, solver_profile_sha256: str | None = None) -> dict:
    """Write the single, immutable freeze manifest and bind it in the campaign ledger.

    The archive's own evaluator and target profile digests are bound and
    must equal the calibration receipt's; every lambda0 control is re-resolved
    against the archive rows/ledger now; the absolute floor is the single
    ``retention.STRUCTURAL_FLOOR``. One ledger transaction (``ph_tau_freeze``)
    re-checks that no lambda>0 L result was visible, writes the manifest,
    records its SHA256 and unblinds the withheld lambda>0 results.
    A freeze that cannot be prospective is refused unless the caller passes
    ``allow_retrospective=True`` (recorded as retrospective; expansion stays
    disabled unless ``proton.allow_retrospective_tau``).

    ``observation_profile``/``solver_profile_sha256`` (the
    archive's, from its controller config; the operator CLI always passes them) must
    equal the receipt's before anything permanent is written: a foreign-scope freeze
    would otherwise bind a manifest that ``tau_status`` can never accept.
    """
    from .blinding import SECTION, TauFreezeRefused, bind_freeze, exposures, status_of
    from .retention import STRUCTURAL_FLOOR
    if type(allow_retrospective) is not bool:
        raise ValueError("Retrospective freeze must be an explicit boolean")
    receipt = verify_receipt(json.loads(Path(receipt_path).read_text()))
    if set(tau) != set(TAU_AXES) or any(not _finite(v) or v < 0 for v in tau.values()):
        raise ValueError("Explicit finite nonnegative per-axis tau required")
    if not isinstance(rationale, str) or len(rationale.strip()) < 20 or not isinstance(reviewer, str) or not reviewer:
        raise ValueError("tau requires an explicit reviewer and written selection rationale")
    if (require_digest(evaluator_profile_sha256) != receipt["evaluator_profile_sha256"]
            or require_digest(target_profile_sha256) != receipt["target_profile_sha256"]):
        raise ValueError("Calibration receipt belongs to another evaluator/target profile than this archive")
    if observation_profile is not None and receipt["observation_profile"] != observation_profile:
        raise ValueError(f"Calibration receipt observation profile {receipt['observation_profile']!r} is not this "
                         f"archive's {observation_profile!r}")
    if solver_profile_sha256 is not None and receipt["solver_profile_sha256"] != require_digest(solver_profile_sha256):
        raise ValueError("Calibration receipt belongs to another Proton solver profile than this archive")
    if absolute_floor != STRUCTURAL_FLOOR:
        raise ValueError("Absolute floor must be the frozen structural floor (retention.STRUCTURAL_FLOOR)")
    state = ledger.read()
    if (state.get(SECTION) or {}).get("freeze") is not None:
        raise TauFreezeRefused("tau is already frozen for this archive; a new value needs a new cohort")
    found = exposures(state)
    if found and not allow_retrospective:
        raise TauFreezeRefused("A prospective tau is no longer possible: lambda>0 L results were visible "
                               f"({found[0]['reason']}); refusing to freeze")
    archive_results = list(archive_results)
    for entry in receipt["Delta_redesign"]:
        recorded = entry["control_arm_resolution"]
        current = resolve_control_arm(archive_root, design_key=recorded["design_key"], ledger_state=state,
                                      archive_results=archive_results, origin=origin)
        if current != recorded:
            raise ValueError("lambda0 control resolution changed since calibration")
    receipt_sha256 = file_sha256(Path(receipt_path))
    directory = tau_root(archive_root)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "freeze_manifest.json"
    payload = {"calibration_receipt_id": receipt["receipt_id"], "reviewer": reviewer, "tau": dict(tau)}

    def apply(state):
        # Storage: the committed event history is the append-only log next to the
        # state; read without a lock (we hold the ledger's).
        from ..execution.tranches import committed_events
        from .blinding import _event_exposures
        events = committed_events(Path(archive_root), state)
        found = exposures(state) + _event_exposures(state, state["revision"] + 1, events)
        if found and not allow_retrospective:
            raise TauFreezeRefused("A prospective tau is no longer possible: lambda>0 L results were visible "
                                   f"({found[0]['reason']}); refusing to freeze")
        section = state.get(SECTION) or {}
        if section.get("freeze") is not None:
            raise TauFreezeRefused("tau is already frozen for this archive; a new value needs a new cohort")
        recorded = any(r.get("sha256") == receipt_sha256 for r in section.get("calibration_receipts", []))
        if (section.get("policy") or {}).get("enabled") and not recorded:
            # Under blinding only the controller's panel (parents + matched lambda0,
            # pre-registered in the ledger) may calibrate tau; an operator-assembled receipt
            # could contain blinded lambda>0 observations.
            raise TauFreezeRefused("A blinded campaign freezes tau only from a calibration receipt the "
                                   "controller recorded in the ledger (trex campaign tau-status)")
        source = ("controller_written_recorded_in_ledger" if recorded
                  else "operator_assembled_not_recorded_by_controller")
        manifest = {"schema": FREEZE_SCHEMA, "tau": dict(tau), "calibration_receipt": str(receipt_path),
                    "calibration_receipt_sha256": receipt_sha256,
                    "calibration_receipt_id": receipt["receipt_id"],
                    "calibration_receipt_source": source,
                    "observation_profile": receipt["observation_profile"],
                    "solver_profile_sha256": receipt["solver_profile_sha256"],
                    "evaluator_profile_sha256": evaluator_profile_sha256,
                    "target_profile_sha256": target_profile_sha256,
                    "control_arm_resolution_verified_at_freeze": RESOLUTION,
                    "parent_relative_reference": PARENT_RELATIVE_REFERENCE,
                    "relative_rule": {"pLDDT": "delta >= -tau", "ipTM": "delta >= -tau", "scRMSD": "delta <= tau"},
                    "absolute_floor": absolute_floor, "rationale": rationale, "reviewer": reviewer,
                    "seed_variability_informative": receipt["seed_variability_informative"],
                    "ledger_revision": state.get("revision"),
                    "ledger_binding": {"archive_id": state.get("archive_id"),
                                       "bound_at_revision": state["revision"] + 1,
                                       "event": "ph_tau_freeze"},
                    "blinding_status_before_freeze": status_of(state),
                    "exposures_at_freeze": found,
                    "temporal_status": "retrospective" if found else "prospective",
                    "temporal_basis": "derived from campaign ledger facts at freeze (trex.proton.blinding)",
                    "frozen_at_unix": time.time(),
                    "selection_constraint": "not tuned to pass lambda>0 results; not a sum or Gaussian of layers"}
        manifest["manifest_id"] = digest(manifest)
        with exclusive_lock(directory / ".lock"):
            if path.exists():
                existing = json.loads(path.read_text())
                same = ({k: v for k, v in existing.items() if k not in VOLATILE_MANIFEST_FIELDS}
                        == {k: v for k, v in manifest.items() if k not in VOLATILE_MANIFEST_FIELDS})
                if not same:
                    raise TauFreezeRefused(f"An unbound freeze manifest with other content exists at {path}; "
                                           "review it and move it aside before freezing")
            atomic_json(path, manifest)  # never bound before (no ledger freeze record): safe to rewrite
        sha = file_sha256(path)
        bind_freeze(state, manifest=manifest, manifest_sha256=sha, allow_retrospective=allow_retrospective,
                    events=events)
        payload["manifest_sha256"] = sha
        return manifest
    return ledger._mutate("ph_tau_freeze", payload, apply)


def _ledger_state(archive_root, ledger_state):
    from .blinding import read_state
    return ledger_state if ledger_state is not None else read_state(archive_root)


def tau_status(archive_root: Path, *, observation_profile: str, solver_profile_sha256: str,
               evaluator_profile_sha256: str, target_profile_sha256: str,
               allow_retrospective: bool = False, ledger_state: dict | None = None) -> dict:
    """expansion_enabled is true only for a verified frozen manifest bound to this
    archive's observation, solver, evaluator and target profiles and to the
    campaign ledger. The temporal status is re-derived from the ledger;
    a manifest that disagrees is reported, the ledger wins.

    ``ledger_state`` is the caller's ledger view (the export passes its
    read-only snapshot); otherwise the archive's ledger file is read without a
    lock. A refused manifest has ``status="invalid_freeze_manifest"`` and a typed
    ``failure`` (``TAU_FAILURE_KINDS``) so consumers never parse reason text.
    """
    from .retention import STRUCTURAL_FLOOR
    if type(allow_retrospective) is not bool:
        raise ValueError("Retrospective tau use must be an explicit boolean")
    path = tau_root(archive_root) / "freeze_manifest.json"
    out = {"status": "tau_unfrozen", "tau": None, "expansion_enabled": False, "frozen": False,
           "temporal_status": None, "seed_variability_informative": None, "manifest_sha256": None,
           "failure": None, "reasons": []}
    if not path.exists():
        out["reasons"].append("no_freeze_manifest")
        return out
    try:
        manifest = json.loads(path.read_text())
        body = {k: v for k, v in manifest.items() if k != "manifest_id"}
        if manifest.get("schema") != FREEZE_SCHEMA or digest(body) != manifest.get("manifest_id"):
            raise TauEvidenceRejected("integrity", "Freeze manifest identity mismatch")
        receipt_path = Path(manifest["calibration_receipt"])
        if file_sha256(receipt_path) != manifest["calibration_receipt_sha256"]:
            raise TauEvidenceRejected("integrity", "Calibration receipt changed after freeze")
        receipt = verify_receipt(json.loads(receipt_path.read_text()))
        if receipt["receipt_id"] != manifest["calibration_receipt_id"]:
            raise TauEvidenceRejected("integrity", "Freeze manifest names another calibration receipt")
        if (manifest["observation_profile"] != observation_profile
                or manifest["solver_profile_sha256"] != solver_profile_sha256):
            raise TauEvidenceRejected("foreign_scope", "Freeze manifest belongs to another profile")
        if "evaluator_profile_sha256" not in manifest or "target_profile_sha256" not in manifest:
            raise TauEvidenceRejected("unbound_or_legacy", "Freeze manifest does not bind evaluator/target profiles")
        if (manifest["evaluator_profile_sha256"] != evaluator_profile_sha256
                or manifest["target_profile_sha256"] != target_profile_sha256
                or receipt["evaluator_profile_sha256"] != evaluator_profile_sha256
                or receipt["target_profile_sha256"] != target_profile_sha256):
            raise TauEvidenceRejected("foreign_scope", "Freeze manifest belongs to another evaluator/target profile")
        if manifest.get("absolute_floor") != STRUCTURAL_FLOOR:
            raise TauEvidenceRejected("unbound_or_legacy",
                                      "Freeze manifest absolute floor differs from the frozen structural floor")
        manifest_sha256 = file_sha256(path)
        state = _ledger_state(archive_root, ledger_state)
        if state is None:
            raise TauEvidenceRejected("unbound_or_legacy", "No campaign ledger binds this freeze manifest")
        from .blinding import freeze_binding, section
        try:
            derived = freeze_binding(state, manifest_sha256)
        except LookupError as exc:
            raise TauEvidenceRejected("unbound_or_legacy", str(exc)) from exc
        bound = section(state)["freeze"]
        if (bound.get("calibration_receipt_id") != manifest["calibration_receipt_id"]
                or bound.get("tau") != manifest["tau"]):
            raise TauEvidenceRejected("integrity", "Ledger freeze record disagrees with the manifest")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        kind = exc.kind if isinstance(exc, TauEvidenceRejected) else "integrity"
        out.update(status="invalid_freeze_manifest", failure=kind, reasons=[f"{type(exc).__name__}: {exc}"])
        return out
    temporal = derived["temporal_status"]
    if manifest.get("temporal_status") != temporal:
        out["reasons"].append("manifest_temporal_status_differs_from_ledger_derivation")
    out.update(tau=manifest["tau"], frozen=True, temporal_status=temporal, temporal_derivation=derived,
               seed_variability_informative=manifest["seed_variability_informative"],
               manifest_sha256=manifest_sha256)
    if temporal == "retrospective" and not allow_retrospective:
        out.update(status="retrospective_tau_requires_future_cohort_validation",
                   reasons=out["reasons"] + ["retrospective_tau_not_enabled_for_expansion"])
        return out
    out.update(status="frozen", expansion_enabled=True)
    return out


def load_af2_observation(report_path: Path, report_sha256: str, *, molecule_key: str, evaluator_profile: dict,
                         target_profile_sha256: str, observation_profile: str,
                         af2_model: str = "model_1_multimer_v3") -> dict:
    """Verified AF2 receipt -> calibration observation; identity excludes only the seed.

    Uses the same raw-array recomputation and frozen evaluator identity as the
    canonical path, except that the evaluator seed may be any declared panel
    seed. Seed-1/2 evaluations stay advisory and never mint strict/SU. ``af2_model`` is the
    model of the member's canonical L (model_1 outside the drawing rule).
    """
    from ..af2_observation import verify_observation
    from ..af2_protocol import refilter_protocol
    from ..observations.evaluation import evaluator_profile as report_evaluator_profile
    path = Path(report_path)
    if file_sha256(path) != require_digest(report_sha256):
        raise ValueError("Calibration AF2 receipt changed")
    report = json.loads(path.read_text())
    raw = verify_observation(report, path.parent)
    expected = refilter_protocol("af2_refold", model_names=[af2_model],
                                 num_recycles=3, use_initial_guess=True)
    # The campaign's own evaluator identity function, which binds the strict-metric
    # contract into the settings of the binder-aligned profile (canonical_af2_binder_aligned).
    actual = report_evaluator_profile(report)
    if report.get("scoring_protocol") != expected or actual != evaluator_profile:
        raise ValueError("Calibration observation used another evaluator protocol")
    if report.get("observation_profile") != observation_profile:
        raise ValueError("Calibration observation profile mismatch")
    execution = report["execution_input"]
    identity = {"input_sha256": execution["input_sha256"],
                "metric_reference_sha256": report["metric_audit"]["metric_reference_sha256"],
                "binder_chain": execution["binder_chain"], "target_chain": execution["target_chain"],
                "observation_profile": observation_profile, "molecule_key": require_digest(molecule_key),
                "evaluator_profile_sha256": digest(evaluator_profile),
                "target_profile_sha256": require_digest(target_profile_sha256)}
    iptm = report.get("metrics", {}).get("iptm")
    return {"seed": execution["seed"], "identity": identity,
            "metrics": {"pLDDT": raw["plddt"] * 100, "ipTM": iptm, "scRMSD": raw["binder_scrmsd_ca"],
                        "iPAE": raw["i_pae"]},
            "ref": {"path": str(path), "sha256": report_sha256}}

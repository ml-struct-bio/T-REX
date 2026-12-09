"""Potts encoding context of a Proton parent.

Two explicitly versioned contexts:

* ``design_pose_v1`` (default): the parent's frozen design pose is the encoding pose,
  the metric reference and the child backbone. Complete full-atom design parents use it.
* ``canonical_L_af2_prediction_v1``: a parent whose frozen design output is backbone-only
  (binder residues carry N/CA/C/O(/CB) only) is encoded on its own
  canonical-L AF2 prediction (full-atom), as a separate context. The scRMSD/metric reference stays the
  frozen design pose and every child's AF2 input stays the parent design backbone
  threaded with the child sequence. The prediction must be the exact canonical L of that design
  (hash-bound report, same input/metric reference, same chain map and chain sequences); anything
  else is a wrong-pose rejection, never a silent substitution.

The context profile ID and the encoding pose identity enter the encoded context identity, the
center plan and every arm/group receipt, so a prediction-encoded comparison group can never share
its identity with a design-pose-encoded one.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..af2_observation import file_sha256

DESIGN_POSE = "design_pose_v1"
AF2_PREDICTION = "canonical_L_af2_prediction_v1"
PROFILES = (DESIGN_POSE, AF2_PREDICTION)
DECISION = "canonical_L_prediction_encoding"
# Generator metadata, not an admission allowlist. The actual atoms
# decide whether the exact canonical-L prediction is needed for encoding.
BACKBONE_ONLY_DESIGN_FAMILIES = frozenset({"rfdiffusion3", "pxdesign", "proteinmpnn_redesign",
                                           "solublempnn_redesign"})
SIDECHAIN_FREE = frozenset({"N", "CA", "C", "O", "CB"})
# The C-terminal carboxylate oxygen is a backbone atom. PXDesign writes it on
# the binder's last residue of every frozen (backbone-only) pose; it is admitted there only.
TERMINAL_BACKBONE = frozenset({"OXT"})


class WrongEncodingPose(ValueError):
    """The candidate encoding pose is not the parent's exact canonical-L AF2 prediction."""


def backbone_only(design: dict, binder_chain: str) -> bool:
    """Every binder residue carries backbone atoms (plus at most CB) and no side-chain atom beyond it;
    the chain's last residue may also carry the terminal OXT."""
    rows = design["chains"][binder_chain]
    last = len(rows) - 1
    return bool(rows) and all(
        set(r["atoms"]) <= (SIDECHAIN_FREE | TERMINAL_BACKBONE if index == last else SIDECHAIN_FREE)
        for index, r in enumerate(rows))


def design_pose_context(path: Path, sha256: str) -> dict:
    return {"profile_id": DESIGN_POSE, "pose": {"kind": "frozen_design_pose", "path": str(path), "sha256": sha256},
            "metric_reference_sha256": sha256, "child_input_basis": "frozen_design_pose"}


def _pose_from_L_report(report_path: Path, report_sha256: str) -> tuple[Path, str, dict]:
    if file_sha256(report_path) != report_sha256:
        raise WrongEncodingPose("canonical L report changed")
    report = json.loads(report_path.read_text())
    metrics = report.get("metrics") or {}
    path = metrics.get("predicted_pdb")
    expected = report.get("prediction_sha256")
    if not path or not expected:
        raise WrongEncodingPose("canonical L report names no AF2 prediction")
    path = Path(path)
    if not path.is_absolute():
        path = report_path.parent / path
    if file_sha256(path) != expected:
        raise WrongEncodingPose("AF2 prediction differs from its canonical L report")
    return path, expected, report


def resolve(design_path: Path, design_sha256: str, chain_map: dict, *, family: str,
            L_report_path: Path | None, L_report_sha256: str | None,
            L_metric_reference: dict | None = None) -> dict:
    """The encoding context of one campaign parent (raises on a non-admissible pose)."""
    from .structures import read_parent
    binder = chain_map["binder_chain"]
    targets = tuple(chain_map["target_chains"])
    target_arg = targets[0] if len(targets) == 1 else targets
    if file_sha256(design_path) != design_sha256:
        raise ValueError("frozen design input changed")
    reference_sha = design_sha256
    if L_metric_reference is not None:
        # Canonical L may use a separate metric reference even for a full-atom
        # parent. Its identity is independent of the selected encoding pose.
        reference_sha = L_metric_reference['sha256']
        if file_sha256(Path(L_metric_reference['path'])) != reference_sha:
            raise WrongEncodingPose('Frozen L metric reference changed')
    try:
        read_parent(design_path, binder, target_arg)
        return {**design_pose_context(design_path, design_sha256),
                **({'canonical_L_metric_reference': dict(L_metric_reference)}
                   if L_metric_reference is not None else {})}
    except ValueError as heavy_atom_error:
        design = read_parent(design_path, binder, target_arg, require_sidechains=False)
        if not backbone_only(design, binder):
            raise ValueError(f"{family} design pose is neither full-atom nor backbone-only: {heavy_atom_error}")
    if L_report_path is None or L_report_sha256 is None:
        raise WrongEncodingPose("a backbone-only parent needs its canonical L report for the prediction encoding pose")
    pose_path, pose_sha256, report = _pose_from_L_report(Path(L_report_path), L_report_sha256)
    execution = report.get("execution_input") or {}
    audit = report.get("metric_audit") or {}
    if L_metric_reference is not None:
        # A redesign may keep a separately frozen metric reference. Bind both inputs;
        # never accept the report's assertion of a reference as its own proof.
        if execution.get('metric_reference_sha256') != reference_sha:
            raise WrongEncodingPose('AF2 execution metric reference differs from the frozen reference')
    if execution.get("input_sha256") != design_sha256 or audit.get("metric_reference_sha256") != reference_sha:
        raise WrongEncodingPose("AF2 prediction is not the canonical L of this frozen design pose")
    predicted = report.get("prediction_chains") or {}
    if predicted.get("binder_chain") != binder or list(predicted.get("target_chains") or []) != list(targets):
        raise WrongEncodingPose("AF2 prediction chain map differs from the frozen design chain map")
    try:
        encoding = read_parent(pose_path, binder, target_arg)
    except ValueError as exc:
        raise WrongEncodingPose(f"AF2 prediction is not a complete full-atom pose: {exc}") from None
    if encoding["sequences"] != design["sequences"]:
        raise WrongEncodingPose("AF2 prediction chain sequences differ from the frozen design pose")
    return {"profile_id": AF2_PREDICTION, "decision": DECISION,
            **({'canonical_L_metric_reference': dict(L_metric_reference)} if L_metric_reference else {}),
            "pose": {"kind": "canonical_L_af2_prediction", "path": str(pose_path), "sha256": pose_sha256,
                     "L_report": {"path": str(L_report_path), "sha256": L_report_sha256}},
            "design_pose": {"path": str(design_path), "sha256": design_sha256, "family": family,
                            "binder_atoms": "backbone_only"},
            "metric_reference_sha256": design_sha256, "child_input_basis": "frozen_design_pose_backbone",
            "rule": ("Versioned context: encoded on the parent's canonical-L AF2 prediction; scRMSD/metric "
                     "reference and child AF2 input stay the frozen design pose")}


def request_fields(context: dict | None) -> dict:
    """Runner request fields of a non-default context (none for the design pose: requests unchanged)."""
    if not context or context.get("profile_id", DESIGN_POSE) == DESIGN_POSE:
        return {}
    return {"encoding_context_profile": context["profile_id"],
            "encoding_pose_pdb": context["pose"]["path"], "encoding_pose_sha256": context["pose"]["sha256"]}


def from_request(request: dict) -> dict | None:
    """The runner's view of a request's encoding context (None = design pose)."""
    fields = {"encoding_context_profile", "encoding_pose_pdb", "encoding_pose_sha256"}
    present = fields & set(request)
    if not present:
        return None
    if present != fields or request["encoding_context_profile"] != AF2_PREDICTION:
        raise ValueError("Incomplete or unknown encoding context in the request")
    return {"profile_id": AF2_PREDICTION, "pose_pdb": request["encoding_pose_pdb"],
            "pose_sha256": request["encoding_pose_sha256"]}


def matches_registration(request_context: dict | None, registration: dict) -> bool:
    """The request encodes exactly the registered parent's context."""
    registered = registration.get("encoding_context") or {"profile_id": DESIGN_POSE}
    if request_context is None:
        return registered.get("profile_id", DESIGN_POSE) == DESIGN_POSE
    return (registered.get("profile_id") == request_context["profile_id"]
            and registered.get("pose", {}).get("sha256") == request_context["pose_sha256"])


__all__ = ["AF2_PREDICTION", "BACKBONE_ONLY_DESIGN_FAMILIES", "DECISION", "DESIGN_POSE", "PROFILES",
           "TERMINAL_BACKBONE", "WrongEncodingPose", "backbone_only", "design_pose_context", "from_request", "matches_registration",
           "request_fields", "resolve"]

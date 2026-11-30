"""Read complete native endpoints without losing duplicates, inadmissible or missing arms."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from ..af2_observation import file_sha256
from ..identity import digest, molecule_key
from .contracts import arm_key, paired_arms, canonical_edit_receipt, request_arms, ConditionRange, validate_endpoint
from .plans import center_map
from .profiles import profile_digest, plan_profile, request_profile, is_official
from .encoding import DESIGN_POSE, backbone_only, from_request
from .structures import BACKBONE, read_parent


def read_outputs(root: Path) -> dict:
    request = json.loads((root / "request.json").read_text())
    independent = request.get('mode') == 'campaign_design'
    arms = request_arms(request)
    compact = isinstance(arms, ConditionRange)
    context = json.loads((root / "context.json").read_text())
    parent_path = Path(request["parent_pdb"])
    if file_sha256(parent_path) != request["parent_sha256"] or context["parent_sha256"] != request["parent_sha256"]:
        raise ValueError("Parent receipt mismatch")
    if file_sha256(root / "encoded_context.npz") != context["encoded_context_sha256"]:
        raise ValueError("Encoded tables changed")
    profile, targets = request_profile(request)
    binder = request["binder_chain"]
    target_arg = targets[0] if len(targets) == 1 else targets
    # ``parent`` is the frozen design pose (child backbone, metric reference). Under the
    # prediction context it is backbone-only by construction; the context, the plan and the
    # request must all name the same encoding pose.
    encoding = from_request(request)
    recorded = context.get("encoding_context") or {"profile_id": DESIGN_POSE}
    if encoding is None:
        if recorded.get("profile_id", DESIGN_POSE) != DESIGN_POSE:
            raise ValueError("Encoding context recorded without its request fields")
    elif (recorded.get("profile_id") != encoding["profile_id"]
          or recorded.get("encoding_pose_sha256") != encoding["pose_sha256"]
          or recorded.get("metric_reference_sha256") != request["parent_sha256"]):
        raise ValueError("Encoding context differs from the request or the design pose")
    parent = read_parent(parent_path, binder, target_arg, require_sidechains=encoding is None)
    if encoding is not None and not backbone_only(parent, binder):
        raise ValueError("Prediction encoding applies only to a backbone-only design pose")
    rows, groups, inadmissible = [], [], []
    for family in request["families"]:
        directory = root / family
        plan_path = directory / "center_plan.json"
        if not plan_path.exists():
            groups.append({"family": family, "status": "not_started",
                           "required_arms": arms.descriptor if compact else arms,
                           "required_count": len(arms), "missing_count": len(arms)})
            continue
        plan = json.loads(plan_path.read_text())
        group_id = plan.pop("comparison_group_id")
        if digest(plan) != group_id or plan["context_hash"] != context["encoded_context_id"]:
            raise ValueError("Paired plan/context mismatch")
        invalid_conditions = ("arms" in plan) if is_official(profile) else plan.get("arms") != paired_arms()
        if invalid_conditions or plan["family"] != family:
            raise ValueError("Paired arm manifest changed")
        if profile_digest(plan_profile(plan)) != profile_digest(profile):
            raise ValueError("Paired plan belongs to another solver profile/direction")
        if (plan.get("encoding_context") or {"profile_id": DESIGN_POSE})["profile_id"] != recorded.get(
                "profile_id", DESIGN_POSE):
            raise ValueError("Paired plan encoding context differs from its preparation context")
        centers = center_map(plan)
        statuses = []
        if compact:
            # Work is proportional to attempted outputs, even after a huge request
            # is stopped early. Never enumerate absent requested conditions.
            observed = []
            ordinals = set()
            for path in directory.glob('*/receipt.json'):
                receipt = json.loads(path.read_text())
                ordinal = validate_endpoint(arms, group_id, receipt)
                if path.parent.name != receipt['design_key'] or ordinal in ordinals:
                    raise ValueError('Duplicate or mislocated Proton endpoint')
                ordinals.add(ordinal)
                observed.append((ordinal, path, receipt))
            items = ((arms[i], path, receipt) for i, path, receipt in sorted(observed))
        else:
            items = ((arm, directory / arm_key(group_id, arm) / 'receipt.json', None) for arm in arms)
        for arm, receipt_path, result in items:
            key = arm_key(group_id, arm)
            if not receipt_path.exists():
                statuses.append({**arm, "design_key": key, "status": "incomplete", "reason": "missing_arm_receipt"})
                continue
            result = json.loads(receipt_path.read_text()) if result is None else result
            if any(result.get(k) != v for k, v in {**arm, "design_key": key, "comparison_group_id": group_id}.items()):
                raise ValueError("Arm receipt attached to wrong group")
            if result["status"] not in {"complete", "incomplete", "inadmissible"}:
                raise ValueError("Unknown native execution status")
            statuses.append({**arm, "design_key": key, "status": result["status"],
                             "receipt_sha256": file_sha256(receipt_path)})
            if result["status"] == "incomplete":
                continue
            sequence = result["canonical_sequence"]
            if molecule_key(sequence) != result["molecule_key"]:
                raise ValueError("Molecule identity mismatch")
            edits = canonical_edit_receipt(parent["sequences"][binder], sequence, centers,
                                           plan["designable_binder_positions"], cap=plan["canonical_edit_cap"])
            over_cap = edits.pop("canonical_edit_cap_exceeded")
            if any(result.get(k) != v for k, v in edits.items()):
                raise ValueError("Native canonical mutation accounting mismatch")
            if result["status"] == "inadmissible":
                if not over_cap or result.get("inadmissible_reason") != "canonical_edit_cap_exceeded":
                    raise ValueError("Inadmissible label differs from canonical cap accounting")
                if (receipt_path.parent / "child_input.pdb").exists():
                    raise ValueError("Inadmissible arm must not provide an evaluation structure")
                statuses[-1].update(canonical_sequence=sequence, canonical_edit_count=edits["canonical_edit_count"],
                                    inadmissible_reason=result["inadmissible_reason"])
                inadmissible.append({"receipt": result, "receipt_path": str(receipt_path),
                                     "receipt_sha256": file_sha256(receipt_path), "family": family,
                                     "center_plan_sha256": file_sha256(plan_path)})
                continue
            if over_cap:
                raise ValueError("Over-cap output was labelled complete")
            child_path = receipt_path.parent / "child_input.pdb"
            if file_sha256(child_path) != result["input_sha256"]:
                raise ValueError("Child artifact mismatch")
            if result["metric_reference_sha256"] != request["parent_sha256"]:
                raise ValueError("Child reference was replaced")
            child = read_parent(child_path, binder, target_arg, require_sidechains=False)
            if child["sequences"][binder] != sequence or any(
                    child["sequences"][c] != parent["sequences"][c] for c in targets):
                raise ValueError("Native output sequence mismatch")
            for chain in (binder, *targets):
                if len(parent["chains"][chain]) != len(child["chains"][chain]):
                    raise ValueError("Native chain length changed")
                for before, after in zip(parent["chains"][chain], child["chains"][chain]):
                    atoms = BACKBONE if chain == binder else set(before["atoms"])
                    if before["key"] != after["key"] or set(after["atoms"]) != atoms:
                        raise ValueError("Native atom/residue correspondence changed")
                    if any(not np.array_equal(before["atoms"][a], after["atoms"][a]) for a in atoms):
                        raise ValueError("Native output changed frozen backbone/target coordinates")
            rows.append({"receipt": result, "receipt_path": str(receipt_path),
                         "receipt_sha256": file_sha256(receipt_path), "pdb_path": str(child_path),
                         "metric_reference_pdb": str(parent_path),
                         "family": family, "center_plan_sha256": file_sha256(plan_path)})
        groups.append({"family": family, "comparison_group_id": group_id, "arms": statuses,
                       'execution_mode':'independent' if independent else 'historical_paired',
                       "required_count": len(arms), "observed_count": len(statuses),
                       "missing_count": len(arms) - len(statuses) if compact else
                           sum(s.get('reason') == 'missing_arm_receipt' for s in statuses),
                       "paired_native_complete": len(statuses) == len(arms) and all(s["status"] == "complete" for s in statuses),
                       "paired_native_terminal": len(statuses) == len(arms) and all(s["status"] in {"complete", "inadmissible"} for s in statuses),
                       "paired_canonical_evaluation_complete": False})
    return {"groups": groups, "endpoints": rows, "inadmissible_endpoints": inadmissible,
            "solver_profile": profile["profile_id"],
            "canonical_unique": len({r["receipt"]["molecule_key"] for r in rows}),
            "native_terminal_complete": len(rows), "production_qualified": False}

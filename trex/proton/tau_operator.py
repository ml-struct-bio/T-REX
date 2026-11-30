"""Operator commands for the prospective tau.

``trex campaign tau-status``      read-only: blinding state, lambda>0 counts (no values),
                                   calibration panel coverage and receipts, freeze status.
``trex campaign tau-freeze``      the only way a tau value is set: the user names it from
                                   the controller-written calibration receipt; refused when
                                   any lambda>0 L result was unblinded/visible; binds the
                                   freeze manifest in the campaign ledger and unblinds.
``trex campaign tau-unblind-forfeit``
                                   explicit operator unblinding without a freeze (e.g. at the
                                   deadline); any later tau is retrospective and enables no
                                   expansion unless ``proton.allow_retrospective_tau``.

All three run against one archive directory and never start a model, a GPU job or an
LLM call. ``scripts/qualify_proton_tau.py freeze`` calls :func:`freeze`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _config(root: Path) -> dict:
    return json.loads((root / "tranche_controller_config.json").read_text())


def _profiles(config):
    from ..identity import digest
    from .profiles import profile_digest, campaign_profile
    observation = config.get("observation_profile", "canonical_af2_target_aligned")
    profile = campaign_profile(observation, config.get("proton"))
    return {"observation_profile": observation, "solver_profile_sha256": profile_digest(profile),
            "evaluator_profile_sha256": digest(config["evaluator_profile"]),
            "target_profile_sha256": digest(config["target_profile"])}


def status(archive) -> dict:
    """Read-only operator view (no lock file, no write)."""
    from . import blinding
    from .calibration import tau_status
    root = Path(archive).expanduser().resolve()
    config = _config(root)
    state = blinding.read_state(root)
    if state is None:
        raise ValueError(f"No tranche ledger in {root}")
    record = blinding.section(state) or {}
    current = blinding.view(state)
    if not config.get("proton"):
        # No pH lane in this archive's controller config (e.g. a run whose
        # Proton lane was not selected): there is no lambda>0 result and no tau to freeze.
        return {"archive": str(root), "blinding_status": current["status"], "policy": record.get("policy"),
                "lambda_positive_results": {"groups": [], "totals": current["totals"],
                                            "values_withheld": current["active"]},
                "blinded_results_recorded": len(record.get("blinded_results", {})),
                "exposures": blinding.exposures(state), "calibration_receipts": record.get("calibration_receipts", []),
                "freeze": record.get("freeze"), "unblinded": record.get("unblinded"),
                "tau_status": {"status": "not_applicable", "temporal_status": None, "expansion_enabled": False,
                               "tau": None, "failure": None, "reasons": ["pH_lane_not_configured"],
                               "manifest_sha256": None},
                "prospective_freeze_possible": False, "next_step": None}
    tau = tau_status(root, **_profiles(config),
                     allow_retrospective=(config.get("proton") or {}).get("allow_retrospective_tau", False),
                     ledger_state=state)
    return {"archive": str(root), "blinding_status": current["status"], "policy": record.get("policy"),
            "lambda_positive_results": {"groups": sorted(current["groups"].values(),
                                                         key=lambda g: g["comparison_group_id"]),
                                        "totals": current["totals"], "values_withheld": current["active"]},
            "blinded_results_recorded": len(record.get("blinded_results", {})),
            "exposures": blinding.exposures(state),
            "calibration_receipts": record.get("calibration_receipts", []),
            "freeze": record.get("freeze"), "unblinded": record.get("unblinded"),
            "tau_status": {k: tau.get(k) for k in ("status", "temporal_status", "expansion_enabled", "tau",
                                                  "failure", "reasons", "manifest_sha256")},
            "prospective_freeze_possible": not blinding.exposures(state) and record.get("freeze") is None,
            "next_step": ("review the latest calibration receipt and run trex campaign tau-freeze"
                          if record.get("calibration_receipts") and record.get("freeze") is None else None)}


EXPORT_GATE_EXIT = 3


def export_gate(view: dict) -> str | None:
    """``None`` when an export may proceed, else the refusal text.

    Refused while lambda>0 designs exist, their L results are blinded and neither a tau
    freeze nor an explicit forfeit is recorded (``blinded_pending_tau_freeze``): the export
    would silently withhold every lambda>0 design. Read-only; it decides nothing.
    """
    if view.get("blinding_status") != "blinded_pending_tau_freeze":
        return None
    totals = (view.get("lambda_positive_results") or {}).get("totals") or {}
    offered = int(totals.get("offered") or 0)
    if not offered:
        return None
    archive = view.get("archive")
    return (f"REFUSED: {offered} lambda>0 design(s) in {archive} are blinded pending a tau decision ("
            f"L complete {totals.get('L_complete', 0)}, pending {totals.get('L_pending', 0)}, incomplete "
            f"{totals.get('canonical_evaluation_incomplete', 0)}). An export now would silently withhold all of them. Choose one:\n"
            f"  (1) choose a prospective tau from the controller's calibration receipt (see tau-status):\n"
            f"      trex campaign tau-freeze --archive {archive} --tau '{{\"pLDDT\": ..., \"ipTM\": ..., "
            f"\"scRMSD\": ...}}' --reviewer <id> --rationale '<why this tau>'\n"
            f"  (2) export the lambda>0 designs without a prospective tau (any later tau is retrospective):\n"
            f"      trex campaign tau-unblind-forfeit --archive {archive} --reason '<why>' --operator <id>")


def _latest_receipt(state):
    from . import blinding
    receipts = (blinding.section(state) or {}).get("calibration_receipts", [])
    if not receipts:
        raise ValueError("No controller-written calibration receipt is recorded in the ledger yet; "
                         "the calibration panel is incomplete (see tau-status)")
    return receipts[-1]


def freeze(archive, *, tau: dict, reviewer: str, rationale: str, receipt=None,
           allow_retrospective: bool = False) -> dict:
    """User-chosen tau -> immutable, ledger-bound freeze manifest; unblinds lambda>0 results.

    ``receipt`` defaults to the latest controller-written calibration receipt recorded in
    the ledger. Under blinding only such a recorded receipt is accepted; without blinding
    (target-frame default) an operator-assembled receipt is verified the same way and its source
    is recorded in the manifest and the ledger freeze record.
    """
    from ..af2_observation import file_sha256
    from ..archive import Archive
    from ..execution.tranches import TrancheLedger
    from ..identity import archive_uuid
    from ..schemas import ResultRecord
    from . import blinding
    from .calibration import freeze_tau
    from .retention import STRUCTURAL_FLOOR
    root = Path(archive).expanduser().resolve()
    config = _config(root)
    ledger = TrancheLedger(root)
    state = ledger.read()
    if receipt is None:
        entry = _latest_receipt(state)
        path = Path(entry["path"])
        if file_sha256(path) != entry["sha256"]:
            raise ValueError("Recorded calibration receipt changed on disk")
    else:
        path = Path(receipt).expanduser().resolve()
    profiles = _profiles(config)
    manifest = freeze_tau(root, ledger=ledger, receipt_path=path, tau=tau, rationale=rationale, reviewer=reviewer,
                          archive_results=list(Archive(root).iter_records(ResultRecord)),
                          absolute_floor=dict(STRUCTURAL_FLOOR),
                          evaluator_profile_sha256=profiles["evaluator_profile_sha256"],
                          target_profile_sha256=profiles["target_profile_sha256"], origin=archive_uuid(root),
                          allow_retrospective=allow_retrospective,
                          observation_profile=profiles["observation_profile"],
                          solver_profile_sha256=profiles["solver_profile_sha256"])
    after = blinding.read_state(root)
    return {"manifest_id": manifest["manifest_id"], "temporal_status": manifest["temporal_status"],
            "manifest": str(blinding_manifest_path(root)), "calibration_receipt": str(path),
            "calibration_receipt_source": manifest["calibration_receipt_source"],
            "blinding_status": blinding.status_of(after),
            "unblinded": (blinding.section(after) or {}).get("unblinded")}


def blinding_manifest_path(root) -> Path:
    from .calibration import tau_root
    return tau_root(root) / "freeze_manifest.json"


def forfeit(archive, *, reason: str, operator: str) -> dict:
    from ..execution.tranches import TrancheLedger
    from . import blinding
    root = Path(archive).expanduser().resolve()
    return blinding.forfeit(TrancheLedger(root), reason=reason, operator=operator)


def _parse_tau(text: str) -> dict:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("--tau must be a JSON object")
    return value


def add_parsers(commands) -> None:
    s = commands.add_parser("tau-status", help="prospective tau: blinding, calibration and freeze status (read only)")
    s.add_argument("--archive", type=Path, required=True)
    s.add_argument("--export-gate", action="store_true",
                   help=f"exit {EXPORT_GATE_EXIT} with the two operator choices while lambda>0 results are blinded "
                        "and neither tau-freeze nor tau-unblind-forfeit is recorded")
    s.set_defaults(command_handler=_status_command)
    f = commands.add_parser("tau-freeze", help="bind a user-chosen tau to the calibration receipt and unblind "
                                               "lambda>0 results (refused if any lambda>0 result was visible)")
    f.add_argument("--archive", type=Path, required=True)
    f.add_argument("--tau", required=True, help='JSON, e.g. {"pLDDT": 3, "ipTM": 0.05, "scRMSD": 0.5}')
    f.add_argument("--reviewer", required=True)
    f.add_argument("--rationale", required=True)
    f.add_argument("--receipt", type=Path, default=None,
                   help="calibration receipt (default: the latest one the controller recorded in the ledger)")
    f.set_defaults(command_handler=_freeze_command)
    u = commands.add_parser("tau-unblind-forfeit", help="unblind lambda>0 results without a freeze; any later tau "
                                                         "is retrospective and never enables expansion")
    u.add_argument("--archive", type=Path, required=True)
    u.add_argument("--reason", required=True)
    u.add_argument("--operator", required=True)
    u.set_defaults(command_handler=_forfeit_command)


def _status_command(args: argparse.Namespace) -> int:
    view = status(args.archive)
    print(json.dumps(view, indent=2, sort_keys=True, default=str))
    if getattr(args, "export_gate", False):
        refusal = export_gate(view)
        if refusal is not None:
            import sys
            print(refusal, file=sys.stderr)
            return EXPORT_GATE_EXIT
    return 0


def _freeze_command(args: argparse.Namespace) -> int:
    from .blinding import TauFreezeRefused
    try:
        result = freeze(args.archive, tau=_parse_tau(args.tau), reviewer=args.reviewer, rationale=args.rationale,
                        receipt=args.receipt)
    except TauFreezeRefused as exc:
        print(json.dumps({"status": "refused", "reason": str(exc)}, indent=2))
        return 2
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # Expected operator errors (no calibration receipt yet, a changed
        # or malformed receipt, wrong tau keys, a foreign-scope receipt) are a JSON error, not a
        # traceback; nothing was frozen.
        print(json.dumps({"status": "error", "error_type": type(exc).__name__, "reason": str(exc),
                          "frozen": False}, indent=2))
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


def _forfeit_command(args: argparse.Namespace) -> int:
    print(json.dumps(forfeit(args.archive, reason=args.reason, operator=args.operator), indent=2, sort_keys=True))
    return 0


__all__ = ["EXPORT_GATE_EXIT", "add_parsers", "export_gate", "forfeit", "freeze", "status"]

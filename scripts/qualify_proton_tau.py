#!/usr/bin/env python3
"""Tau calibration receipt and prospective freeze for one campaign archive.

``calibrate`` reads verified AF2 receipts for a preregistered original/lambda0
panel: every sigma_eval input evaluated with seeds [0, 1, 2] on identical
inputs, and every Delta_redesign pair (parent vs matched lambda0) on the same
seed set. It writes a calibration receipt; it never computes tau.

The controller dispatches the evaluator seed 1/2 repeats and writes the
calibration receipt itself; ``calibrate`` is for an operator-assembled panel. ``freeze`` is ``trex campaign tau-freeze``: the
user-chosen tau is bound to a receipt (default: the latest one the controller
recorded) in the archive's single immutable freeze manifest, the manifest is
bound in the campaign ledger and the withheld lambda>0 results are unblinded in
the same transaction. A freeze is refused when any lambda>0 L result was
already visible (unblinded, forfeited, or completed without blinding). Run on a
compute node (raw arrays are recomputed); no GPU or model inference happens here.

Panel JSON::

    {"panel_manifest": {"lambda_positive_included": false, "selection": "..."},
     "cost": {...},
     "sigma_eval": [{"label": "...", "molecule_key": "<sha>",
                     "reports": [{"path": "...", "sha256": "..."}, ...]}],
     "delta_redesign": [{"label": "...", "control_design_key": "<lambda0 arm design key>",
                         "parent_reports": [...], "control_reports": [...]}]}

The lambda0 control is resolved from the archive (native row
``proton_lambda``/seed/group, design key = frozen arm key, archived molecule,
paired ledger input, hash-bound parent registration named by the group's
registered plan); panel-stated molecule keys or arm fields, if present, must
equal that resolution. ``freeze`` binds the archive's evaluator and target
profile digests and re-resolves every control.
"""
import argparse
import json
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))

from trex.archive import Archive  # noqa: E402
from trex.execution.tranches import TrancheLedger  # noqa: E402
from trex.identity import archive_uuid, atomic_json, digest  # noqa: E402
from trex.proton import calibration  # noqa: E402
from trex.proton.profiles import FROZEN_SHA256, campaign_profile  # noqa: E402
from trex.schemas import ResultRecord  # noqa: E402


def frozen_config(archive_root: Path) -> dict:
    return json.loads((archive_root / "tranche_controller_config.json").read_text())


def calibrate(args):
    root = args.archive.resolve()
    config = frozen_config(root)
    profile_name = config.get("observation_profile", "canonical_af2_target_aligned")
    solver = campaign_profile(profile_name, config.get("proton"))
    panel = json.loads(args.panel.read_text())
    load = lambda report, molecule: calibration.load_af2_observation(  # noqa: E731
        Path(report["path"]), report["sha256"], molecule_key=molecule, evaluator_profile=config["evaluator_profile"],
        target_profile_sha256=digest(config["target_profile"]), observation_profile=profile_name)
    sigma = [calibration.sigma_eval_entry(item["label"], [load(r, item["molecule_key"]) for r in item["reports"]])
             for item in panel["sigma_eval"]]
    ledger_state = TrancheLedger(root).read()
    results = list(Archive(root).iter_records(ResultRecord))
    delta = []
    for item in panel["delta_redesign"]:
        stated = item.get("control_arm") or {}
        design_key = item.get("control_design_key") or stated.get("design_key")
        arm = calibration.resolve_control_arm(root, design_key=design_key, ledger_state=ledger_state,
                                              archive_results=results, origin=archive_uuid(root))
        claims = {**{k: stated[k] for k in ("lambda", "comparison_group_id", "solver_seed") if k in stated},
                  **({"molecule_key": item["control_molecule_key"]} if "control_molecule_key" in item else {}),
                  **({"parent_molecule_key": item["parent_molecule_key"]} if "parent_molecule_key" in item else {})}
        if any(arm[k] != v for k, v in claims.items()):
            raise ValueError(f"Panel claims for {item['label']} differ from the archive-resolved lambda0 control")
        delta.append(calibration.delta_redesign_entry(
            item["label"], [load(r, arm["parent_molecule_key"]) for r in item["parent_reports"]],
            [load(r, arm["molecule_key"]) for r in item["control_reports"]], control_arm=arm))
    receipt = calibration.calibration_receipt(
        sigma_eval=sigma, delta_redesign=delta, observation_profile=profile_name,
        evaluator_profile_sha256=digest(config["evaluator_profile"]),
        target_profile_sha256=digest(config["target_profile"]),
        solver_profile_sha256=FROZEN_SHA256[solver["profile_id"]],
        panel_manifest={**panel["panel_manifest"], "panel_sha256": digest(panel)}, cost=panel.get("cost", {}))
    if args.output.exists():
        raise ValueError("Refusing to overwrite a calibration receipt")
    atomic_json(args.output, receipt)
    print(json.dumps({"receipt_id": receipt["receipt_id"],
                      "seed_variability_informative": receipt["seed_variability_informative"]}))


def freeze(args):
    from trex.proton.tau_operator import freeze as operator_freeze
    result = operator_freeze(args.archive, tau=json.loads(args.tau), reviewer=args.reviewer,
                             rationale=args.rationale, receipt=args.receipt)
    print(json.dumps(result, sort_keys=True, default=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--archive", type=Path, required=True)
    c.add_argument("--panel", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--archive", type=Path, required=True)
    f.add_argument("--receipt", type=Path, default=None,
                   help="default: the latest calibration receipt the controller recorded in the ledger")
    f.add_argument("--tau", required=True, help='JSON, e.g. {"pLDDT": 3, "ipTM": 0.05, "scRMSD": 0.5}')
    f.add_argument("--rationale", required=True)
    f.add_argument("--reviewer", required=True)
    args = parser.parse_args()
    (calibrate if args.command == "calibrate" else freeze)(args)


if __name__ == "__main__":
    main()

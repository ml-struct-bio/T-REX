"""PH-P1 scope/control qualification receipt.

Before PH-P1 parents are admitted, a pre-selected panel of public positive binder
controls plus a scope-control panel is checked on the *frozen* canonical L
profile of the campaign: per-axis values, failure causes,
the metric reference definition and comparability limits are recorded, and a
reviewer decides. The purpose is to catch protocol/scope errors that would close
the gate (exact target/mapping/profile mismatch, unit errors, reference errors),
not to prove calibration, specificity or pH behaviour; not every positive must
pass. ``provisionally_qualified_for_bounded_pilot`` applies only to the frozen
evaluator/target/observation profile the receipt names and is never inherited.

This module builds the receipt that PH admission checks
(``proton.ph_p1_qualification``; ``registry._qualification`` verifies the
generator, the content digest, the profile scope and every hash-bound file):

* every control's L observation is an actual canonical AF2 receipt: hash-bound
  report, raw arrays recomputed, evaluator identity equal to the campaign's
  frozen evaluator profile, scoring protocol ``af2_refold``, seed 0, the
  campaign observation profile, the frozen target sequence, and the declared
  control sequence as the binder;
* synthetic/fixture evaluator provenance is refused unless the panel is
  labelled ``fixture_only`` (then the receipt status is
  ``fixture_only_not_for_admission`` and admission refuses it);
* known positive controls are listed in the receipt; PH admission marks a
  matching parent ``known_control`` (blocked) (``known_controls_document``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..identity import atomic_json, canonical_sequence, digest, molecule_key
from ..evaluation_policy import from_document

PANEL_SCHEMA = "trex.ph-p1-control-panel.v1"
RECEIPT_SCHEMA = "trex.ph-scope-qualification.v1"
GENERATOR = "trex.proton.ph_p1_qualification.v1"
ROLES = ("positive_control", "scope_control")
REFERENCE_KINDS = ("experimental_complex", "predicted_structure", "design_model")
STATUSES = ("provisionally_qualified_for_bounded_pilot", "not_qualified")
FIXTURE_STATUS = "fixture_only_not_for_admission"
PH_P1 = {"pLDDT_min": 80.0, "ipTM_min": 0.80, "RMSD_A_upper_exclusive": 2.5}
FIXTURE_MARKERS = ("fixture", "synthetic", "dummy", "placeholder")


def _text(value, label, minimum=1):
    if not isinstance(value, str) or len(value.strip()) < minimum:
        raise ValueError(f"{label} must be a written string (>= {minimum} characters)")
    return value.strip()


def _is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _fixture_markers(report) -> list[str]:
    """Signs that an AF2 receipt came from a synthetic/fixture evaluator, not a real run.

    A real evaluator provenance is a map of actual files to their SHA256 digests. The markers are
    therefore looked for where a fixture declares itself: a provenance entry or weight *named* as a
    marker, a recorded hash that is not a SHA256, or a top-level declaration/value. File paths are
    never substring-searched: the real AF2 stack ships e.g. AlphaFold's
    ``colabdesign/af/alphafold/model/tf/shape_placeholders.py``, so a path search would make every
    real canonical L report look synthetic.
    """
    found = []
    provenance = report.get("evaluator_provenance") or {}
    for section in ("source_files", "runner_files", "weights"):
        entries = provenance.get(section)
        if entries is None:
            continue
        if not isinstance(entries, dict):
            found.append(f"{section}_not_a_mapping")
            continue
        for name, value in entries.items():
            label = str(name).lower()
            if label in FIXTURE_MARKERS or Path(label).stem in FIXTURE_MARKERS:
                found.append(f"{section}_{name}_named_as_a_marker")
            sha = value.get("sha256") if isinstance(value, dict) else value
            if not _is_sha256(sha):
                found.append(f"{section}_{name}_not_a_sha256")
    for key, value in provenance.items():
        if str(key).lower() in FIXTURE_MARKERS and value not in (None, False):
            found.append(f"provenance_declares_{key}")
        if isinstance(value, str) and any(m in value.lower() for m in FIXTURE_MARKERS):
            found.append(f"provenance_{key}_mentions_a_marker")
    return sorted(set(found))


def verify_control(report_path: Path, report_sha256: str, *, sequence: str, config: dict) -> dict:
    """One control's canonical L observation on the campaign's frozen profile (raises on any mismatch)."""
    import numpy as np
    from Bio.SeqUtils import seq1
    from ..af2_observation import file_sha256, verify_observation
    from ..af2_protocol import refilter_protocol
    from ..observations.evaluation import evaluator_profile
    path = Path(report_path)
    if file_sha256(path) != report_sha256:
        raise ValueError("Control L report changed")
    report = json.loads(path.read_text())
    raw = verify_observation(report, path.parent)
    expected = refilter_protocol("af2_refold", model_names=["model_1_multimer_v3"], num_recycles=3,
                                 use_initial_guess=True)
    if report.get("scoring_protocol") != expected:
        raise ValueError("Control L used another scoring protocol than the canonical af2_refold")
    provenance = report["evaluator_provenance"]
    # The campaign's own evaluator identity function (binder-aligned profiles bind their
    # strict-metric contract into the settings); a bare weight digest is wrapped as {"sha256": ...}.
    weights = {k: v if isinstance(v, dict) else {"sha256": v} for k, v in provenance["weights"].items()}
    actual = evaluator_profile({**report, "evaluator_provenance": {**provenance, "weights": weights}})
    if actual != config["evaluator_profile"]:
        raise ValueError("Control L evaluator differs from the campaign's frozen evaluator profile")
    observation_profile = config.get("observation_profile", "canonical_af2_target_aligned")
    if report.get("observation_profile") != observation_profile:
        raise ValueError("Control L belongs to another canonical observation profile")
    from ..output_parsers.af2_refilter import launch_expected_seed
    if (report.get("execution_input") or {}).get("seed") != launch_expected_seed(report, path.parent):
        raise ValueError("Control L does not use its canonical evaluation seed")
    mapping = report["metric_audit"]["input_residue_map"]
    binder = "".join(r["aa"] for r in mapping if r["role"] == "binder")
    target = "".join(r["aa"] for r in mapping if r["role"] == "target")
    frozen_target = "".join(seq1(r["pdb"][3]) for r in config["target_profile"]["residue_mapping"])
    if target != frozen_target:
        raise ValueError("Control L target differs from the campaign's frozen target sequence")
    if canonical_sequence(binder) != canonical_sequence(sequence):
        raise ValueError("Control L binder differs from the declared control sequence")
    confidence = Path(report["metric_audit"]["confidence_file"])
    if not confidence.is_absolute():
        confidence = path.parent / confidence
    with np.load(confidence, allow_pickle=False) as arrays:
        iptm = float(arrays["native_iptm"]) if "native_iptm" in arrays else None
    if iptm is None and (report.get("metrics") or {}).get("iptm") is not None:
        iptm = float(report["metrics"]["iptm"])
    reference = Path(report["metric_audit"]["metric_reference_pdb"])
    files = {str(path.resolve()): report_sha256, str(confidence.resolve()): file_sha256(confidence)}
    if reference.is_file():
        files[str(reference.resolve())] = file_sha256(reference)
    return {"metrics": {"pLDDT": raw["plddt"] * 100, "iPAE": raw["i_pae"], "RMSD_A": raw["binder_scrmsd_ca"],
                        "ipTM": iptm},
            "metric_reference_sha256": report["metric_audit"]["metric_reference_sha256"],
            "input_sha256": report["execution_input"]["input_sha256"],
            "rmsd_definition": report["metric_audit"].get("rmsd_definition"),
            "fixture_markers": _fixture_markers(report), "files": files,
            "resolved_evaluation_policy": report.get('resolved_evaluation_policy')}


def _assess(metrics, observation_profile, policy=None) -> dict:
    from ..success_criteria import STRICT_SUCCESS, passes_strict_thresholds
    from .admission import RMSD_AXES
    failures = []
    checks = (("pLDDT", metrics["pLDDT"], PH_P1["pLDDT_min"], "min"),
              ("ipTM", metrics["ipTM"], PH_P1["ipTM_min"], "min"),
              ("RMSD_A", metrics["RMSD_A"], PH_P1["RMSD_A_upper_exclusive"], "max_exclusive"))
    for axis, value, threshold, kind in checks:
        if value is None:
            failures.append({"axis": axis, "cause": "missing_value_incomplete_not_a_failure"})
        elif kind == "min" and value < threshold:
            failures.append({"axis": axis, "value": value, "threshold": threshold, "deficit": threshold - value})
        elif kind == "max_exclusive" and value >= threshold:
            failures.append({"axis": axis, "value": value, "threshold": threshold, "excess": value - threshold})
    from ..evaluation_policy import thresholds
    strict = passes_strict_thresholds(pLDDT=metrics["pLDDT"], iPAE=metrics["iPAE"], binder_scRMSD=metrics["RMSD_A"], policy=policy)
    incomplete = any(f.get("cause", "").startswith("missing_value") for f in failures)
    measured_failures = [f for f in failures if "cause" not in f]
    return {"PH_P1_numeric_pass": None if incomplete and not measured_failures else not failures,
            "failure_causes": failures,
            "strict_class": "strict" if strict else "valid_nonstrict",
            "strict_thresholds": {k: v[0] for k, v in thresholds(policy).items()},
            "rmsd_axis": RMSD_AXES.get(observation_profile), "iPAE_role": "recorded_not_a_PH_parent_gate"}


def build_receipt(panel_path, *, config: dict, status: str, reviewer: str, rationale: str,
                  limitations: list[str]) -> dict:
    """Verify every declared control and build the (unsigned-by-hash-only) receipt body."""
    from ..af2_observation import file_sha256
    panel_path = Path(panel_path).expanduser().resolve()
    panel = json.loads(panel_path.read_text())
    if panel.get("schema") != PANEL_SCHEMA:
        raise ValueError(f"Control panel must be {PANEL_SCHEMA}")
    fixture = panel.get("fixture_only", False)
    if type(fixture) is not bool:
        raise ValueError("Panel fixture_only must be an explicit boolean")
    if status not in STATUSES:
        raise ValueError(f"Status must be one of {STATUSES}")
    reviewer, rationale = _text(reviewer, "reviewer"), _text(rationale, "rationale", 20)
    if not isinstance(limitations, list) or not limitations:
        raise ValueError("At least one explicit limitation (comparability/scope) is required")
    limitations = [_text(x, "limitation", 10) for x in limitations]
    selection = _text(panel.get("selection"), "panel selection statement (pre-selected before admission)", 20)
    observation_profile = config.get("observation_profile", "canonical_af2_target_aligned")
    controls, files, names, molecules = [], {str(panel_path): file_sha256(panel_path)}, set(), set()
    for item in panel.get("controls") or []:
        name = _text(item.get("name"), "control name")
        if item.get("role") not in ROLES:
            raise ValueError(f"Control {name}: role must be one of {ROLES}")
        sequence = canonical_sequence(item.get("sequence") or "")
        reference = item.get("reference") or {}
        if reference.get("kind") not in REFERENCE_KINDS:
            raise ValueError(f"Control {name}: reference.kind must be one of {REFERENCE_KINDS}")
        comparability = item.get("comparability") or {}
        for key in ("epitope", "format", "length"):
            _text(comparability.get(key), f"Control {name}: comparability.{key}")
        report = item.get("L_report") or {}
        verified = verify_control(Path(report.get("path", "")), report.get("sha256"), sequence=sequence,
                                  config=config)
        if verified["fixture_markers"] and not fixture:
            raise ValueError(f"Control {name}: fixture/synthetic evaluator provenance "
                             f"({', '.join(verified['fixture_markers'])}); label the panel fixture_only to write a "
                             "receipt that admission refuses")
        if name in names or molecule_key(sequence) in molecules:
            raise ValueError(f"Duplicate control {name}")
        names.add(name)
        molecules.add(molecule_key(sequence))
        files.update(verified["files"])
        controls.append({
            "name": name, "role": item["role"], "sequence": sequence, "molecule_key": molecule_key(sequence),
            "length_aa": len(sequence), "source": item.get("source"), "comparability": comparability,
            "reference": {"kind": reference["kind"], "description": reference.get("description"),
                          "metric_reference_sha256": verified["metric_reference_sha256"],
                          "independent_rmsd_evidence": reference["kind"] == "experimental_complex",
                          "note": None if reference["kind"] == "experimental_complex" else
                          "RMSD to a predicted/design reference is not independent structural validation"},
            "L_report": {"path": str(Path(report["path"]).resolve()), "sha256": report["sha256"]},
            "input_sha256": verified["input_sha256"], "rmsd_definition": verified["rmsd_definition"],
            "metrics": verified["metrics"], **_assess(verified["metrics"], observation_profile,
                from_document(verified['resolved_evaluation_policy']).values if verified.get('resolved_evaluation_policy') else None),
            "fixture_markers": verified["fixture_markers"]})
    positives = [c for c in controls if c["role"] == "positive_control"]
    passing = [c for c in positives if c["PH_P1_numeric_pass"] is True]
    measured = [c for c in positives if c["PH_P1_numeric_pass"] is not None]
    summary = {"controls": len(controls), "positive_controls": len(positives),
               "positive_controls_PH_P1_numeric_pass": len(passing),
               "positive_controls_incomplete": len(positives) - len(measured),
               "scope_controls": len(controls) - len(positives),
               "scope_controls_PH_P1_numeric_pass": sum(c["PH_P1_numeric_pass"] is True for c in controls
                                                        if c["role"] == "scope_control"),
               "gate_effectively_closed_suspected": bool(measured) and not passing,
               "all_positive_pass_required": False}
    refusal = []
    if fixture:
        refusal.append("fixture_only panel")
    if not positives:
        refusal.append("no public positive control in the panel")
    elif not measured:
        refusal.append("every positive control L is incomplete (missing axis); complete it first")
    if summary["gate_effectively_closed_suspected"]:
        refusal.append("no positive control passes the PH-P1 numeric gate: investigate protocol/scope/unit/"
                       "reference errors first")
    if status == "provisionally_qualified_for_bounded_pilot" and refusal:
        raise ValueError("Refusing provisional PH-P1 qualification: " + "; ".join(refusal))
    target_sha, evaluator_sha = digest(config["target_profile"]), digest(config["evaluator_profile"])
    receipt = {"schema": RECEIPT_SCHEMA, "generator": GENERATOR,
               "status": FIXTURE_STATUS if fixture else status, "fixture_only": fixture,
               "observation_profile": observation_profile, "evaluator_profile_sha256": evaluator_sha,
               "target_profile_sha256": target_sha, "target_scope": config["target_profile"].get("scope"),
               "scope": ("this frozen evaluator/target/observation profile only; never inherited by another "
                         "profile, crop/full scope or code version"),
               "PH_P1_definition": {**PH_P1, "rule": ">= on pLDDT/ipTM, < on RMSD; operational analogue"},
               "panel": {"path": str(panel_path), "sha256": file_sha256(panel_path), "panel_id": panel.get("panel_id"),
                         "selection": selection},
               "controls": controls, "summary": summary, "reviewer": reviewer, "rationale": rationale,
               "limitations": limitations,
               "known_controls_excluded_from": ["PH parent admission (known_control -> blocked)",
                                                "campaign export pool (excluded_known_control)"],
               "not_evidence_of": ["calibration", "specificity", "pH behaviour", "campaign yield"],
               "plan": "PH-P1 qualification acceptance",
               "receipt_files": dict(sorted(files.items()))}
    receipt["receipt_id"] = digest(receipt)
    return receipt


def verify_receipt(receipt: dict, *, observation_profile: str, evaluator_profile_sha256: str,
                   target_profile_sha256: str) -> dict:
    """What PH admission accepts: tool-built, intact, this profile, not fixture-only."""
    body = {k: v for k, v in receipt.items() if k != "receipt_id"}
    if receipt.get("schema") != RECEIPT_SCHEMA or receipt.get("generator") != GENERATOR:
        raise ValueError("PH-P1 qualification receipt was not built by the PH-P1 qualification tool")
    if digest(body) != receipt.get("receipt_id"):
        raise ValueError("PH-P1 qualification receipt content changed")
    if receipt.get("fixture_only") is not False or receipt.get("status") == FIXTURE_STATUS:
        raise ValueError("Fixture-only PH-P1 receipts never admit parents")
    if (receipt.get("observation_profile") != observation_profile
            or receipt.get("evaluator_profile_sha256") != evaluator_profile_sha256
            or receipt.get("target_profile_sha256") != target_profile_sha256):
        raise ValueError("PH qualification is not scoped to this protocol")
    if not receipt.get("controls"):
        raise ValueError("PH-P1 qualification receipt has no verified controls")
    return receipt


def control_molecules(receipt: dict | None) -> dict:
    """molecule_key -> control name for every control of a receipt (empty when absent)."""
    return {c["molecule_key"]: c["name"] for c in (receipt or {}).get("controls", []) if c.get("molecule_key")}


def known_controls_document(receipt: dict) -> dict:
    """The receipt's controls as a ``trex.known-controls.v1`` file for the export."""
    return {"schema": "trex.known-controls.v1", "source": {"ph_p1_qualification_receipt_id": receipt["receipt_id"]},
            "controls": [{"name": c["name"], "sequence": c["sequence"]} for c in receipt.get("controls", [])]}


def write(panel, *, tranche_config, out, status, reviewer, rationale, limitations, known_controls_out=None) -> dict:
    out = Path(out).expanduser().resolve()
    if out.exists():
        raise ValueError(f"Refusing to overwrite {out}")
    config = json.loads(Path(tranche_config).read_text())
    receipt = build_receipt(panel, config=config, status=status, reviewer=reviewer, rationale=rationale,
                            limitations=limitations)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(out, receipt)
    from ..af2_observation import file_sha256
    result = {"receipt": str(out), "sha256": file_sha256(out), "receipt_id": receipt["receipt_id"],
              "status": receipt["status"], "summary": receipt["summary"],
              "config_entry": {"proton": {"ph_p1_qualification": {"path": str(out), "sha256": file_sha256(out)}}}}
    if known_controls_out is not None:
        path = Path(known_controls_out).expanduser().resolve()
        if path.exists():
            raise ValueError(f"Refusing to overwrite {path}")
        atomic_json(path, known_controls_document(receipt))
        result["known_controls"] = {"path": str(path), "sha256": file_sha256(path)}
    return result


def add_parser(commands) -> None:
    p = commands.add_parser("ph-p1-receipt", help="build the PH-P1 scope/control qualification receipt from "
                                                   "canonical L observations of a declared control panel")
    p.add_argument("--panel", type=Path, required=True, help=f"{PANEL_SCHEMA} JSON")
    p.add_argument("--tranche-config", type=Path, required=True,
                   help="the campaign's frozen tranche_controller_config.json (evaluator/target/observation profile)")
    p.add_argument("--status", choices=STATUSES, required=True)
    p.add_argument("--reviewer", required=True)
    p.add_argument("--rationale", required=True)
    p.add_argument("--limitation", action="append", default=[], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--known-controls-out", type=Path, default=None)
    p.set_defaults(command_handler=_command)


def _command(args: argparse.Namespace) -> int:
    result = write(args.panel, tranche_config=args.tranche_config, out=args.out, status=args.status,
                   reviewer=args.reviewer, rationale=args.rationale, limitations=args.limitation,
                   known_controls_out=args.known_controls_out)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


__all__ = ["FIXTURE_STATUS", "GENERATOR", "PANEL_SCHEMA", "RECEIPT_SCHEMA", "build_receipt", "control_molecules",
           "known_controls_document", "verify_control", "verify_receipt", "write"]

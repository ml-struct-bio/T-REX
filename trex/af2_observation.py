"""Content-addressed AF2 observations and independent canonical metric checks.

This module has no model dependency. Units are explicit; input and immutable
metric-reference poses are separate. Arrays are loaded without pickle.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Mapping

import numpy as np

from . import file_memo
from .file_memo import sha256 as cached_file_sha256
from .success_criteria import AF2_PAE_NORM_MAX, canonical_metrics_valid, valid_metric

from .campaign_profiles import CANONICAL_OBSERVATION_PROFILES, rmsd_definition
from .campaign_profiles import BINDER_ALIGNED_PROFILES, STRUCTURAL_BINDER_PROFILE, STRUCTURAL_PROFILES

PROFILE = "canonical_af2_target_aligned"
ATOL = {"plddt": 5e-6, "i_pae": 5e-6, "binder_scrmsd_ca": 0.003}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def tree_fingerprint(value: object) -> str:
    """Hash the actual prepared array tree, including shape and dtype."""
    def encode(node):
        if isinstance(node, Mapping):
            return {str(k): encode(v) for k, v in sorted(node.items())}
        if isinstance(node, (list, tuple)):
            return [encode(x) for x in node]
        if node is None or isinstance(node, (str, bool, int, float)):
            return node
        array = np.asarray(node)
        if array.dtype.hasobject:
            raise ValueError("Object-valued evaluator feature cannot establish identity")
        return {"shape": list(array.shape), "dtype": array.dtype.str,
                "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest()}
    return json_sha256(encode(value))


_CA_REFERENCE_MEMO: dict = {}  # bounded: a full table is cleared (as in ``file_memo``)


def ca_reference(path: Path, target_chains: str, binder_chain: str):
    """Read an explicit residue/CA correspondence, rejecting ambiguous atoms.

    The parse is memoized by file identity under ``file_memo``'s rules (failures and
    racily-new files are never stored); every caller gets private copies.
    """
    started, sig = time.time_ns(), file_memo.signature(path)
    key = (os.fspath(path), sig, target_chains, binder_chain)
    hit = _CA_REFERENCE_MEMO.get(key) if sig is not None else None
    if hit is None:
        hit = _ca_reference(path, target_chains, binder_chain)
        if file_memo.signature(path) == sig and file_memo.settled(sig, started):
            if len(_CA_REFERENCE_MEMO) >= 512:
                _CA_REFERENCE_MEMO.clear()
            _CA_REFERENCE_MEMO[key] = hit
    return hit[0].copy(), copy.deepcopy(hit[1])


def _ca_reference(path: Path, target_chains: str, binder_chain: str):
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1
    model = PDBParser(QUIET=True).get_structure("reference", str(path))[0]
    chains = target_chains.split(",") + [binder_chain]
    if len(set(chains)) != len(chains):
        raise ValueError("Overlapping reference chain roles")
    coords, mapping = [], []
    for chain in chains:
        if chain not in model:
            raise ValueError("Missing reference chain")
        for residue in model[chain]:
            if residue.id[0] != " ":
                continue
            aa = seq1(residue.resname, undef_code="X")
            if aa not in "ACDEFGHIKLMNPQRSTVWY" or "CA" not in residue:
                raise ValueError("Noncanonical or missing-CA reference residue")
            atom = residue["CA"]
            if atom.is_disordered():
                raise ValueError("Ambiguous alternate-location reference CA")
            coords.append(atom.coord)
            mapping.append({"chain": chain, "residue_number": residue.id[1],
                            "insertion_code": residue.id[2].strip(), "aa": aa,
                            "role": "binder" if chain == binder_chain else "target"})
    coordinates = np.asarray(coords, dtype=np.float64)
    if not len(coords) or not np.isfinite(coordinates).all():
        raise ValueError("Invalid reference coordinates")
    return coordinates, mapping


def _kabsch_rotation(moving: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """Proper rotation R (det +1) minimizing ||moving @ R - fixed||, both pre-centered."""
    u, _, vh = np.linalg.svd(moving.T @ fixed)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vh))
    return u @ correction @ vh


def _target_frame_delta(pred: np.ndarray, ref: np.ndarray, target_length: int,
                        order: np.ndarray | None = None) -> np.ndarray:
    """Superpose the target under one chain correspondence, measure the binder there.

    ``order`` permutes the **reference** target rows, i.e. it names which reference chain
    each predicted chain is matched against. ``None`` is the identity correspondence and
    takes the array untouched, so the single-correspondence result (every ``canonical_af2_target_aligned``
    observation) is the plain target-frame superposition.
    """
    pred_target, ref_target = pred[:target_length], ref[:target_length]
    if order is not None:
        ref_target = ref_target[order]
    pc, rc = pred_target.mean(0), ref_target.mean(0)
    centered_pred, centered_ref = pred_target - pc, ref_target - rc
    if min(np.linalg.matrix_rank(centered_pred), np.linalg.matrix_rank(centered_ref)) < 2:
        raise ValueError("Degenerate target alignment")
    rotation = _kabsch_rotation(centered_pred, centered_ref)
    return (pred[target_length:] - pc) @ rotation + rc - ref[target_length:]


def self_aligned_scrmsd_ca(arrays: Mapping) -> float | None:
    """Binder-self-aligned CA RMSD; strict only in the explicit binder-aligned profiles.

    The target-frame profiles record it as a diagnostic only. It answers a different
    question from the target-frame RMSD — "is the binder's own fold reproduced?"
    — independently of where the prediction put it. It is the Kabsch optimum over all rigid
    transforms, so it is a **lower bound** on the target-frame value. It does not
    establish pose retention.

    Returns ``None`` — never a number — when the arrays are missing, the wrong shape, not
    finite or degenerate.
    """
    try:
        ref = np.asarray(arrays["reference_CA"], dtype=np.float64)
        pred = np.asarray(arrays["prediction_CA"], dtype=np.float64)
        target_length = int(arrays["target_length"])
    except (KeyError, TypeError, ValueError):
        return None
    if (ref.ndim != 2 or ref.shape[1] != 3 or pred.shape != ref.shape
            or not 0 < target_length < len(ref) or not np.isfinite(ref).all()
            or not np.isfinite(pred).all()):
        return None
    return binder_self_aligned_rmsd(pred[target_length:], ref[target_length:])


def binder_self_aligned_rmsd(prediction, reference) -> float | None:
    """Kabsch binder-on-binder CA RMSD (A) of a predicted binder against its design binder.

    The fit of ``self_aligned_scrmsd_ca``; None for mismatched, non-finite or degenerate input.
    """
    try:
        x = np.asarray(prediction, dtype=np.float64)
        y = np.asarray(reference, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if (x.ndim != 2 or x.shape[1:] != (3,) or x.shape != y.shape or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        return None
    xc, yc = x - x.mean(0), y - y.mean(0)
    if min(np.linalg.matrix_rank(xc), np.linalg.matrix_rank(yc)) < 2:
        return None
    delta = xc @ _kabsch_rotation(xc, yc) - yc
    return float(np.sqrt(np.square(delta).sum(1).mean()))


def recompute(arrays: Mapping, profile=PROFILE) -> dict[str, float]:
    """Recompute pLDDT, normalized iPAE and binder CA RMSD under the named profile."""
    pl = np.asarray(arrays["plddt_0_1"], dtype=np.float64)
    pae = np.asarray(arrays["pae_A"], dtype=np.float64)
    ref = np.asarray(arrays["reference_CA"], dtype=np.float64)
    pred = np.asarray(arrays["prediction_CA"], dtype=np.float64)
    mask = np.asarray(arrays["seq_mask"], dtype=np.float64)
    ca_mask = np.asarray(arrays["reference_CA_mask"], dtype=np.float64)
    target_length = int(arrays["target_length"])
    n = len(pl)
    if (pl.shape != (n,) or pae.shape != (n, n) or ref.shape != (n, 3)
            or pred.shape != ref.shape or mask.shape != (n,) or ca_mask.shape != (n,)
            or not 2 < target_length < n):
        raise ValueError("Invalid confidence/reference shapes")
    if not all(np.isfinite(a).all() for a in (pl, pae, ref, pred, mask, ca_mask)):
        raise ValueError("Nonfinite confidence/reference arrays")
    if (np.any((pl < 0) | (pl > 1 + 1e-6))
            or np.any((pae < 0) | (pae > 31 * AF2_PAE_NORM_MAX + 1e-5))
            or not np.all(mask == 1) or not np.all(ca_mask == 1)):
        raise ValueError("Invalid units/ranges or incomplete full-scope metric mask")
    if profile not in CANONICAL_OBSERVATION_PROFILES:
        raise ValueError("Unknown raw observation profile")
    if profile in BINDER_ALIGNED_PROFILES:
        rmsd = self_aligned_scrmsd_ca(arrays)
        if rmsd is None:
            raise ValueError("Invalid binder alignment coordinates")
    else:
        delta = _target_frame_delta(pred, ref, target_length)
        rmsd = float(np.sqrt(np.square(delta).sum(1).mean()))
    return {
        "plddt": float(pl[target_length:].mean()),
        "i_pae": float((pae[:target_length, target_length:].mean()
                        + pae[target_length:, :target_length].mean()) / 62.0),
        "binder_scrmsd_ca": rmsd,
    }


#: Fraction of binder residues averaged for the contact-region PAE
#: diagnostic. 30% approximates "the patch that actually touches the target" without
#: introducing a distance cutoff, a second structure read or a tunable per target.
CONTACT_REGION_FRACTION = 0.30
#: The normalizer the canonical ``i_pae`` uses, so the diagnostic reads on the same scale.
PAE_NORMALIZER_A = 31.0


def contact_region_ipae(arrays: Mapping) -> float | None:
    """Interface-local PAE: a DIAGNOSTIC bin, never the strict axis.

    Canonical ``i_pae`` averages PAE over **every** target residue, so for a large
    multichain target it averages over many residues the binder never touches, while the
    binder touches a small patch. Without this the planner cannot tell "poor overall
    average, good interface" from "not binding".

    Definition, fixed here and stated in the prompt legend: for each binder residue take
    the minimum PAE to any target residue across **both** off-diagonal blocks, then
    average the lowest ``CONTACT_REGION_FRACTION`` of those per-residue minima, and
    normalize by 31 A so it reads on the same scale as ``i_pae``.

    Returns ``None`` -- never a number -- when the arrays are missing, the wrong shape or
    not finite. Nothing downstream reads this value: no axis, near-miss, strict check, SU
    count or selector rank. Strict stays exactly pLDDT >= 90 / whole-target normalized
    iPAE <= 7/31 / scRMSD < 1.5 A.
    """
    try:
        pae = np.asarray(arrays["pae_A"], dtype=np.float64)
        target_length = int(arrays["target_length"])
    except (KeyError, TypeError, ValueError):
        return None
    n = pae.shape[0] if pae.ndim == 2 else 0
    if pae.ndim != 2 or pae.shape != (n, n) or not 0 < target_length < n or not np.isfinite(pae).all():
        return None
    # min over target residues, taking the better of the two directions per pair
    both = np.minimum(pae[target_length:, :target_length], pae[:target_length, target_length:].T)
    per_residue = both.min(axis=1)
    if per_residue.size == 0:
        return None
    keep = max(1, int(round(per_residue.size * CONTACT_REGION_FRACTION)))
    return float(np.sort(per_residue)[:keep].mean() / PAE_NORMALIZER_A)


def save_observation(*, aux, inputs, target_length, input_pdb: Path,
                     reference_pdb: Path, target_chains: str, binder_chain: str,
                     out_dir: Path, native_metrics: dict, prediction_frame: str, observation_profile=PROFILE) -> dict:
    if prediction_frame != "native_target_aligned":
        raise ValueError("Native RMSD audit requires the verified target-aligned aux frame")
    ref, ref_map = ca_reference(reference_pdb, target_chains, binder_chain)
    inp, input_map = ca_reference(input_pdb, target_chains, binder_chain)
    positions = lambda m: [(r["chain"], r["residue_number"], r["insertion_code"], r["role"]) for r in m]
    if positions(ref_map) != positions(input_map):
        raise ValueError("Input/reference residue correspondence mismatch")
    if sum(r["role"] == "target" for r in ref_map) != target_length:
        raise ValueError("Model/input target length mismatch")
    if ref_map[:target_length] != input_map[:target_length]:
        raise ValueError("Target sequence changed relative to frozen reference")
    # ColabDesign concatenates target then binder. Prove this ordering against prep.
    batch = inputs["batch"]
    if not np.allclose(inp, np.asarray(batch["all_atom_positions"])[:, 1], atol=.002, rtol=0):
        raise ValueError("Prepared coordinates/order differ from input atom map")
    arrays = {
        "plddt_0_1": np.asarray(aux["plddt"], dtype=np.float32),
        "pae_A": np.asarray(aux["pae"], dtype=np.float32),
        "seq_mask": np.asarray(inputs["seq_mask"], dtype=np.float32),
        "reference_CA": ref,
        "native_input_CA": inp,
        "reference_CA_mask": np.asarray(batch["all_atom_mask"])[:, 1].astype(np.float32),
        "prediction_CA": np.asarray(aux["atom_positions"])[:, 1].astype(np.float32),
        "target_length": np.asarray(target_length, dtype=np.int64),
    }
    if aux.get("i_ptm") is not None:
        arrays["native_iptm"] = np.asarray(aux["i_ptm"], dtype=np.float32)
    if aux.get("ptm") is not None:
        arrays["native_ptm"] = np.asarray(aux["ptm"], dtype=np.float32)
    actual = recompute(arrays, observation_profile)
    # ColabDesign aux coordinates have already undergone its native alignment.
    # Audit its RMSD in that exact frame. A second float64 Kabsch fit can move
    # a far-away binder enough to exceed tolerance after mixed-precision native
    # alignment. Canonical RMSD still uses the independent frozen-reference fit.
    native_recomputed = {**actual, "binder_scrmsd_ca": float(np.sqrt(np.square(
        arrays["prediction_CA"][target_length:] - inp[target_length:]).sum(1).mean()))}
    compared = ("plddt", "i_pae", "binder_scrmsd_ca")
    path = out_dir / "af2_confidence.npz"
    np.savez_compressed(path, **arrays)
    differences = {}
    for key in compared:
        if not valid_metric(native_metrics.get(key)):
            raise ValueError(f"Invalid native canonical metric: {key}")
        differences[key] = abs(native_recomputed[key] - native_metrics[key])
    if any(differences[key] > ATOL[key] for key in compared):
        (out_dir / "af2_observation_rejected.json").write_text(json.dumps({
            "status": "unqualified", "reason": "native_raw_metric_disagreement",
            "confidence_sha256": file_sha256(path), "native_metrics_recomputed": native_recomputed,
            "native_absolute_differences": differences, "tolerances": ATOL,
        }, sort_keys=True, indent=2) + "\n")
        raise ValueError(f"Native/raw metric disagreement: {differences}")
    extra = {}
    if observation_profile in BINDER_ALIGNED_PROFILES:
        delta = _target_frame_delta(arrays["prediction_CA"], arrays["reference_CA"], target_length)
        extra["pose_diagnostics"] = {"target_aligned_binder_rmsd_A": float(np.sqrt(np.square(delta).sum(1).mean()))}
    return {**extra, "profile": observation_profile, "rmsd_definition": rmsd_definition(observation_profile), "status": "passed", "confidence_file": str(path.resolve()),
            "confidence_sha256": file_sha256(path), "metrics": actual,
            "prediction_frame": prediction_frame,
            "native_comparison_profile": "native_aligned_input_frame_v1",
            "native_metrics_recomputed": native_recomputed,
            "canonical_minus_native_RMSD": actual["binder_scrmsd_ca"] - native_metrics["binder_scrmsd_ca"],
            "native_absolute_differences": differences, "tolerances": ATOL,
            "metric_reference_pdb": str(reference_pdb.resolve()),
            "metric_reference_sha256": file_sha256(reference_pdb),
            "input_residue_map": input_map, "reference_residue_map": ref_map,
            "reference_atom_map_sha256": json_sha256(ref_map),
            "prepared_features_sha256": tree_fingerprint(inputs),
            "prepared_msa_sha256": tree_fingerprint({k: v for k, v in inputs.items() if "msa" in k}),
            "prepared_template_sha256": tree_fingerprint({k: v for k, v in inputs.items() if "template" in k}),
            "pae_bin_profile": {"num_bins": 64, "last_center_A": 31.75,
                                "normalizer_A": 31.0, "normalized_max": AF2_PAE_NORM_MAX,
                                "range_atol": 1e-6},
            "units": {"plddt": "0..1", "pae": "Angstrom", "scRMSD": "Angstrom"}}


def native_iptm_problem(report: dict, saved: Mapping) -> str | None:
    """Why the receipt's native ipTM cannot be used; None when it is valid or absent."""
    if "native_iptm" not in saved:
        return None
    value = float(saved["native_iptm"])
    reported = (report.get("metrics") or {}).get("iptm")
    if not valid_metric(value, upper=1) or not valid_metric(reported, upper=1):
        return "Invalid native ipTM"
    if abs(value - reported) > 1e-6:
        return "Native ipTM mismatch"
    return None


def verify_observation(report: dict, report_dir: Path, *, iptm_problems: list | None = None) -> dict[str, float]:
    """Recheck immutable artifacts and numeric values at parser/admission time.

    ipTM is not a strict axis. A caller that passes ``iptm_problems`` (the
    canonical L parser/admission) gets an invalid or mismatched native ipTM appended
    there and the L still verifies on its strict axes; the caller records it and never
    uses that ipTM (``ph_admission_status=incomplete``). Without the list (the ipTM
    consumers: parent gate, calibration, export, evaluator qualification) it raises.
    """
    audit = report.get("metric_audit") or {}
    if (audit.get("profile") not in CANONICAL_OBSERVATION_PROFILES
            or audit.get("profile") != report.get("observation_profile") or audit.get("status") != "passed"):
        raise ValueError("Missing qualified raw observation")
    if report.get('resolved_evaluation_policy') is not None:
        from .evaluation_policy import from_document
        policy = from_document(report['resolved_evaluation_policy'])
        if (policy.observation_profile != report.get('observation_profile') or
                (report.get('execution_input') or {}).get('evaluation_policy_sha256') != policy.document()['sha256']):
            raise ValueError('Observation strict policy is not bound to its execution input')
    for path_key, hash_key in [("confidence_file", "confidence_sha256"),
                               ("metric_reference_pdb", "metric_reference_sha256")]:
        path = Path(audit[path_key])
        if not path.is_absolute():
            path = report_dir / path
        if file_sha256(path) != audit.get(hash_key):
            raise ValueError("Observation artifact content mismatch")
    confidence = Path(audit["confidence_file"])
    if not confidence.is_absolute():
        confidence = report_dir / confidence
    with np.load(confidence, allow_pickle=False) as saved:
        actual = recompute(saved, audit["profile"])
        if audit["profile"] in STRUCTURAL_PROFILES and audit.get("rmsd_definition") != rmsd_definition(audit["profile"]):
            raise ValueError("Structural RMSD definition mismatch" if audit["profile"] not in BINDER_ALIGNED_PROFILES
                             else "Binder-aligned RMSD definition mismatch")
        if audit["profile"] in BINDER_ALIGNED_PROFILES and audit.get("pose_diagnostics") is not None:
            delta = _target_frame_delta(saved["prediction_CA"], saved["reference_CA"], int(saved["target_length"]))
            expected_pose = {"target_aligned_binder_rmsd_A": float(np.sqrt(np.square(delta).sum(1).mean()))}
            recorded_pose = audit["pose_diagnostics"]
            if (not isinstance(recorded_pose, dict) or set(recorded_pose) != set(expected_pose)
                    or any(not valid_metric(recorded_pose[k]) or abs(recorded_pose[k] - v) > 1e-6
                           for k, v in expected_pose.items())):
                raise ValueError("Pose diagnostic receipt mismatch")
        reference = Path(audit["metric_reference_pdb"])
        if not reference.is_absolute(): reference = report_dir / reference
        coordinates, mapping = ca_reference(reference, report["target_chain"], report["binder_chain"])
        if mapping != audit.get("reference_residue_map") or json_sha256(mapping) != audit.get("reference_atom_map_sha256"):
            raise ValueError("Reference atom map mismatch")
        if not np.array_equal(coordinates, saved["reference_CA"]):
            raise ValueError("Raw metric arrays belong to a different reference")
        input_path = Path(report["input_pdb"])
        if not input_path.is_absolute(): input_path = report_dir / input_path
        input_coordinates, input_map = ca_reference(input_path, report["target_chain"], report["binder_chain"])
        if input_map != audit.get("input_residue_map"):
            raise ValueError("Raw metric arrays belong to a different sequence/map")
        if sum(r["role"] == "target" for r in input_map) != int(saved["target_length"]):
            raise ValueError("Raw confidence target scope mismatch")
        if audit.get("native_comparison_profile") == "native_aligned_input_frame_v1":
            if (audit.get("prediction_frame") != "native_target_aligned"
                    or not np.array_equal(input_coordinates, saved["native_input_CA"])):
                raise ValueError("Native RMSD input/frame mismatch")
            n_target = int(saved["target_length"])
            native_rmsd = float(np.sqrt(np.square(saved["prediction_CA"][n_target:]
                                - saved["native_input_CA"][n_target:]).sum(1).mean()))
            reported_native = report.get("native_metrics", {}).get("binder_scrmsd_ca")
            if not valid_metric(reported_native) or abs(native_rmsd - reported_native) > ATOL["binder_scrmsd_ca"]:
                raise ValueError("Native aligned RMSD mismatch")
            if abs(native_rmsd - audit["native_metrics_recomputed"]["binder_scrmsd_ca"]) > 1e-6:
                raise ValueError("Stored native RMSD audit mismatch")
        problem = native_iptm_problem(report, saved)
        if problem is not None:
            if iptm_problems is None:
                raise ValueError(problem)
            iptm_problems.append(problem)
    for key, value in actual.items():
        reported = report["metrics"].get(key)
        if not valid_metric(reported) or abs(value - reported) > 1e-6:
            raise ValueError(f"Stored canonical metric mismatch: {key}")
    if not canonical_metrics_valid({"pLDDT": 100 * actual["plddt"], "iPAE": actual["i_pae"],
                                    "binder_scRMSD": actual["binder_scrmsd_ca"]}):
        raise ValueError("Invalid canonical observation metrics")
    return actual


def evaluator_provenance(community_root: Path, data_dir: Path, model_names: list[str]) -> dict:
    weights = {}
    for name in model_names:
        candidates = [data_dir / "params" / f"params_{name}.npz", data_dir / f"params_{name}.npz",
                      data_dir / "params" / f"{name}.npz", data_dir / f"{name}.npz"]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise ValueError(f"Cannot establish evaluator weight identity: {name}")
        weights[name] = {"path": str(path.resolve()), "sha256": cached_file_sha256(path, compute=file_sha256)}
    source = {str(p.relative_to(community_root)): file_sha256(p)
              for p in sorted((community_root / "colabdesign").rglob("*.py"))}
    return {"weights": weights, "source_files": source, "source_sha256": json_sha256(source),
            "runner_files": evaluator_runner_files()}


def evaluator_runner_files():
    return {name: file_sha256(Path(__file__).parent / name) for name in
            ("af2_refilter_runner.py", "af2_observation.py", "af2_protocol.py",
             "af2_chain_identity.py", "campaign_profiles.py", "file_memo.py")}

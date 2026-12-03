"""Parse AF2 evaluation output (`af2_refilter_result.json`) into T-REX
ResultRecord(s).

The runner (`trex.af2_refilter_runner`) writes a single JSON
with this schema:

    {
      "schema_version": "af2_refilter_result.v1",
      "input_pdb": "...",
      "target_chain": "A",
      "binder_chain": "B",  # input chain; prediction labels may differ
      "prediction_chains": {
        "binder_chain": "B", "target_chains": ["A"],
        "sequence_sha256": {"A": "...", "B": "..."},
      },
      "metrics": {
        "i_pae": float,            # full inter-chain PAE / 31 A, not a probability
        "plddt": float,             # T-REX pLDDT in [0, 1] — multiply by 100
        "binder_scrmsd_ca": float,  # T-REX binder_scRMSD (Å)
        "iptm": float,              # diagnostic
        "raw_losses": {...},
        "predicted_pdb": "...",
      }
    }

Each evaluated parent produces one record.
"""

from __future__ import annotations
from ..campaign_profiles import CANONICAL_OBSERVATION_PROFILES


import os
import hashlib
import json
import math
from pathlib import Path

from ..af2_chain_identity import (ChainIdentityError, _numbered_chain_residues, hotspot_min_heavy_atom_distance,
                                  resolve_prediction_chains, resolve_target_residue_numbering)
from ..residue_correspondence import UNRESOLVED_RESIDUE, report_input_path, residue_correspondence
from ..refilter_roles import PARENT_MODEL_REFOLD
from ..schemas import ResultRecord
from ..success_criteria import AF2_PAE_NORM_MAX, valid_metric, canonical_metrics_valid, is_strict_success
from ..af2_protocol import selected_observation_profile
from .types import ParseError, ParserContext

AF2_REFILTER_GPU_H_PER_RUN = 0.05  # tiny — single AF2 multimer pass

#: Suffix marking an ``af2_site_status`` measured at a rotation image of the configured
#: cleft rather than at the configured residue labels (image 0 is the configured one and
#: is never tagged, so it keeps the plain three-label vocabulary).
CLEFT_IMAGE_TAG = "c3_image_"
#: ``report.native_metrics.binder_scrmsd_ca`` is ColabDesign's own target-aligned binder
#: RMSD. It is a DIAGNOSTIC bin only: the strict criterion and SU never read it.
TARGET_ALIGNED_RMSD_BIN = "af2_target_aligned_binder_rmsd_A"


def equivalent_cleft_images(hotspots, report: dict, chain_map: dict, ctx,
                            input_numbering=None) -> list[tuple[str, ...]]:
    """Every symmetry-equivalent image of the configured hotspot cleft, configured first.

    A homo-oligomeric target is built from interchangeable
    copies, so the configured hotspot labels name one of several physically identical
    clefts: for a homotrimer, ``A110/C70`` has the rotation images ``B110/A70`` and
    ``C110/B70``. A binder in any of them sits in the configured site, and measuring only
    the configured labels reports it as off-site.

    The images are the cyclic relabellings of the target chains, the convention
    ``trex.observations.geometry.cleft_images`` already uses for this target; this helper
    only carries the author hotspot tokens through it. A target whose chains are not all
    the same sequence (target-frame and every hetero-oligomer) has no equivalent image and keeps
    exactly the configured labels.

    An image names the residue at the same sequence position of the image
    chain (``input_numbering``: the input structure's numbered chains), not the same author
    number; copies numbered differently (A1-3, B2-4) keep the correct residue.
    """
    configured = tuple(hotspots)
    chains = [item.strip() for item in
              str(report.get("target_chain") or ctx.target_chains_csv or "").split(",") if item.strip()]
    predicted = list(chain_map.get("target_chains") or ())
    hashes = {chain_map.get("sequence_sha256", {}).get(chain) for chain in predicted}
    tokens = [(token[:1], token[1:]) for token in configured]
    if (len(chains) < 2 or len(chains) != len(predicted) or len(hashes) != 1 or None in hashes
            or any(chain not in chains for chain, _ in tokens)):
        return [configured]
    from ..native.symmetry import cleft_images
    images = []
    for image in cleft_images(tokens, chains):
        named = []
        for (chain, label), (image_chain, _) in zip(tokens, image):
            if input_numbering is None or chain not in input_numbering or image_chain not in input_numbering:
                raise ChainIdentityError("Symmetry images need the numbered input target chains")
            mapped = residue_correspondence(input_numbering[chain], input_numbering[image_chain]).get(label)
            if mapped is None:
                raise ChainIdentityError(f"Hotspot {chain}{label} is absent from the input chain")
            named.append(f"{image_chain}{mapped}")
        images.append(tuple(named))
    return images


def target_aligned_binder_rmsd(report: dict) -> float | None:
    """Audited frozen-reference target-aligned pose RMSD for binder-aligned strict.

    Returned only for a canonical profile whose strict RMSD is the binder self-aligned fit
    (``binder_cofold_self_aligned_CA_RMSD_A``, e.g. canonical_af2_binder_aligned); target-frame
    profiles return None. The value is the
    independently recomputed pose diagnostic, not the native input-frame loss.
    """
    profile = report.get("observation_profile")
    if profile not in CANONICAL_OBSERVATION_PROFILES:
        return None
    from ..campaign_profiles import rmsd_definition
    if rmsd_definition(profile) != "binder_cofold_self_aligned_CA_RMSD_A":
        return None
    value = (report.get("metric_audit", {}).get("pose_diagnostics") or {}).get("target_aligned_binder_CA_RMSD_A")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _expected_canonical_seed(report: dict, output_dir: Path, ctx) -> int | None:
    """Seed of a canonical evaluation: 0, or the launch-recorded seed of a hash-rule canonical L.

    Under the per-candidate hash rule the controller verifies the value itself against the
    frozen campaign seed; here the launch-pinned expected input supplies it. Observations
    and evaluator canaries keep seed 0.
    """
    from ..backends.af2 import L_PREFIX
    if not str(getattr(ctx, "candidate_id", "") or "").startswith(L_PREFIX):
        return 0
    return launch_expected_seed(report, output_dir)


def launch_expected_seed(report: dict, output_dir: Path) -> int | None:
    """Canonical seed of a canonical L report without its spawning candidate (0, or launch-recorded)."""
    from ..backends.af2 import CANDIDATE_HASH_SEED_RULE, canonical_seed_rule
    profile = report.get("observation_profile")
    if profile not in CANONICAL_OBSERVATION_PROFILES or canonical_seed_rule(profile) != CANDIDATE_HASH_SEED_RULE:
        return 0
    identity = _read_identity(Path(output_dir) / "af2_expected_input.json") or {}
    seed = identity.get("seed")
    return seed if type(seed) is int and identity.get("observation_profile") == profile else None


def launch_expected_model(report: dict, output_dir: Path, ctx) -> str | None:
    """Model of a canonical evaluation: model_1, or the launch-recorded draw of a canonical L.

    Under the drawing rule the controller verifies the drawn model itself against the frozen
    campaign seed; here the launch-pinned expected protocol supplies it.
    """
    from ..af2_models import CANDIDATE_HASH_MODEL_RULE, DEFAULT_MODEL, MULTIMER_MODELS, model_rule
    from ..backends.af2 import L_PREFIX
    if (model_rule(report.get("observation_profile")) != CANDIDATE_HASH_MODEL_RULE
            or not str(getattr(ctx, "candidate_id", "") or "").startswith(L_PREFIX)):
        return DEFAULT_MODEL
    names = (_read_identity(Path(output_dir) / "af2_expected_protocol.json") or {}).get("model_names")
    return names[0] if isinstance(names, list) and len(names) == 1 and names[0] in MULTIMER_MODELS else None


def _read_identity(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def parse_af2_refilter_output(
    output_dir: Path, ctx: ParserContext
) -> list[ResultRecord]:
    """Read af2_refilter_result.json and emit one T-REX ResultRecord."""
    if not output_dir.exists():
        raise ParseError(f"AF2 refilter output dir missing: {output_dir}")
    report_path = output_dir / "af2_refilter_result.json"
    if not report_path.exists():
        raise ParseError(f"af2_refilter_result.json missing in {output_dir}")
    report = json.loads(report_path.read_text())
    from ..evaluation_policy import from_document, record_binding
    recorded_policy = report.get('resolved_evaluation_policy')
    try:
        policy = from_document(recorded_policy) if recorded_policy is not None else None
    except (ValueError, TypeError, KeyError) as exc:
        raise ParseError('Invalid AF2 strict policy binding: ' + str(exc)) from exc
    if ctx.evaluation_policy is not None:
        if policy is None:
            raise ParseError('Canonical AF2 output lacks the spawning campaign policy binding')
        if policy is not None and policy.document() != ctx.evaluation_policy.document():
            raise ParseError('AF2 output strict policy differs from the spawning campaign')
    raw = report.get("metrics") or {}
    audited_profile = (selected_observation_profile() in CANONICAL_OBSERVATION_PROFILES
                       or report.get("observation_profile") in CANONICAL_OBSERVATION_PROFILES)
    audit_error = None
    iptm_problems: list[str] = []
    if audited_profile:
        from ..af2_observation import verify_observation, json_sha256
        from ..identity import StorageWriteError, storage_write
        try:
            # An ipTM problem is recorded below, never voids the strict-axis L.
            # A transient read of its artifacts is retried (the one rule),
            # never an unverified row that settles the attempt as incomplete.
            with storage_write("AF2 observation artifact read"):
                verify_observation(report, output_dir, iptm_problems=iptm_problems)
            provenance = report.get("evaluator_provenance")
            if not isinstance(provenance, dict) or not provenance.get("weights") or not provenance.get("runner_files"):
                raise ValueError("Missing evaluator provenance")
            if json_sha256(provenance) != report.get("evaluator_provenance_sha256"):
                raise ValueError("Evaluator provenance mismatch")
        except StorageWriteError:
            raise
        except (ValueError, TypeError, KeyError, OSError) as exc:
            audit_error = str(exc)

    # Only canonical AF2 evaluation supplies qualification measurements.
    # Alternative-config refolds are advisory: store their measurements under refold_*
    # keys without granting SU credit.
    _model_names = raw.get("model_names")
    if isinstance(_model_names, str):
        _model_names = [m.strip() for m in _model_names.split(",") if m.strip()]
    _n_models = len(_model_names) if isinstance(_model_names, (list, tuple)) else 1
    _is_advisory = ctx.refilter_role == PARENT_MODEL_REFOLD or _n_models > 1
    if audited_profile and (report.get("execution_input") or {}).get("seed") != _expected_canonical_seed(
            report, output_dir, ctx):
        _is_advisory = True
    if audited_profile:
        from ..af2_protocol import refilter_protocol
        expected_model = launch_expected_model(report, output_dir, ctx)
        canonical_protocol = (refilter_protocol("af2_refold", model_names=[expected_model],
                                                num_recycles=3, use_initial_guess=True)
                              if expected_model is not None else None)
        if canonical_protocol is None or report.get("scoring_protocol") != canonical_protocol:
            _is_advisory = True

    metrics: dict[str, float] = {}
    # Emit the three qualification measurements together; partial measurements cannot
    # establish a near miss.
    _p, _i, _r = raw.get("plddt"), raw.get("i_pae"), raw.get("binder_scrmsd_ca")
    if (all(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) for x in (_p, _i, _r))
            and 0 <= _p <= 1 and 0 <= _i <= AF2_PAE_NORM_MAX + 1e-6 and _r >= 0):
        if _is_advisory:
            metrics["refold_pLDDT"] = float(_p) * 100.0
            metrics["refold_iPAE"] = float(_i)
            metrics["refold_binder_scRMSD"] = float(_r)
        else:
            metrics["pLDDT"] = float(_p) * 100.0
            metrics["iPAE"] = float(_i)
            metrics["binder_scRMSD"] = float(_r)
    if valid_metric(raw.get("iptm"), upper=1) and not iptm_problems:
        metrics["iptm" if audited_profile else "ipTM"] = float(raw["iptm"])

    fam = ctx.method_family or "structure_refilter"
    blob = f"{ctx.target_id}::{ctx.candidate_id}::af2_refilter".encode()
    rid = hashlib.sha256(blob).hexdigest()[:16]

    predicted_pdb = raw.get("predicted_pdb", "") or ""
    bins = {
        # Use the archive parent id when available. A basename-only input_pdb
        # fallback can collide across worker directories and under-count SU on
        # the degraded no-Foldseek path.
        "refilter_source": ctx.parent_result_id or report.get("input_pdb", "") or Path(report.get("input_pdb", "")).name,
        # Audit the SU-minting basis: only the canonical single-config score (a
        # canonical score-conversion) mints strict SU; a parent_model_refold or an
        # ensemble re-fold is advisory.
        "af2_strict_basis": "advisory_refold" if _is_advisory else "canonical",
    }
    from ..af2_models import CANDIDATE_HASH_MODEL_RULE, model_rule
    if (model_rule(report.get("observation_profile")) == CANDIDATE_HASH_MODEL_RULE
            and _n_models == 1 and isinstance(_model_names, (list, tuple)) and _model_names):
        bins.update(af2_model_name=str(_model_names[0]), af2_model_source="report")
    from ..af2_protocol import selected_protocol, protocol_hash
    expected_path = output_dir / "af2_expected_protocol.json"
    actual = report.get("scoring_protocol")
    expected = _read_identity(expected_path)
    verified = (isinstance(actual, dict) and actual.get("id") in {"af2_legacy_refold", "af2_refold"}
                and actual == expected and report.get("scoring_protocol_sha256") == protocol_hash(actual))
    input_identity = report.get("execution_input")
    expected_input = output_dir / "af2_expected_input.json"
    identity = _read_identity(expected_input)
    prediction = Path(predicted_pdb)
    input_path = Path(str(report.get("input_pdb") or ""))
    if not input_path.is_absolute():
        input_path = output_dir / input_path
    input_sha = hashlib.sha256(input_path.read_bytes()).hexdigest() if input_path.is_file() else None
    if not prediction.is_absolute():
        prediction = output_dir / prediction
    # Every recorded protocol requires
    # launch identity and prediction integrity. Only archives with no protocol
    # or identity records at all are kept as unrecorded (``legacy_unrecorded``).
    verified = (verified and isinstance(identity, dict)
                and all(identity.get(k) is not None for k in ("seed", "target_chain", "binder_chain"))
                and bool(identity.get("input_sha256")) and input_identity == identity
                and input_sha == identity["input_sha256"]
                and prediction.is_file()
                and report.get("prediction_sha256") == hashlib.sha256(prediction.read_bytes()).hexdigest())
    if audited_profile:
        verified = verified and audit_error is None and identity.get("observation_profile") == report.get("observation_profile")
        if verified:
            verified = identity.get("metric_reference_sha256") == report["metric_audit"]["metric_reference_sha256"]
    bins["scoring_protocol_status"] = "verified" if verified else "legacy_unrecorded"
    if verified:
        bins["scoring_protocol_id"] = actual["id"]
        from ..af2_models import scope_protocol
        bins["scoring_protocol_sha256"] = protocol_hash(scope_protocol(actual, report.get("observation_profile")))
    elif (expected_path.exists() or expected_input.exists() or input_identity is not None
          or selected_protocol() == "af2_refold" or actual is not None):
        bins["scoring_protocol_status"] = "missing_or_mismatched"
        bins["needs_canonical_score_conversion"] = "1"
        for key in ("pLDDT", "iPAE", "binder_scRMSD", "iptm", "ipTM"):
            if key in metrics:
                metrics["unverified_" + key] = metrics.pop(key)
    if ctx.refilter_role:
        bins["refilter_role"] = ctx.refilter_role
    if ctx.refilter_source_family:
        bins["refilter_source_family"] = ctx.refilter_source_family
    binder_chain = ""
    target_chains = ""
    numbering_map = None
    chain_map = None
    hotspots = ctx.hotspots or tuple(item.strip() for item in
        os.environ.get("TREX_AF2_HOTSPOTS", "").split(",") if item.strip())
    bins["af2_site_hotspot_source"] = "parser_context" if ctx.hotspots else "campaign_environment"
    try:
        prediction_path = Path(predicted_pdb)
        if not prediction_path.is_absolute():
            prediction_path = output_dir / prediction_path
        chain_map = resolve_prediction_chains(
            report, prediction_path, report_dir=output_dir,
            input_binder_chain=ctx.binder_chain or "",
            input_target_chains=ctx.target_chains_csv or "",
        )
        binder_chain = chain_map["binder_chain"]
        target_chains = ",".join(chain_map["target_chains"])
        predicted_pdb = str(prediction_path.resolve())
        try:
            numbering_map = resolve_target_residue_numbering(
                report, prediction_path, report_dir=output_dir, chain_map=chain_map)
            bins["af2_residue_numbering"] = "verified"
        except ChainIdentityError as exc:
            # Identical target subunits map by the runner's recorded segment order only.
            if not audited_profile:
                from ..campaign_profiles import goal_profile
                goal_profile()  # profile validation: raises on an unsupported value
            from ..af2_segment_numbering import segment_order_numbering
            try:
                numbering_map = segment_order_numbering(report, prediction_path, report_dir=output_dir,
                                                        chain_map=chain_map)
                bins["af2_residue_numbering"] = "verified_runner_segment_order"
            except ChainIdentityError:
                bins["af2_residue_numbering"] = f"unresolved: {exc}"
        if hotspots:
            try:
                unresolved = [h[len(UNRESOLVED_RESIDUE):] for h in hotspots if h.startswith(UNRESOLVED_RESIDUE)]
                if unresolved:  # Reported, never measured on another residue
                    raise ChainIdentityError(f"No verified design-frame residue for hotspot {', '.join(unresolved)}")
                if numbering_map is None:
                    raise ChainIdentityError("No verified AF2 residue numbering map")
                if not audited_profile:
                    from ..campaign_profiles import goal_profile
                    goal_profile()  # profile validation: raises on an unsupported value
                images = equivalent_cleft_images(
                    hotspots, report, chain_map, ctx,
                    input_numbering=_numbered_chain_residues(report_input_path(report, output_dir)))
                distances = {}
                for image in images:
                    for hotspot in image:
                        if hotspot in distances:
                            continue
                        mapped = numbering_map.get(hotspot)
                        if mapped is None:
                            raise ChainIdentityError(f"Hotspot {hotspot} has no AF2 residue mapping")
                        distances[hotspot] = hotspot_min_heavy_atom_distance(
                            prediction_path, binder_chain, mapped)
                # The cleft both hotspots engage best, ties by image index, exactly as
                # ``observations.geometry.structure_flags`` picks the occupied cleft. With a
                # single image (target-frame, any non-symmetric target) this is the configured cleft.
                per_image_max = [max(distances[h] for h in image) for image in images]
                _, index = min((value, i) for i, value in enumerate(per_image_max))
                engaged = images[index]
                closest = min(distances[hotspot] for hotspot in engaged)
                # The image is picked by max-of-min but the label is
                # read off by min inside it, and those two statistics can disagree. A
                # symmetry image must never make the reported contact *worse* than the
                # configured cleft's own, so fall back to the configured image when it is
                # closer.
                configured_closest = min(distances[h] for h in images[0])
                if index and configured_closest < closest:
                    index, engaged, closest = 0, images[0], configured_closest
                metrics["af2_hotspot_min_heavy_distance_A"] = closest
                metrics["af2_hotspot_direct_contact_5A"] = float(closest <= 5.0)
                metrics["af2_hotspot_near_10A"] = float(closest <= 10.0)
                label = ("direct_contact_5A" if closest <= 5.0 else
                    "near_site_10A" if closest <= 10.0 else "off_site_gt_10A")
                bins["af2_site_status"] = label if index == 0 else f"{label}@{CLEFT_IMAGE_TAG}{index}"
                bins["af2_site_metric_scope"] = "predicted_full_complex; diagnostic_only; not_strict_SU"
                bins["af2_site_distances_A"] = json.dumps(distances, sort_keys=True)
                if len(images) > 1:
                    bins["af2_site_cleft_engaged"] = ",".join(engaged)
                    # Archive-only: the selection statistic itself, so the choice of
                    # image stays reconstructible from the row.
                    bins["af2_site_image_max_A"] = json.dumps([round(v, 3) for v in per_image_max])
            except ChainIdentityError as exc:
                bins["af2_site_status"] = f"unresolved: {exc}"
        bins["af2_chain_identity"] = "verified"
    except ChainIdentityError as exc:
        bins["af2_chain_identity"] = "unresolved"
        bins["af2_chain_identity_error"] = str(exc)
        # No SU/strict credit without proving the predicted binder identity.
        # Preserve raw AF2 measurements only as diagnostic evidence.
        for key in ("pLDDT", "iPAE", "binder_scRMSD"):
            if key in metrics:
                metrics["unverified_" + key] = metrics.pop(key)
        for key in ("ipTM", "iptm"):
            if key in metrics:
                metrics["unverified_" + key] = metrics.pop(key)
        bins["needs_canonical_score_conversion"] = "1"
    relocation = target_aligned_binder_rmsd(report) if verified else None
    if relocation is not None:
        # Diagnostic only, never a strict criterion; reached only by a profile whose
        # strict RMSD is self-aligned. Compact: 2 decimals, angstroms.
        bins[TARGET_ALIGNED_RMSD_BIN] = f"{relocation:.2f}"
    if report.get("observation_profile") == "canonical_af2_binder_aligned" and verified:
        pose = report["metric_audit"].get("pose_diagnostics") or {}
        if "target_aligned_binder_rmsd_A" in pose:
            bins["af2_target_aligned_binder_rmsd_A"] = f"{pose['target_aligned_binder_rmsd_A']:.2f}"
    if binder_chain:
        bins["binder_chain"] = binder_chain
    if target_chains:
        bins["target_chains"] = target_chains
    artifacts = {"pdb_path": predicted_pdb} if predicted_pdb else {}
    if verified:
        artifacts["pdb_sha256"] = report["prediction_sha256"]
    artifacts["af2_report_path"] = str(report_path.resolve())
    artifacts["af2_report_sha256"] = hashlib.sha256(report_path.read_bytes()).hexdigest()
    if audited_profile:
        bins["observation_profile"] = report.get("observation_profile")
        valid = verified and chain_map is not None and canonical_metrics_valid(metrics)
        if _is_advisory:
            valid = verified and chain_map is not None and canonical_metrics_valid({
                key: metrics.get("refold_" + key) for key in ("pLDDT", "iPAE", "binder_scRMSD")})
        bins["evaluation_status"] = "complete" if valid else "incomplete"
        bins["canonical_evaluation_class"] = ("strict" if is_strict_success(metrics, policy=policy.values if policy else None)
                           else "valid_nonstrict") if valid and not _is_advisory else "unavailable"
        bins.update(record_binding(policy))
        bins["ph_admission_status"] = "observed" if valid and "iptm" in metrics and not _is_advisory else "incomplete"
        if iptm_problems:
            bins["iptm_status"] = "unavailable: " + "; ".join(iptm_problems)
        if not valid:
            bins["failure_reason"] = audit_error or "identity_or_metric_incomplete"
        audit = report.get("metric_audit") or {}
        for key in ("confidence_file", "confidence_sha256", "metric_reference_pdb", "metric_reference_sha256"):
            if key in audit:
                artifacts["af2_" + key] = audit[key]
    if chain_map is not None:
        artifacts["af2_prediction_chains"] = json.dumps(chain_map, sort_keys=True)
    if numbering_map is not None:
        artifacts["af2_target_residue_map"] = json.dumps(numbering_map, sort_keys=True)

    return [ResultRecord(
        result_id=rid,
        parent_ids=list(ctx.parent_ids),
        method_family=fam,
        target_id=ctx.target_id,
        metrics=metrics,
        gpu_h=AF2_REFILTER_GPU_H_PER_RUN,
        exit_status="ok",
        bins=bins,
        artifacts=artifacts,
        tick_id=(ctx.tick_id or None),
    )]

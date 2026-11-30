"""Process-isolated runner against the exact pinned native Proton implementation.

One context and placement per family, independently requested or paired arms; no dedup/ranking of
native arms. The frozen solver profile (target-frame acidic-ON or neutral-ON /
acidic-OFF) fixes target/comparison tokens; every non-binder chain is fixed
target context. Over-cap terminal outputs are recorded as inadmissible.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np

from ..af2_observation import file_sha256
from ..identity import atomic_json, digest, molecule_key, pose_identity
from .contracts import (UPSTREAM_COMMIT, ENGINE_SHA256, VOCAB_SHA256, CHECKPOINT_SHA256,
                        STAGE_A_FAMILIES, STAGE_B_FAMILIES, OUTPUTS_PER_BLOCK, paired_arms, arm_key,
                        canonical_edit_receipt)
from .plans import build_plan, choose_sites, noncenter_acid_state_tokens, normalization_diagnostics, scan_sites
from .profiles import profile_digest, is_official, configured_families, plan_profile, request_profile, tokens as profile_tokens
from .scores import Center, DirectedPotts, array_digest
from .structures import AA1, read_parent, reindex_parent, child_input, interface_candidates


def package_versions():
    return dict(sorted((d.metadata["Name"].lower().replace("_", "-"), d.version)
                       for d in importlib.metadata.distributions() if d.metadata.get("Name")))


def verify_runtime(manifest: dict) -> None:
    if manifest.get("schema") != "trex.proton-runtime.v1" or manifest.get("upstream_commit") != UPSTREAM_COMMIT:
        raise ValueError("Unpinned Proton runtime")
    paths = manifest["files"]
    required = {"engine": ENGINE_SHA256, "vocab": VOCAB_SHA256, "checkpoint": CHECKPOINT_SHA256}
    for label, expected in required.items():
        if paths.get(manifest[label]) != expected:
            raise ValueError(f"Incorrect pinned {label}")
    if len(paths) < 20 or manifest["hbplus"] not in paths:
        raise ValueError("Incomplete preprocessing/source manifest")
    for filename, expected in paths.items():
        if file_sha256(Path(filename)) != expected:
            raise ValueError(f"Runtime file changed: {filename}")
    if package_versions() != manifest["package_versions"]:
        raise ValueError("Proton dependency environment changed")
    rc = Path.home() / ".hbplusrc"
    if (file_sha256(rc) if rc.exists() else None) != manifest["hbplus_home_rc_sha256"]:
        raise ValueError("HBPLUS home configuration changed")
    if not os.access(manifest["hbplus"], os.X_OK):
        raise ValueError("HBPLUS is not executable")


def _native_array(x):
    return x.detach().cpu().numpy()


def _feature_hash(value):
    import torch
    from biotite.structure import AtomArray
    if isinstance(value, AtomArray):
        return {"atom_array": {"coordinates": array_digest(value.coord),
                "annotations": {name: _feature_hash(value.get_annotation(name))
                                for name in sorted(value.get_annotation_categories())},
                "bonds": _feature_hash(value.bonds.as_array()) if value.bonds is not None else None,
                "box": _feature_hash(value.box)}}
    if isinstance(value, torch.Tensor):
        return {"tensor": array_digest(_native_array(value))}
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return {"object_array_shape": list(value.shape), "values": _feature_hash(value.tolist())}
        return {"array": array_digest(value)}
    if isinstance(value, np.generic):
        return _feature_hash(value.item())
    if isinstance(value, dict):
        return {str(k): _feature_hash(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_feature_hash(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f"Unserializable feature type: {type(value).__name__}")


def prepare(request: dict, out: Path, runtime: dict):
    import torch
    import mpnn.inference_engines.potts_mpnn_ph as native
    if file_sha256(Path(native.__file__)) != ENGINE_SHA256:
        raise ValueError("Imported the wrong Proton engine")
    from .encoding import DESIGN_POSE, DECISION, backbone_only, from_request
    parent_path = Path(request["parent_pdb"])
    if file_sha256(parent_path) != request["parent_sha256"]:
        raise ValueError("Frozen parent changed")
    profile, targets = request_profile(request)
    binder = request["binder_chain"]
    target_arg = targets[0] if len(targets) == 1 else targets
    # Every target chain (e.g. a trimer A,B,C) is fixed context; only the
    # binder chain is designable (upstream designed_chains=[binder]).
    encoding = from_request(request)
    # ``design`` is the frozen design pose (metric reference, child backbone); ``parent`` is
    # the Potts encoding pose. They are the same object for the default design-pose context.
    design = read_parent(parent_path, binder, target_arg, require_sidechains=encoding is None)
    encoding_path = parent_path
    if encoding is None:
        parent = design
    else:
        if not backbone_only(design, binder):
            raise ValueError("Prediction encoding applies only to a backbone-only design pose")
        encoding_path = Path(encoding["pose_pdb"])
        if file_sha256(encoding_path) != encoding["pose_sha256"]:
            raise ValueError("Prediction encoding pose changed")
        parent = read_parent(encoding_path, binder, target_arg)
        if parent["sequences"] != design["sequences"]:
            raise ValueError("Prediction encoding pose chain sequences differ from the frozen design pose")
    mapping = reindex_parent(parent, out / "native_parent.pdb")
    atomic_json(out / "residue_map.json", mapping)
    candidates = interface_candidates(parent, binder, target_arg,
        counterdirection_atoms=profile["counterdirection_partner_atoms"],
        counterdirection_label=profile["counterdirection_label"],
        max_distance_A=None if is_official(profile) else 6.0)
    if not candidates:
        raise ValueError("no_interface_centers_under_frozen_CA_definition")
    os.environ["HBPLUS_PATH"] = runtime["hbplus"]
    torch.set_num_threads(int(request["cpu_threads"]))
    torch.manual_seed(0)
    # CPU solver/encoder is deliberate. A GPU profile requires separate qualification.
    engine = native.PottsMPNNPHEngine(checkpoint_path=runtime["checkpoint"],
                                    extended_vocab="v6", device="cpu",
                                    write_fasta=False, write_structures=False)
    start = time.monotonic()
    preprocessing = out / "preprocessing"
    preprocessing.mkdir()
    hbplus_calls = []
    original_run = subprocess.run
    def audited_subprocess(argv, *args, **kwargs):
        if not isinstance(argv, (tuple, list)) or str(argv[0]) != runtime["hbplus"]:
            return original_run(argv, *args, **kwargs)
        index = len(hbplus_calls)
        entry = {"argv": list(map(str, argv)), "input_files": {}}
        for p in set(map(str, argv[1:])):
            if p.endswith(".pdb") and Path(p).is_file():
                dst = preprocessing / f"hbplus_{index}_input.pdb"
                shutil.copyfile(p, dst)
                entry["input_files"][p] = file_sha256(dst)
        completed = original_run(argv, *args, **kwargs)
        entry["return_code"] = completed.returncode
        entry["outputs"] = {}
        for p in sorted(Path(kwargs["cwd"]).glob("*.hb2")):
            dst = preprocessing / f"hbplus_{index}_{p.name}"
            shutil.copyfile(p, dst)
            entry["outputs"][dst.name] = file_sha256(dst)
        hbplus_calls.append(entry)
        return completed
    try:
        subprocess.run = audited_subprocess
        with torch.no_grad():
            ctx = engine._build_context(str(out / "native_parent.pdb"), binder, base_seed=0)
    finally:
        subprocess.run = original_run
        atomic_json(preprocessing / "hbplus_calls.json", hbplus_calls)
    if not hbplus_calls or any(not c["outputs"] for c in hbplus_calls):
        raise ValueError("Fresh HBPLUS preprocessing was not observed")
    if ctx.V != 30 or str(ctx.device) != "cpu":
        raise ValueError("Wrong vocabulary or device")
    positions = ctx.chainA_all_idx.tolist()
    if ctx.decode_canonical(ctx.S_native, positions) != parent["sequences"][binder]:
        raise ValueError("Encoded binder sequence changed")
    tp = [p for p in range(ctx.L) if p not in set(positions)]
    by_chain = {c: [p for p in tp if str(ctx.token_aa.chain_id[p]) == c] for c in targets}
    if sorted(p for rows in by_chain.values() for p in rows) != tp:
        raise ValueError("Encoded context has a chain outside binder/target context")
    for chain, rows in by_chain.items():
        if ctx.decode_canonical(ctx.S_native, rows) != parent["sequences"][chain]:
            raise ValueError("Encoded target sequence changed")
    for chain, rows in parent["chains"].items():
        actual = [i for i in range(ctx.L) if str(ctx.token_aa.chain_id[i]) == chain]
        if len(actual) != len(rows):
            raise ValueError("Preprocessing changed residue coverage")
        for index, (i, row) in enumerate(zip(actual, rows), 1):
            if int(ctx.token_aa.res_id[i]) != index or str(ctx.token_aa.res_name[i]) != row["name"]:
                raise ValueError("Native residue map does not round-trip")
            atom = str(ctx.token_aa.atom_name[i])
            if atom not in row["atoms"] or not np.array_equal(
                    np.asarray(ctx.token_aa.coord[i], dtype=np.float32),
                    np.asarray(row["atoms"][atom], dtype=np.float32)):
                raise ValueError("Native token coordinates differ from frozen design pose")
    token_names = [str(ctx.encoding.idx_to_token[i]) for i in range(ctx.V)]
    canonical = [AA1.get(str(ctx.encoding.idx_to_token[int(ctx.canonical_map[i])]), "X")
                 for i in range(ctx.V)]
    for target_token, comparison in profile["criteria"]["dep_map"].items():
        if canonical[ctx.encoding.token_to_idx[target_token]] != canonical[ctx.encoding.token_to_idx[comparison[0]]]:
            raise ValueError("Proton canonical round-trip failed")
    model = DirectedPotts.from_native(_native_array(ctx.scorer.etab_out), ctx.eidx_np)
    native_s = _native_array(ctx.S_native)
    if not math.isclose(model.hamiltonian(native_s), ctx.scorer.H_of(ctx.S_native), rel_tol=2e-6, abs_tol=2e-4):
        raise ValueError("Native whole H disagrees with independent directed accounting")
    np.savez_compressed(out / "encoded_context.npz", etab=_native_array(ctx.scorer.etab_out),
                        indices=ctx.eidx_np, native_sequence=native_s,
                        canonical_map=_native_array(ctx.canonical_map),
                        free_mask=_native_array(ctx.free_mask), binder_positions=np.array(positions))
    context = {"schema": "trex.proton-context.v1", "parent_sha256": design["sha256"],
               "parent_pose_identity": pose_identity(encoding_path, target_chains=targets, binder_chain=binder),
               "residue_map_sha256": digest(mapping), "runtime_manifest_hash": digest(runtime),
               "potts_table_hash": model.context_hash, "native_assignment_hash": array_digest(native_s),
               "encoded_context_sha256": file_sha256(out / "encoded_context.npz"),
               "post_forward_feature_hash": digest(_feature_hash(ctx.network_input["input_features"])),
               "token_names": token_names, "canonical_map": canonical,
               "binder_positions": positions, "target_positions": tp,
               "interface_candidates": candidates, "encoder_seed": 0, "structure_noise": 0.0,
               "target_chains": list(targets),
               "solver_profile": {"profile_id": profile["profile_id"],
                                  "sha256": profile_digest(profile)},
               "device": "cpu", "vocab": "v6", "preprocessing": "fresh_HBPLUS_EV6_native_pipeline",
               "preparation_wall_s": time.monotonic() - start}
    context["adapter_source_hashes"] = {p.name: file_sha256(p)
        for p in sorted(Path(__file__).parent.glob("*.py"))}
    context["encoding_context"] = ({"profile_id": DESIGN_POSE, "encoding_pose_sha256": design["sha256"]}
                                   if encoding is None else
                                   {"profile_id": encoding["profile_id"], "decision": DECISION,
                                    "encoding_pose_sha256": parent["sha256"], "design_pose_sha256": design["sha256"],
                                    "metric_reference_sha256": design["sha256"],
                                    "child_input_basis": "frozen_design_pose_backbone"})
    # Execution timestamps, paths and compressed-file bytes are provenance, not
    # biological/computational design identity. The complete tables and native
    # token assignment remain content-addressed.
    context["encoded_context_id"] = digest({"schema": "trex.proton-encoded-identity.v1",
        "parent_pose": context["parent_pose_identity"], "tables": model.context_hash,
        "native_assignment": context["native_assignment_hash"],
        "free_mask": array_digest(_native_array(ctx.free_mask)),
        "binder_positions": positions, "tokens": token_names, "canonical": canonical,
        "checkpoint": CHECKPOINT_SHA256, "engine": ENGINE_SHA256, "vocab": VOCAB_SHA256,
        "adapter_source_hashes": context["adapter_source_hashes"],
        "runtime_file_hashes": sorted(runtime["files"].values()),
        "package_versions": runtime["package_versions"],
        # A versioned non-default context is part of the encoded identity (absent = design pose).
        **({} if encoding is None else {"encoding_context_profile": encoding["profile_id"]})})
    atomic_json(out / "context.json", context)
    return engine, native, ctx, model, parent, context, profile, targets, design


def design_group(engine, native, ctx, model, parent, context, family, out, *,
                 profile, targets, prepare_only=False, expected_plan=None, design_parent=None, arms=None):
    """``parent`` is the Potts encoding pose; ``design_parent`` (default ``parent``) is the
    frozen design pose that every child backbone and metric reference comes from."""
    design_parent = parent if design_parent is None else design_parent
    from .contracts import validate_arms
    arms = paired_arms() if arms is None else validate_arms(arms)
    import torch
    specs = profile_tokens(profile, family)
    target_idx = [int(ctx.encoding.token_to_idx[c["target"]]) for c in specs]
    comparison_idx = [int(ctx.encoding.token_to_idx[c["comparison"][0]]) for c in specs]
    binder_positions = context["binder_positions"]
    binder_index = {p: i for i, p in enumerate(binder_positions)}
    native_assignment = _native_array(ctx.S_native)
    candidates = context["interface_candidates"]
    if is_official(profile):
        region = set(ctx.region_mask(profile['criteria']['placement_region']).nonzero().flatten().tolist())
        candidates = [s for s in candidates if ctx.binder_pos_of_res_id(s['native_res_id']) in region]
    # Rank exactly once against original assignment; lower conditional gap first.
    scans = [scan_sites(model, native_assignment, candidates, binder_positions,
                        context_position_of=ctx.binder_pos_of_res_id, free=lambda p: bool(ctx.free_mask[p]),
                        target_idx=t, comparison_idx=c) for t, c in zip(target_idx, comparison_idx)]
    if not all(scans):
        raise ValueError("no_free_interface_center")
    sites = choose_sites(scans)
    binder_sequence = parent["sequences"][ctx.binder_chain]
    centers = {s["binder_position"]: spec["family"] for s, spec in zip(sites, specs)}
    center_edits = sum(binder_sequence[pos] != letter for pos, letter in centers.items())
    cap = None if is_official(profile) else min(20, len(binder_positions))
    remaining = profile["criteria"]["max_mutations"] if is_official(profile) else cap - center_edits
    if not is_official(profile) and remaining <= 0:
        raise ValueError("no_designable_neighbors")  # never pass native max_mutations=0 sentinel
    values = copy.deepcopy(profile["criteria"])
    if is_official(profile):
        values.pop("center_types", None)  # Explicit source-bound positions implement this selected composition.
    values.update(combined_lambda=0.0, max_mutations=remaining, center_count=len(sites),
                  explicit_centers=[{"res_id": s["native_res_id"], "protonation_type": spec["target"]}
                                    for s, spec in zip(sites, specs)])
    crit = native.PHDesignCriteria(**values)
    pins = [engine._pin(ctx, crit, s["context_position"], spec["target"]) for s, spec in zip(sites, specs)]
    plan = native._finalize_plan(ctx, crit, pins)
    if plan is None or not plan.designable:
        raise ValueError("no_designable_neighbors")
    valid = ctx.valid_aa_mask(crit.forbidden_tokens)
    allowed = valid.nonzero().flatten().tolist()
    forbidden = {"UNK", "HIS-A", "ASP-A", "GLU-A"}
    if forbidden & {context["token_names"][a] for a in allowed}:
        raise ValueError("Ambiguous/unknown token in allowed mask")
    pinned = ctx.S_native.clone()
    for site, t in zip(sites, target_idx):
        pinned[site["context_position"]] = t
    model_centers = sorted((Center(int(s["context_position"]), t, (c,))
                            for s, t, c in zip(sites, target_idx, comparison_idx)), key=lambda c: c.position)
    center_positions = {c.position for c in model_centers}
    pinned_np = _native_array(pinned)
    scales = native._block_zscales(ctx, crit, valid, pinned, plan.designable, plan.pins, False)
    if not all(math.isfinite(x) and x > 0 for x in scales):
        raise ValueError("Invalid frozen normalization")
    normal = {"sdH": scales[0], "sdSel": scales[1], "sdGlob": scales[2],
              "mode": "pooled_within_block_spread", "floor": 1e-6, "empty_spread": 1.0,
              "blocks": [native._block_partners(ctx, i, set(plan.designable), crit.block_size)
                         for i in plan.designable]}
    # Same single-mutation tables the pinned normalization pools over; an axis
    # whose rows never vary has an empty/unit or floored spread.
    d_h, d_sel, _ = native._block_mutation_tables(ctx, valid, pinned, plan.designable, plan.pins, False)
    finite_h = d_h[:, valid][torch.isfinite(d_h[:, valid])]
    diagnostics = normalization_diagnostics(scales,
        selective_rows_vary=bool((d_sel.abs().sum(1) > 0).any()),
        stability_rows_vary=bool((finite_h.abs() > 0).any()))
    group = build_plan(profile, family=family, context=context, potts_table_hash=model.context_hash,
                       scans=scans, sites=sites, pins=[asdict(pin) for pin in pins],
                       designable_context=plan.designable,
                       designable_binder=[binder_index[i] for i in plan.designable],
                       cap=cap, allowed=allowed, pinned_assignment=pinned_np.tolist(), normalization=normal,
                       criteria_template=asdict(crit), target_chains=targets,
                       encoding_context=context.get("encoding_context"))
    group_id = digest(group)
    group["comparison_group_id"] = group_id
    if expected_plan is not None and digest(group) != digest(expected_plan):
        raise ValueError("Reconstructed tables/center/mask/normalization differ from approved frozen plan")
    out.mkdir()
    atomic_json(out / "center_plan.json", group)
    diagnostics["comparison_group_id"] = group_id
    atomic_json(out / "normalization_diagnostics.json", diagnostics)
    base_sel = model.selective(pinned_np, model_centers, binder_positions)
    base_h = model.stability(pinned_np, plan.designable)
    baseline = {"kind": "counterfactual_pinned_baseline", "H_stab": base_h,
                "final_potts_energy": model.hamiltonian(pinned_np), **base_sel,
                **_linkage_columns(base_sel), "L_observation": None,
                "canonical_sequence": ctx.decode_canonical(pinned, binder_positions)}
    atomic_json(out / "pinned_baseline.json", baseline)
    if prepare_only:
        return {"comparison_group_id": group_id, "family": family, "status": "prepared",
                "complete_arms": 0, "required_arms": len(arms),
                "center_plan_sha256": file_sha256(out / "center_plan.json"),
                "normalization_diagnostics_sha256": file_sha256(out / "normalization_diagnostics.json")}
    outcomes = []
    native_hash = array_digest(_native_array(ctx.S_native))
    # The worker is single-threaded at Python level. Observe actual native normalization
    # calls rather than replacing the solver or its frozen spread calculation.
    original_normalize = native._block_zscales
    calls = []
    def checked_normalize(*args, **kwargs):
        result = original_normalize(*args, **kwargs)
        if result != scales or not torch.equal(args[3], pinned):
            raise ValueError("Paired solver changed normalization/start assignment")
        calls.append(list(result))
        return result
    native._block_zscales = checked_normalize
    try:
        for ordinal, arm in enumerate(arms):
            key = arm_key(group_id, arm)
            directory = out / key; directory.mkdir()
            start = time.monotonic()
            result = {"design_key": key, "comparison_group_id": group_id, **arm,
                      "final_emission_ordinal": ordinal, "status": "incomplete",
                      **_encoding_receipt(context)}
            atomic_json(directory / "receipt.json", result)
            try:
                arm_crit = native.PHDesignCriteria(**{**values, "combined_lambda": arm["lambda"]})
                trajectory = []
                before_calls = len(calls)
                sweep_counts = []
                previous_profile = sys.getprofile()
                def capture_native_return(frame, event, arg):
                    if event == "return" and frame.f_code is native._block_descent.__code__:
                        sweep_counts.append(frame.f_locals.get("rounds"))
                try:
                    # Observe the unmodified native solver's actual round count. No
                    # best-trajectory selection or replacement termination criterion.
                    sys.setprofile(capture_native_return)
                    with torch.no_grad(), torch.random.fork_rng(devices=[]):
                        torch.manual_seed(arm["solver_seed"])
                        seq = native._block_descent(ctx, arm_crit, valid, plan.pins, plan.designable,
                                                   pinned, random.Random(arm["solver_seed"]), trajectory)
                finally:
                    sys.setprofile(previous_profile)
                if len(sweep_counts) != 1 or type(sweep_counts[0]) is not int or not 1 <= sweep_counts[0] <= arm_crit.block_max_rounds:
                    raise ValueError("Native solver termination could not be observed")
                if len(calls) != before_calls + 1 or array_digest(_native_array(ctx.S_native)) != native_hash:
                    raise ValueError("Solver context mutated or normalization not observed")
                s = _native_array(seq)
                outside = sorted(set(range(ctx.L)) - set(plan.designable) - center_positions)
                if (not np.array_equal(s[outside], pinned_np[outside])
                        or any(int(s[c.position]) != c.target for c in model_centers)):
                    raise ValueError("Solver changed target/frozen context/center")
                if any(int(s[i]) not in allowed for i in plan.designable):
                    raise ValueError("Solver emitted forbidden token")
                canonical = ctx.decode_canonical(seq, binder_positions)
                edits = canonical_edit_receipt(binder_sequence, canonical, centers,
                                               group["designable_binder_positions"], cap=cap)
                over_cap = edits.pop("canonical_edit_cap_exceeded")
                score = model.selective(s, model_centers, binder_positions)
                native_sel = native._selective_energy_sum(ctx, seq, plan.pins)
                h = model.stability(s, plan.designable)
                whole_h = model.hamiltonian(s)
                if not math.isclose(score["selective_energy"], native_sel, rel_tol=2e-5, abs_tol=2e-4):
                    raise ValueError("Selective decomposition differs from native")
                if not math.isclose(h - base_h, whole_h - baseline["final_potts_energy"], rel_tol=2e-5, abs_tol=2e-4):
                    raise ValueError("Boundary H_stab delta differs from whole H delta")
                if not math.isclose(whole_h, ctx.scorer.H_of(seq), rel_tol=2e-6, abs_tol=2e-4):
                    raise ValueError("Native final whole H differs")
                z_h = (h - base_h) / scales[0]
                z_sel = (score["selective_energy"] - base_sel["selective_energy"]) / scales[1]
                token_sequence = ctx.extended_tokens(seq, binder_positions)
                result.update(canonical_sequence=canonical,
                              canonical_sequence_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
                              molecule_key=molecule_key(canonical),
                              token_assignment=s.tolist(), token_sequence=token_sequence,
                              noncenter_acid_state_tokens=noncenter_acid_state_tokens(
                                  token_sequence, center_binder_positions=list(centers),
                                  designable_binder_positions=group["designable_binder_positions"],
                                  pinned_tokens=ctx.extended_tokens(pinned, binder_positions),
                                  desired_direction=profile["desired_direction"]),
                              **edits, **score, **_linkage_columns(score), H_stab=h, final_potts_energy=whole_h,
                              standardized_delta_H_stab=z_h, standardized_delta_selective=z_sel,
                              objective_delta=(1 - arm["lambda"]) * z_h + arm["lambda"] * z_sel,
                              normalization=normal, normalization_spread=
                                  {k: diagnostics[k] for k in ("stability_axis", "selective_axis")},
                              native_selective_energy=float(native_sel),
                              upstream_input_mask_global_protonation_dH=native._global_protonation_dH(ctx, seq),
                              **model.final_sequence_protonation_gap(s, binder_positions,
                                   context["canonical_map"], ctx.encoding.token_to_idx),
                              accepted_move_records=max(0, len(trajectory) - 1),
                              termination_detail="native_endpoint_after_no_change_or_max_rounds",
                              actual_sweep_count=sweep_counts[0],
                              attempted_block_updates=sweep_counts[0] * len(plan.designable))
                if is_official(profile):
                    result['standardized_stability_selectivity_delta'] = result.pop('objective_delta')
                    result['objective_components_note'] = 'Reported delta excludes the native repetitive-window penalty; not the full optimization objective'
                    result['output_seed_semantics'] = profile['output_semantics']
                    result['native_max_mutations'] = remaining
                    result['native_mutation_cap_semantics'] = 'noncenter_designable_positions; 0 means unlimited'
                    result['noncenter_canonical_edit_count'] = sum(
                        binder_sequence[p] != canonical[p] for p in group['designable_binder_positions'])
                if over_cap:
                    # Valid terminal output over the center-inclusive cap.
                    # Keep sequence/edits/scores; no child structure, never enters L.
                    result.update(status="inadmissible", inadmissible_reason="canonical_edit_cap_exceeded")
                else:
                    # The child's AF2 input is the frozen design backbone, and its metric
                    # reference the frozen design pose, whatever pose encoded the context.
                    result.update(status="complete", **child_input(design_parent, ctx.binder_chain, canonical,
                                                                    directory / "child_input.pdb"))
                atomic_json(directory / "native_trajectory.json", trajectory)
                (directory / "canonical.fasta").write_text(f">{key}\n{canonical}\n")
                (directory / "tokens.fasta").write_text(f">{key}\n{' '.join(result['token_sequence'])}\n")
            except Exception as exc:
                result.update(status="incomplete", failure_reason=type(exc).__name__ + ": " + str(exc))
            result["wall_s"] = time.monotonic() - start
            atomic_json(directory / "receipt.json", result)
            outcomes.append(result)
    finally:
        native._block_zscales = original_normalize
    summary = {"comparison_group_id": group_id, "family": family,
               "arm_receipts": [{"design_key": r["design_key"], "status": r["status"],
                                 "receipt_sha256": file_sha256(out / r["design_key"] / "receipt.json")}
                                for r in outcomes],
               "complete_arms": sum(r["status"] == "complete" for r in outcomes),
               "inadmissible_arms": sum(r["status"] == "inadmissible" for r in outcomes),
               "terminal_arms": sum(r["status"] in {"complete", "inadmissible"} for r in outcomes),
               "required_arms": len(arms), "native_normalization_calls": calls,
               "distinct_canonical_sequences": len({r["canonical_sequence"] for r in outcomes
                                                     if r["status"] == "complete"}),
               "L_evaluation_status": "not_started", "PH_parent_admission": "not_qualified",
               **_encoding_receipt(context)}
    atomic_json(out / "group_receipt.json", summary)
    return summary


def _encoding_receipt(context: dict) -> dict:
    """Receipts of a non-default encoding context name it (design-pose receipts carry no field)."""
    value = context.get("encoding_context") or {}
    if value.get("profile_id", "design_pose_v1") == "design_pose_v1":
        return {}
    return {"encoding_context_profile": value["profile_id"],
            "encoding_pose_sha256": value["encoding_pose_sha256"]}


def _linkage_columns(score: dict) -> dict:
    """Flat archive columns of the S_sel decomposition; the sum is S_sel."""
    parts = score["interface_linkage_diagnostic"]
    return {"S_self": parts["self"], "S_binder_neighbors": parts["binder_neighbors"],
            "S_target_neighbors": parts["target_neighbors"]}


def run(request: dict, out: Path):
    fields = {"mode", "runtime_manifest", "runtime_manifest_sha256", "parent_pdb", "parent_sha256",
              "binder_chain", "cpu_threads", "families"}
    mode = request.get("mode")
    # Single-chain target-frame requests: exactly target_chain and no profile fields.
    # Profile-bound requests (multichain): target_chains + frozen profile.
    profile, targets = request_profile(request)
    fields |= {"target_chain"} if "target_chain" in request else {"target_chains"}
    if "solver_profile_sha256" in request:
        fields |= {"solver_profile", "solver_profile_sha256"}
        if "solver_profile_payload" in request:
            fields.add("solver_profile_payload")
    if mode in {"prepare_centers", "paired_qualification", "campaign_design"}:
        fields |= {"parent_registration", "parent_registration_sha256"}
    if mode in {"paired_qualification", "campaign_design"}:
        fields |= {"center_plan", "center_plan_sha256"}
    if mode == 'campaign_design':
        from .contracts import request_arms
        request_arms(request)  # validates representation and seed range without expansion
        fields |= {'conditions'} if 'conditions' in request else {'arms'}
    from .encoding import from_request, matches_registration
    if "encoding_context_profile" in request or "encoding_pose_pdb" in request or "encoding_pose_sha256" in request:
        fields |= {"encoding_context_profile", "encoding_pose_pdb", "encoding_pose_sha256"}
    request_encoding = from_request(request)
    if set(request) != fields or mode not in {"qualification_only", "prepare_centers", "paired_qualification", "campaign_design"}:
        raise ValueError("Unknown or incomplete native qualification request schema")
    expected_plan = None
    if mode != "qualification_only":
        registration_path = Path(request["parent_registration"])
        if file_sha256(registration_path) != request["parent_registration_sha256"]:
            raise ValueError("Parent registration changed")
        registration = json.loads(registration_path.read_text())
        if (registration["admission"]["status"] != "admissible"
                or registration["frozen_parent"]["sha256"] != request["parent_sha256"]):
            raise ValueError("Parent is not admitted for this pose")
        if not matches_registration(request_encoding, registration):
            raise ValueError("Request encoding context differs from the registered parent")
    if mode in {"paired_qualification", "campaign_design"}:
        plan_path = Path(request["center_plan"])
        if file_sha256(plan_path) != request["center_plan_sha256"]:
            raise ValueError("Registered center plan changed")
        expected_plan = json.loads(plan_path.read_text())
        if request["families"] != [expected_plan["family"]]:
            raise ValueError("One launch must execute one registered paired block")
        if profile_digest(plan_profile(expected_plan)) != profile_digest(profile):
            raise ValueError("Registered plan belongs to another solver profile/direction")
    if type(request["cpu_threads"]) is not int or request["cpu_threads"] < 1 or (not is_official(profile) and request["cpu_threads"] > 8):
        raise ValueError("Invalid CPU thread count")
    families = request["families"]
    if (not families or len(set(families)) != len(families)
            or not set(families) <= set(configured_families(profile))):
        raise ValueError("Invalid qualification families")
    runtime_path = Path(request["runtime_manifest"])
    if file_sha256(runtime_path) != request["runtime_manifest_sha256"]:
        raise ValueError("Runtime manifest changed")
    runtime = json.loads(runtime_path.read_text())
    verify_runtime(runtime)
    if mode in {"paired_qualification", "campaign_design"} and out.is_dir():
        if any(out.iterdir()):
            raise ValueError("Refusing to overwrite an existing native attempt")
    else:
        out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / "request.json", request)
    from .contracts import request_arms
    arms = request_arms(request)
    start = time.monotonic()
    try:
        engine, native, ctx, model, parent, context, profile, targets, design = prepare(request, out, runtime)
        groups = []
        for family in families:
            try:
                groups.append(design_group(engine, native, ctx, model, parent, context, family, out / family,
                                           profile=profile, targets=targets,
                                           prepare_only=mode == "prepare_centers", expected_plan=expected_plan,
                                           design_parent=design, arms=arms))
            except Exception as exc:
                failure = {"family": family, "complete_arms": 0, "terminal_arms": 0,
                           "required_arms": len(arms),
                           "status": "incomplete", "reason": type(exc).__name__ + ": " + str(exc)}
                (out / family).mkdir(exist_ok=True)
                atomic_json(out / family / "preparation_failure.json", failure)
                groups.append(failure)
        if mode == "prepare_centers":
            status = "prepared" if all(g.get("status") == "prepared" for g in groups) else "incomplete"
        else:
            # Over-cap outputs are valid terminal endpoints recorded as inadmissible.
            status = ("passed_native_contract" if all(g["terminal_arms"] == len(arms) for g in groups)
                      else "incomplete")
        result = {"status": status, "groups": groups, "production_qualified": False,
                  "L_bridge_qualified": False, "wall_s": time.monotonic() - start,
                  "solver_profile": profile["profile_id"],
                  "runtime_manifest_hash": digest(runtime), "request_hash": digest(request)}
    except Exception as exc:
        result = {"status": "failed", "error": type(exc).__name__ + ": " + str(exc),
                  "production_qualified": False, "wall_s": time.monotonic() - start}
        atomic_json(out / "run_result.json", result)
        raise
    atomic_json(out / "run_result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(json.loads(args.request.read_text()), args.output)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] in {"passed_native_contract", "prepared"} else 1


if __name__ == "__main__":
    sys.exit(main())

"""Two-target native output: one sequence record, explicitly scoped evidence.

Per-final isolation as in the single-target parser: one bad final (identity,
metric association, incomplete target set, WT restoration, structure) becomes a
``not_eligible`` ledger entry; launch-level integrity failures still raise.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from trex.output_parsers.native_ledger import make_entry, LEDGER_FILENAME
from trex.schemas import ResultRecord

from . import BACKEND_REVISION
from .structures import contained, normalize_complex, sha256, write_once


def split_metrics(row, states, metrics_fn, violations=None):
    names = row.get("targets", "").split(";")
    expected = [s["name"] for s in sorted(states, key=lambda s: (-s["weight"], s["name"]))]
    if names != expected:
        raise ValueError("CSV target order differs from declared weight/name order")
    weights = [float(x) for x in row.get("target_weights", "").split(";")]
    by_name = {s["name"]: s for s in states}
    if len(weights) != len(names) or any(
        not math.isfinite(w) or not math.isclose(w, by_name[n]["weight"], rel_tol=1e-5)
        for n, w in zip(names, weights)
    ):
        raise ValueError("CSV target weights differ from launch")
    scoped = {name: {} for name in names}
    shared = {}
    skip = {"design", "hash", "rank", "trajectory", "targets", "target_weights", "Timing",
            "Binder_Sequence", "Target_Sequence", "failed_filters", "outcome"}
    for key, raw in row.items():
        if key in skip or not raw:
            continue
        if ";" not in raw:
            # A scalar may be binder-wide or have unspecified scope. Never
            # broadcast it into two target-specific measurements.
            shared[key] = raw
            continue
        cells = raw.split(";")
        if len(cells) != len(names):
            raise ValueError(f"Multitarget metric has the wrong number of cells: {key}")
        for name, value in zip(names, cells):
            if value.strip():
                scoped[name][key] = value
    if violations is None:
        return {name: metrics_fn(values) for name, values in scoped.items()}, metrics_fn(shared)
    # Out-of-unit cells are dropped and named per state, never fatal for the final.
    per_state = {}
    for name, values in scoped.items():
        found = []
        per_state[name] = metrics_fn(values, found)
        violations.extend(f"{name}:{item}" for item in found)
    found = []
    shared_metrics = metrics_fn(shared, found)
    violations.extend(f"shared:{item}" for item in found)
    return per_state, shared_metrics


def _launch_checks(root, context, manifest, settings):
    """Launch-level integrity (raises; the whole directory is untrusted)."""
    profile = manifest["target_profile"]
    if sha256(contained(root, root / "target_profile.json")) != profile["profile_sha256"]:
        raise ValueError("Target profile snapshot changed after launch")
    states = profile["states"]
    primary = profile["primary"]
    if len(states) != 2 or len({s["name"] for s in states}) != 2:
        raise ValueError("Malformed two-target manifest")
    native = {s["name"]: s for s in settings["targets"]}
    if set(native) != {s["name"] for s in states}:
        raise ValueError("Settings and manifest target sets differ")
    for state in states:
        snapshot = contained(root, root / state["input_file"])
        if sha256(snapshot) != state["target"]["sha256"]:
            raise ValueError("Profile target snapshot changed after launch")
        supplied = native[state["name"]]
        declared_path = Path(supplied["target_path"])
        if (declared_path.name != snapshot.name or declared_path.parent != Path(settings["project_folder"])
                or supplied["chains"] != state["target"]["chain"]
                or supplied["weight"] != state["weight"] or supplied["objective"] != "target"):
            raise ValueError("Settings and manifest target identity/weight differ")
    main = next(s for s in states if s["name"] == primary)
    if context is not None and (main["target_id"] != context.target_id or any(
        main["target"][k] != manifest["target"][k]
        for k in ("sha256", "chain", "sequence", "residue_numbers")
    )):
        raise ValueError("Primary target identity differs from campaign")
    return profile, states, primary, main


def parse_multitarget(root, context, manifest, settings, rows_fn, identity_fn, metrics_fn,
                      *, native=None, write=True):
    from .parser import EMISSION_SOURCE, STAGE_RANK, _failed, _molecule, _reason, _timing_start
    profile, states, primary, main = _launch_checks(root, context, manifest, settings)
    binder_chain = manifest["binder_chain"]
    native = native or {"filters": None, "protocol_key": None}
    entries, primaries, referenced = [], {}, set()
    for stage, table, folder in (
        ("refolded", root / "2_Refolded/!_Refolded.csv", root / "2_Refolded/Complexes"),
        ("ranked", root / "3_Ranked/!_Ranked.csv", root / "3_Ranked"),
    ):
        table = contained(root, table)
        for index, row in enumerate(rows_fn(table)):
            design = (row.get("design") or "").strip()
            base = {"family": "bindcraft2", "native_stage": stage, "is_final": True,
                    "protocol_key": native.get("protocol_key"),
                    "emission_ordinal": index if stage == "refolded" else None,
                    "emission_source": EMISSION_SOURCE}
            failed, margins = _failed(row, stage, {"filters": None})  # names only; no margins
            provenance = {"stage": stage, "design": design, "table": str(table.relative_to(root)),
                          "row_index": index, "native_start_epoch": _timing_start(row)}
            try:
                # Identity validation is shared; target identities are checked separately.
                recipe, sequence = identity_fn({**row, "targets": "target"})
            except ValueError as exc:
                entries.append(make_entry(**base, native_outcome=(row.get("outcome") or "").strip() or stage,
                                          design=design or f"row{index}", eligibility="not_eligible",
                                          eligibility_reason=f"invalid_native_identity: {exc}",
                                          failed_filters=failed, failure_margins=margins,
                                          provenance=[provenance]))
                continue
            outcome = "accepted" if stage == "ranked" else row.get("outcome", "").strip()
            sources = {s["name"]: contained(root, folder / f'{design}_{s["name"]}.cif') for s in states}
            provenance["paths"] = {n: str(p.relative_to(root)) for n, p in sources.items()}
            common = dict(base, native_outcome=outcome or "unknown", design=design,
                          failed_filters=failed, failure_margins=margins, sequence=sequence,
                          molecule=_molecule(sequence))
            extra = {"recipe": recipe, "requested_length_range": settings.get("binder_lengths"),
                     "forced_targeting": bool(manifest.get("forced_targeting")),
                     "target_states": [s["name"] for s in states]}
            if any(not p.is_file() or not p.stat().st_size for p in sources.values()):
                # Preserve all native artifacts, but incomplete target sets are
                # not represented as completed joint predictions.
                entries.append(make_entry(**common, eligibility="not_eligible",
                                          eligibility_reason="incomplete_target_set: a state structure is missing",
                                          provenance=[provenance], extra=extra))
                continue
            referenced.update(p.resolve() for p in sources.values())
            try:
                if not settings["binder_lengths"][0] <= len(sequence) <= settings["binder_lengths"][1]:
                    raise ValueError("Output binder length is outside requested range")
                violations = []
                metrics, shared = split_metrics(row, states, metrics_fn, violations)
                if violations:
                    extra["native_unit_violation"] = "; ".join(violations)[:500]
                if outcome not in {"accepted", "passed", "rejected"}:
                    raise ValueError("Missing/unrecognized native candidate outcome")
                normalized = {s["name"]: normalize_complex(sources[s["name"]], s["target"], sequence,
                                                           design, binder_chain) for s in states}
            except Exception as exc:  # per-final isolation (KeyboardInterrupt/SystemExit not caught)
                entries.append(make_entry(**common, eligibility="not_eligible", eligibility_reason=_reason(exc),
                                          provenance=[provenance], extra=extra))
                continue
            hashes = {n: hashlib.sha256(v[0].encode()).hexdigest() for n, v in normalized.items()}
            key = (recipe, sequence)
            extra.update(wt_target_restoration="verified", normalized_coordinate_sha256=hashes)
            if key in primaries:
                entry = primaries[key]
                if entry["normalized_coordinate_sha256"] != hashes:
                    entries.append(make_entry(**common, eligibility="not_eligible",
                                              eligibility_reason=("ambiguous_duplicate_pose: same recipe/sequence "
                                                                  "with different normalized structures"),
                                              provenance=[provenance], extra=extra))
                    continue
                entry["provenance"].append(provenance)
                entry.setdefault("stage_outcomes", {entry["native_stage"]: entry["native_outcome"]})
                entry["stage_outcomes"][stage] = outcome
                if STAGE_RANK[stage] >= STAGE_RANK[entry["native_stage"]]:
                    entry["native_outcome"] = outcome
                if stage == "ranked":
                    entry["ranked_design"] = design
                entry["duplicate_resolution"] = "molecule+pose+protocol"
                continue
            entry = make_entry(**common, eligibility="eligible", provenance=[provenance], extra=extra)
            entry["_build"] = {"row": row, "metrics": metrics, "shared": shared, "normalized": normalized,
                               "sources": sources, "table": table, "stage": stage}
            if stage == "ranked":
                entry["ranked_design"] = design
            primaries[key] = entry
            entries.append(entry)
    records = []
    for entry in entries:
        build = entry.pop("_build", None)
        if build is None or context is None:
            continue
        try:
            records.append(_record(root, context, manifest, profile, states, primary, main,
                                   binder_chain, entry, build, write=write))
        except Exception as exc:  # per-final isolation
            entry.update(eligibility="not_eligible", eligibility_reason=_reason(exc), result_id=None)
    return entries, records, referenced


def _record(root, context, manifest, profile, states, primary, main, binder_chain, entry, build, *, write):
    from .parser import failed_filters_bin
    recipe, sequence, stage = entry["recipe"], entry["binder_sequence"], build["stage"]
    row, metrics, shared, normalized, sources = (build[k] for k in ("row", "metrics", "shared",
                                                                       "normalized", "sources"))
    result_id = "bc2_" + hashlib.sha256(json.dumps(
        [context.target_id, context.candidate_id, profile["profile_sha256"], recipe, sequence],
        separators=(",", ":")
    ).encode()).hexdigest()[:24]
    artifacts, evidence = {}, []
    all_metrics = {k.replace("bindcraft2_native_", "bindcraft2_native_shared_", 1): v
                   for k, v in shared.items()}
    for state in states:
        name = state["name"]
        pdb = contained(root, root / "trex_candidates" / f"{result_id}_{name}.pdb")
        mapping = pdb.with_suffix(".chain-map.json")
        if write:
            write_once(pdb, normalized[name][0])
            write_once(mapping, json.dumps(normalized[name][1], indent=2, sort_keys=True) + "\n")
        artifacts[f"{name}_pdb_path"] = str(pdb)
        artifacts[f"{name}_chain_map_path"] = str(mapping)
        all_metrics.update({k.replace("bindcraft2_native_", f"bindcraft2_native_{name}_", 1): v
                            for k, v in metrics[name].items()})
        evidence.append({"target_name": name, "target_id": state["target_id"],
                         "taxon_id": state["taxon_id"], "target_sha256": state["target"]["sha256"],
                         "evidence_type": "native_structure_prediction", "prediction_pH": None,
                         "metrics": metrics[name], "pdb_path": str(pdb),
                         "source_cif": str(sources[name]), "source_cif_sha256": sha256(sources[name])})
    evidence_path = contained(root, root / "trex_candidates" / f"{result_id}_{stage}.conditions.json")
    from trex.challenge_objectives import paired_objective
    joint = paired_objective(sequence, [
        {"name": state["name"], "target_sha256": state["target"]["sha256"],
         "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
         "protocol_id": "bc2:" + BACKEND_REVISION + ":" + manifest["settings_sha256"],
         "ipae": metrics[state["name"]].get("bindcraft2_native_i_pAE"),
         "ipae_unit": "fraction_of_31_angstrom"}
        for state in states], required_states=[s["name"] for s in states])
    if joint["reward"] is not None:
        all_metrics["bindcraft2_native_joint_interface_confidence"] = joint["reward"]
    if write:
        write_once(evidence_path, json.dumps({
            "schema": "trex.bindcraft2.condition-evidence.v1", "result_id": result_id,
            "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
            "binder_sequence": sequence, "backend_revision": BACKEND_REVISION,
            "target_profile_sha256": profile["profile_sha256"], "predicted_states": evidence,
            "shared_native_metrics": shared,
            "challenge_objective": joint,
            "requested_assays": [{**c, "status": "unmeasured", "value": None}
                                 for c in profile["evaluation_conditions"]],
            "pH_selectivity": "unmeasured", "cross_species_binding": "unmeasured",
            "binding_affinity": "unmeasured", "canonical_target": main["target_id"],
        }, indent=2, sort_keys=True) + "\n")
    entry["result_id"] = result_id
    artifacts.update(pdb_path=artifacts[f"{primary}_pdb_path"],
                     chain_map_path=artifacts[f"{primary}_chain_map_path"],
                     cif_path=str(sources[primary]), condition_evidence_path=str(evidence_path),
                     native_table_path=str(build["table"]),
                     launch_manifest_path=str(root / "trex_bindcraft2_launch.json"),
                     input_target_path=str(root / main["input_file"]),
                     native_ledger_path=str(root / LEDGER_FILENAME))
    stage_outcomes = entry.get("stage_outcomes") or {entry["native_stage"]: entry["native_outcome"]}
    bins = {"binder_sequence": sequence, "binder_chain": binder_chain,
            "target_chains": main["target"]["chain"], "bindcraft2_recipe": recipe,
            "bindcraft2_design": row["design"].strip(),
            "bindcraft2_failed_filters": row.get("failed_filters", ""),
            "bindcraft2_revision": BACKEND_REVISION,
            "bindcraft2_identity_verified": "true", "bindcraft2_primary_state": primary,
            "bindcraft2_scope": "two_target_native_structure_predictions_only",
            "bindcraft2_binding_evidence": "pH_selectivity_cross_reactivity_affinity_unmeasured",
            "bindcraft2_stage_outcomes": ",".join(f"{k}:{v}" for k, v in sorted(stage_outcomes.items())),
            "bindcraft2_wt_target_restoration": "verified",
            "native_stage": stage, "native_outcome": entry["native_outcome"],
            "native_failed_filters": failed_filters_bin(entry["failed_filters"]),
            "native_final_eligibility": "eligible", "native_ledger_entry_id": entry["entry_id"],
            "final_emission_ordinal_source": entry["emission"]["source"],
            "binder_length": str(len(sequence))}
    if entry["emission"]["ordinal"] is not None:
        bins["final_emission_ordinal"] = str(entry["emission"]["ordinal"])
    if entry.get("native_unit_violation"):
        bins["native_unit_violation"] = entry["native_unit_violation"]
    if entry.get("ranked_design"):
        bins["bindcraft2_ranked_design"] = entry["ranked_design"]
    lengths = entry.get("requested_length_range")
    if lengths:
        bins["requested_binder_length_range"] = f"{lengths[0]}-{lengths[1]}"
    return ResultRecord(
        result_id=result_id, parent_ids=list(context.parent_ids), target_id=context.target_id,
        method_family="bindcraft2", 
        metrics=all_metrics, gpu_h=0.0,
        exit_status="ok",  tick_id=context.tick_id or None,
        bins=bins, artifacts=artifacts,
    )

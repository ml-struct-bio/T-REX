"""BC2 CSV/CIF -> diagnostic records with verified, canonical-ready structures.

Per-final isolation: a final whose identity, metrics, WT target
restoration or structure fails becomes a ``not_eligible`` entry with its reason
in the native ledger (``trex_native_ledger.json``); the other finals survive.
Launch-level integrity failures (manifest/provenance, settings or target
snapshot changes, artifact paths escaping the worker directory, a malformed
committed CSV) still reject the whole parse.

Refolded (``2_Refolded``) rows are the stable artifact. A ranked (``3_Ranked``)
row for the same recipe + sequence with the same normalized coordinates is merged
into it, keeping the ``accepted`` label, rank and both provenance entries.
Stage-1 trajectories (``1_Trajectories``) and forced-targeting intermediates are
logged as attempts, never finals.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import zipfile
from pathlib import Path

from trex.output_parsers import ParseError
from trex.output_parsers.native_ledger import (
    build_ledger as _build_ledger, evaluate_filters, failure_margin, file_sha256, json_sha256,
    make_entry, write_ledger, LEDGER_FILENAME,
)
from trex.schemas import ResultRecord
from trex.success_criteria import AF2_PAE_NORM_MAX, METRIC_RANGE_ATOL

from . import BACKEND_REVISION
from .adapter import FAMILY, MANIFEST
from .structures import AMINO_ACIDS, contained, normalize_complex, sha256, write_once

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,255}")
EMISSION_SOURCE = "bindcraft2_refolded_csv_row_order"
STAGE_RANK = {"refolded": 0, "ranked": 1}
# Declared native units (one table for range checks and filter units).
FRACTION_METRICS = frozenset({"pLDDT", "Unbound_Binder_pLDDT", "Target_pLDDT", "SS_pLDDT", "pTM", "i_pTM",
                              "i_pDAE", "i_pTM_detarget"})
# PAE/31 is a normalized distance, not a probability: the AF2 64-bin head's last
# center is 31.75 A, so the bound is the shared AF2_PAE_NORM_MAX, not 1.
NORMALIZED_PAE_METRICS = frozenset({"i_pAE", "i_pAE_detarget", "pAE"})


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    text = path.read_text()
    if not text.strip():
        return []
    partial = not text.endswith("\n")
    if partial:
        # Preserve complete earlier rows when a worker stops mid-write.
        text = text.rsplit("\n", 1)[0] + "\n" if "\n" in text else ""
    if not text:
        return []
    reader = csv.DictReader(io.StringIO(text), strict=True)
    required = {"design", "hash", "Binder_Sequence"}
    if not required <= set(reader.fieldnames or ()):
        raise ValueError(f"BC2 table missing identity columns: {path.name}")
    rows = []
    try:
        for row in reader:
            rows.append(row)
    except csv.Error as exc:
        if str(exc) != "unexpected end of data" or not partial or reader.reader.line_num < text.count("\n"):
            raise
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Malformed BC2 table row: {path.name}")
    return rows


def _identity(row: dict) -> tuple[str, str]:
    name, recipe, sequence = (row.get(key, "").strip() for key in ("design", "hash", "Binder_Sequence"))
    if not NAME.fullmatch(name) or not NAME.fullmatch(recipe):
        raise ValueError("Invalid BC2 design/recipe identity")
    if not 25 <= len(sequence) <= 250 or not set(sequence) <= AMINO_ACIDS:
        raise ValueError("Expected one canonical 25–250-aa binder sequence")
    target = row.get("targets", "").strip()
    if target and target != "target":
        raise ValueError(f"Unexpected/multiple target states: {target}")
    return recipe, sequence


def _unit_bound(name: str) -> float | None:
    if name in FRACTION_METRICS:
        return 1.0
    if name in NORMALIZED_PAE_METRICS:
        return AF2_PAE_NORM_MAX
    return None


def _metrics(row: dict, violations: list | None = None) -> dict[str, float]:
    """Native diagnostics in the ``bindcraft2_native_`` namespace.

    A value outside its declared unit is dropped and named in ``violations``
    (``native_unit_violation``), never re-scaled and never a reason to drop the
    final (same as BindCraft v1/Complexa).
    """
    result = {}
    for name, raw in row.items():
        # BC2 Timing is textual key=value metadata separated by semicolons,
        # not a multi-target measurement and not authoritative GPU accounting.
        if name in {"hash", "design", "rank", "trajectory", "target_weights", "Timing"} or not raw:
            continue
        if ";" in raw:
            raise ValueError(f"Multistate metric cells are unsupported: {name}")
        try:
            value = float(raw)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        # Declared native unit; never re-scaled by magnitude.
        bound = _unit_bound(name)
        if bound is not None and not 0 <= value <= bound + METRIC_RANGE_ATOL:  # as success_criteria.valid_metric
            if violations is not None:
                violations.append(f"{name}={value!r} outside declared {'0-1' if bound == 1.0 else '0-31.75/31'}")
            continue
        result[f"bindcraft2_native_{name}"] = value
    if "bindcraft2_native_pLDDT" in result:
        result["bindcraft2_native_pLDDT_percent"] = result["bindcraft2_native_pLDDT"] * 100
    if "bindcraft2_native_i_pAE" in result:
        result["bindcraft2_native_iPAE_angstrom"] = result["bindcraft2_native_i_pAE"] * 31
    return result


def unit_violation_text(violations) -> str | None:
    return "; ".join(violations)[:500] if violations else None


def failed_filters_bin(verdict: dict) -> str:
    """Compact failed-filter bin; an unresolved verdict (``names=None``) is ``unknown``, never a crash."""
    status = verdict.get("status")
    names = verdict.get("names")
    if status in {"unknown", "not_applicable"} or names is None:
        return status if status in {"unknown", "not_applicable"} else "unknown"
    return f"{status}:{','.join(names) or 'none'}"


# ---------------------------------------------------------------------------
# Native filter settings, units and autotune state.
# ---------------------------------------------------------------------------

def filter_unit(name: str) -> str:
    base = name.split(".", 1)[0]
    if base in FRACTION_METRICS or base.endswith("_Fraction"):
        return "fraction_0_1"
    if base in NORMALIZED_PAE_METRICS:
        return "normalized_pae_fraction_of_31_angstrom"
    if base.endswith("RMSD"):
        return "angstrom"
    if base.endswith("Clashes") or base.startswith(("Interface_Residues", "Binder_Cysteines",
                                                    "Binder_Free_Cysteines", "Binder_Disulfides",
                                                    "Binder_Chain_Breaks", "Receptor_Chains")):
        return "count"
    if "BuriedArea" in base and not base.endswith("_Fraction"):
        return "angstrom_squared"
    return "undeclared"


def _native_settings(root: Path) -> dict:
    metadata = {}
    try:
        metadata = json.loads((root / "campaign_metadata.json").read_text())
    except (OSError, ValueError):
        pass
    resolved = metadata.get("settings") if isinstance(metadata.get("settings"), dict) else {}
    filters = resolved.get("filters") if isinstance(resolved.get("filters"), dict) else None
    if filters is None:
        filter_settings = {"status": "unknown", "reason": "campaign_metadata.json filters absent"}
    else:
        filter_settings = {
            "status": "native_resolved", "source": "campaign_metadata.json:settings.filters",
            "sha256": json_sha256(filters), "settings_digest": metadata.get("settings_digest"),
            "filters": {name: {"threshold": rule.get("threshold"), "higher": rule.get("higher"),
                               "mandatory": rule.get("mandatory", True), "unit": filter_unit(name),
                               "direction": ("min_threshold_higher_is_better" if rule.get("higher")
                                             else "max_threshold_lower_is_better")}
                        for name, rule in sorted(filters.items()) if isinstance(rule, dict)}}
    # Trajectory stage gates decide 'terminated:<stage>' (resolved native settings).
    gates = {k: v for k, v in sorted(resolved.items())
             if k.startswith(("min_plddt_", "min_iptm_", "min_monomer_plddt_", "min_hotspot_contact_"))}
    if gates:
        filter_settings["trajectory_stage_gates"] = gates
    state = {}
    try:
        state = json.loads((root / ".campaign_state.json").read_text())
    except (OSError, ValueError):
        pass
    autotune = {"status": ("enabled" if resolved.get("autotune") else
                           "disabled" if "autotune" in resolved else "unknown"),
                "desperation": resolved.get("desperation"),
                "native_state": state.get("autotune")}
    return {"filters": filters, "filter_settings": filter_settings, "autotune": autotune,
            "state": state, "metadata_present": bool(metadata),
            "resolved_design_settings": {k:v for k,v in resolved.items() if
                k.startswith("weights_") or k in {"losses", "sequence_candidates", "design_recycles", "forced_targeting", "autotune", "desperation"}},
            "protocol_key": json_sha256({"backend": "bindcraft2", "revision": BACKEND_REVISION,
                                         "settings_digest": metadata.get("settings_digest"),
                                         "filters_sha256": filter_settings.get("sha256")})}


def _failed(row: dict, stage: str, native: dict) -> tuple[dict, list[dict]]:
    if stage == "ranked":
        return {"status": "native", "names": [],
                "basis": "native ranked/accepted stage: every mandatory filter passed"}, []
    names = [n for n in (row.get("failed_filters") or "").split(",") if n]
    margins = []
    filters = native["filters"] or {}
    for name in names:
        base = name.split(".", 1)[0]
        rule = filters.get(name) or filters.get(base)
        value = None
        for key in (name, base):
            try:
                value = float(row.get(key, ""))
                break
            except ValueError:
                continue
        if value is not None and not math.isfinite(value):
            value = None
        margins.append(failure_margin(name, value, rule or {}, filter_unit(name)) if rule else
                       {"filter": name, "value": value, "threshold": None, "unit": filter_unit(name),
                        "direction": None, "margin": None, "margin_status": "not_computable"})
    return {"status": "native", "names": names, "basis": "native failed_filters column"}, margins


def _reason(exc: Exception) -> str:
    text = str(exc)
    if "Full input target sequence not preserved" in text:
        return ("target_sequence_mismatch: wild-type target not restored or target cropped "
                f"in final complex ({text})")
    if "binder sequence mismatch" in text:
        return f"binder_sequence_mismatch: {text}"
    if "Multistate metric" in text:
        return f"native_metric_unit_violation: {text}"
    if "outcome" in text:
        return f"unrecognized_native_outcome: {text}"
    if "Ambiguous" in text:
        return f"ambiguous_duplicate_pose: {text}"
    if "Existing artifact has different content" in text:
        return f"normalized_artifact_conflict: {text}"
    if "length" in text:
        return f"output_length_outside_request: {text}"
    if "target" in text.lower() and "state" in text.lower():
        return f"target_scope_mismatch: {text}"
    return f"structure_invalid: {text}"


def _timing_start(row: dict) -> float | None:
    for part in (row.get("Timing") or "").split(";"):
        key, _, value = part.partition("=")
        if key.strip() == "start":
            try:
                number = float(value)
            except ValueError:
                return None
            return number if math.isfinite(number) else None
    return None


# ---------------------------------------------------------------------------
# Launch-level verification (raises: the whole directory is untrusted).
# ---------------------------------------------------------------------------

def _launch(root: Path, context) -> dict:
    manifest_path = contained(root, root / MANIFEST)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") not in {"trex.bindcraft2.launch.v1", "trex.bindcraft2.launch.v2"} or manifest.get("backend_revision") != BACKEND_REVISION:
        raise ValueError("Unreviewed/missing BC2 launch manifest")
    if context is not None and (manifest["target_id"] != context.target_id
                                or manifest["candidate_id"] != context.candidate_id):
        raise ValueError("Launch/parser provenance mismatch")
    identity = manifest["target"]
    copied = contained(root, root / manifest["input_file"])
    if sha256(copied) != identity["sha256"]:
        raise ValueError("Target snapshot changed after launch")
    settings_path = contained(root, root / manifest["settings_file"])
    if sha256(settings_path) != manifest["settings_sha256"]:
        raise ValueError("Settings changed after launch")
    settings = json.loads(settings_path.read_text())
    if context is not None and context.target_chains_csv and context.target_chains_csv != identity["chain"]:
        raise ValueError("Parser target chain differs from launch manifest")
    binder_chain = manifest["binder_chain"]
    if context is not None and context.binder_chain and context.binder_chain != binder_chain:
        raise ValueError("Parser binder chain differs from launch manifest")
    return {"manifest": manifest, "manifest_path": manifest_path, "identity": identity,
            "copied": copied, "settings": settings, "binder_chain": binder_chain}


def _trajectory_evidence(root: Path, design: str) -> tuple[bool, bool | None]:
    """(archived, forced-targeting intermediate present) for one stage-1 trajectory.

    BC2 v1.0.4 replaces ``1_Trajectories/<design>/`` by ``<design>.zip`` (paths relative to
    ``1_Trajectories``) when ``archive_trajectories`` is true (campaign_output.py:375-387).
    An unreadable archive leaves the intermediate unknown (None) rather than failing the parse.
    """
    folder = root / "1_Trajectories" / design
    if folder.is_dir():
        return False, any(folder.glob("*_forced_targeting_target.pdb"))
    archive = folder.with_name(design + ".zip")
    if not archive.is_file():
        return False, False
    try:
        with zipfile.ZipFile(archive) as handle:
            names = handle.namelist()
    except (OSError, zipfile.BadZipFile):
        return True, None
    prefix = design + "/"
    return True, any(name.startswith(prefix) and "/" not in name[len(prefix):]
                     and name.endswith("_forced_targeting_target.pdb") for name in names)


def _trajectory_entries(root: Path, native: dict) -> list[dict]:
    """Stage-1 trajectories: logged attempts, never finals."""
    table = root / "1_Trajectories" / "!_Trajectories.csv"
    rows = []
    if table.is_file():
        with table.open(newline="") as handle:
            text = handle.read()
        if not text.endswith("\n"):
            text = text.rsplit("\n", 1)[0] + "\n" if "\n" in text else ""
        rows = [r for r in csv.DictReader(io.StringIO(text)) if (r.get("design") or "").strip()]
    entries, seen = [], set()
    for index, row in enumerate(rows):
        design = row["design"].strip()
        seen.add(design)
        terminated = (row.get("terminated") or "").strip()
        archived, intermediate = _trajectory_evidence(root, design)
        entries.append(make_entry(
            family=FAMILY, native_stage="trajectory",
            native_outcome=f"terminated:{terminated}" if terminated else "completed",
            design=design, is_final=False, eligibility="not_eligible",
            eligibility_reason="stage1_trajectory_not_final",
            failed_filters={"status": "not_applicable", "names": None,
                            "basis": "trajectory stage gate (native 'terminated' column)"},
            emission_ordinal=index, emission_source="bindcraft2_trajectory_csv_row_order",
            provenance=[{"stage": "trajectory", "path": "1_Trajectories/!_Trajectories.csv",
                         "row_index": index, "native_start_epoch": _timing_start(row)}],
            extra={"recipe": (row.get("hash") or "").strip() or None,
                   "autotuned": (row.get("autotuned") or "").strip() or None,
                   "forced_targeting_intermediate_present": intermediate,
                   "trajectory_archived": archived}))
    # Claimed trajectories with a folder but no terminal CSV row were unfinished
    # when the worker stopped (BC2 appends the row only after the stage ends).
    # BC2 v1.0.4 claims a trajectory by creating its folder (campaign_output.py
    # claimed_trajectory_directory: atomic makedirs), so every folder here is a
    # claimed attempt. An archived
    # trajectory (<design>.zip, see _trajectory_evidence) counts as its folder.
    stage = root / "1_Trajectories"
    claimed = sorted({p.name for p in stage.glob("*") if p.is_dir()}
                     | {p.name[:-len(".zip")] for p in stage.glob("*.zip") if p.is_file()}) \
        if stage.is_dir() else []
    for design in claimed:
        if design in seen:
            continue
        archived, intermediate = _trajectory_evidence(root, design)
        entries.append(make_entry(
            family=FAMILY, native_stage="trajectory", native_outcome="unfinished",
            design=design, is_final=False, eligibility="not_eligible",
            eligibility_reason="stage1_trajectory_not_final",
            failed_filters={"status": "not_applicable", "names": None, "basis": "trajectory attempt"},
            provenance=[{"stage": "trajectory",
                         "path": f"1_Trajectories/{design}" + (".zip" if archived else "")}],
            extra={"claimed_in_native_state": True,
                   "forced_targeting_intermediate_present": intermediate,
                   "trajectory_archived": archived}))
    return entries


def _unaccounted(root: Path, referenced: set[Path]) -> list[str]:
    out = []
    for folder in (root / "2_Refolded" / "Complexes", root / "3_Ranked"):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.cif")):
            if path.name.endswith("_monomer.cif") or path.resolve() in referenced:
                continue
            out.append(str(path.relative_to(root)))
    return out


# ---------------------------------------------------------------------------
# Single-target finals.
# ---------------------------------------------------------------------------

def _single_target(root: Path, context, launch: dict, native: dict, *, write: bool):
    identity, binder_chain, settings = launch["identity"], launch["binder_chain"], launch["settings"]
    entries, primaries, referenced = [], {}, set()
    stages = (("refolded", root / "2_Refolded/!_Refolded.csv", root / "2_Refolded/Complexes"),
              ("ranked", root / "3_Ranked/!_Ranked.csv", root / "3_Ranked"))
    for stage, table, structures in stages:
        table = contained(root, table)
        for index, row in enumerate(_rows(table)):
            design = (row.get("design") or "").strip()
            base = {"family": FAMILY, "native_stage": stage, "is_final": True,
                    "protocol_key": native["protocol_key"],
                    "emission_ordinal": index if stage == "refolded" else None,
                    "emission_source": EMISSION_SOURCE}
            try:
                failed, margins = _failed(row, stage, native)
            except Exception as exc:  # noqa: BLE001 - malformed native filter settings stay per-final
                failed, margins = {"status": "unknown", "names": None,
                                   "basis": f"margin evaluation failed: {type(exc).__name__}"}, []
            provenance = {"stage": stage, "design": design, "table": str(table.relative_to(root)),
                          "row_index": index, "native_start_epoch": _timing_start(row)}
            try:
                recipe, sequence = _identity(row)
            except ValueError as exc:
                entries.append(make_entry(**base, native_outcome=(row.get("outcome") or "").strip() or stage,
                                          design=design or f"row{index}", eligibility="not_eligible",
                                          eligibility_reason=f"invalid_native_identity: {exc}",
                                          failed_filters=failed, failure_margins=margins,
                                          provenance=[provenance]))
                continue
            outcome = "accepted" if stage == "ranked" else row.get("outcome", "").strip()
            source = contained(root, structures / f"{design}.cif")
            provenance.update(path=str(source.relative_to(root)))
            common = dict(base, native_outcome=outcome or "unknown", design=design, failed_filters=failed,
                          failure_margins=margins, sequence=sequence,
                          molecule=_molecule(sequence))
            extra = {"recipe": recipe, "requested_length_range": settings.get("binder_lengths"),
                     "forced_targeting": bool(launch["manifest"].get("forced_targeting"))}
            if not source.is_file() or source.stat().st_size == 0:
                # Logged before CIF is written; never count CSV-only success.
                entries.append(make_entry(**common, eligibility="not_eligible",
                                          eligibility_reason="no_structure_artifact: native CSV row without a final CIF",
                                          provenance=[provenance], extra=extra))
                continue
            referenced.add(source.resolve())
            try:
                provenance["sha256"] = sha256(source)
                if not settings["binder_lengths"][0] <= len(sequence) <= settings["binder_lengths"][1]:
                    raise ValueError("Output binder length is outside requested range")
                if outcome not in {"accepted", "passed", "rejected"}:
                    raise ValueError("Missing/unrecognized native candidate outcome")
                violations = []
                metrics = _metrics(row, violations)
                if violations:
                    extra["native_unit_violation"] = unit_violation_text(violations)
                pdb, chain_map = normalize_complex(source, identity, sequence, design, binder_chain)
            except Exception as exc:  # per-final isolation (KeyboardInterrupt/SystemExit not caught)
                entries.append(make_entry(**common, eligibility="not_eligible", eligibility_reason=_reason(exc),
                                          provenance=[provenance], extra=extra))
                continue
            coordinate_hash = hashlib.sha256(pdb.encode()).hexdigest()
            key = (recipe, sequence)
            extra.update(wt_target_restoration="verified", normalized_coordinate_sha256=coordinate_hash)
            if key in primaries:
                primary = primaries[key]
                if primary["normalized_coordinate_sha256"] != coordinate_hash:
                    entries.append(make_entry(**common, eligibility="not_eligible",
                                              eligibility_reason=("ambiguous_duplicate_pose: same recipe/sequence "
                                                                  "with different normalized structure"),
                                              provenance=[provenance], extra=extra))
                    continue
                # Same molecule + pose + protocol: keep provenance and the later label.
                primary["provenance"].append(provenance)
                primary.setdefault("stage_outcomes", {primary["native_stage"]: primary["native_outcome"]})
                primary["stage_outcomes"][stage] = outcome
                if STAGE_RANK[stage] >= STAGE_RANK[primary["native_stage"]]:
                    primary["native_outcome"] = outcome
                if stage == "ranked":
                    primary["ranked_design"] = design
                    primary["native_rank"] = (row.get("rank") or "").strip() or None
                primary["duplicate_resolution"] = "molecule+pose+protocol"
                continue
            entry = make_entry(**common, eligibility="eligible", provenance=[provenance], extra=extra)
            entry["_build"] = {"row": row, "metrics": metrics, "pdb": pdb, "chain_map": chain_map,
                               "source": source, "table": table, "stage": stage}
            if stage == "ranked":
                entry["ranked_design"] = design
                entry["native_rank"] = (row.get("rank") or "").strip() or None
            primaries[key] = entry
            entries.append(entry)
    records = []
    for entry in entries:
        build = entry.pop("_build", None)
        if build is None or context is None:  # read-only diagnosis builds no records
            continue
        try:
            records.append(_record(root, context, launch, entry, build, write=write))
        except Exception as exc:  # per-final isolation
            entry.update(eligibility="not_eligible", eligibility_reason=_reason(exc), result_id=None)
    return entries, records, referenced


def _molecule(sequence: str) -> str | None:
    from trex.identity import molecule_key
    try:
        return molecule_key(sequence)
    except ValueError:
        return None


def _record(root: Path, context, launch: dict, entry: dict, build: dict, *, write: bool) -> ResultRecord | None:
    recipe, sequence = entry["recipe"], entry["binder_sequence"]
    result_id = "bc2_" + hashlib.sha256(json.dumps(
        [context.target_id, context.candidate_id, recipe, sequence],
        separators=(",", ":")
    ).encode()).hexdigest()[:24]
    normalized = contained(root, root / "trex_candidates" / f"{result_id}.pdb")
    map_path = contained(root, root / "trex_candidates" / f"{result_id}.chain-map.json")
    if write:
        write_once(normalized, build["pdb"])
        write_once(map_path, json.dumps(build["chain_map"], indent=2, sort_keys=True) + "\n")
    from trex.identity import pose_identity
    if normalized.is_file():
        pose = pose_identity(normalized, target_chains=tuple(launch["identity"]["chain"].split(",")),
                             binder_chain=launch["binder_chain"])
        entry["pose_sha256"] = pose["pose_sha256"]
    entry["result_id"] = result_id
    identity, binder_chain = launch["identity"], launch["binder_chain"]
    stage_outcomes = entry.get("stage_outcomes") or {entry["native_stage"]: entry["native_outcome"]}
    bins = {"binder_sequence": sequence, "binder_chain": binder_chain,
            "target_chains": identity["chain"], "bindcraft2_recipe": recipe,
            "bindcraft2_design": build["row"]["design"].strip(),
            "bindcraft2_failed_filters": build["row"].get("failed_filters", ""),
            "bindcraft2_revision": BACKEND_REVISION,
            "bindcraft2_identity_verified": "true",
            "bindcraft2_stage_outcomes": ",".join(f"{k}:{v}" for k, v in sorted(stage_outcomes.items())),
            "bindcraft2_wt_target_restoration": "verified",
            "native_stage": build["stage"], "native_outcome": entry["native_outcome"],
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
        result_id=result_id, parent_ids=list(context.parent_ids),
        target_id=context.target_id, method_family=FAMILY,
        metrics=build["metrics"], 
        gpu_h=0.0, exit_status="ok",  tick_id=context.tick_id or None,
        bins=bins,
        artifacts={"pdb_path": str(normalized), "cif_path": str(build["source"]),
                   "chain_map_path": str(map_path), "native_table_path": str(build["table"]),
                   "launch_manifest_path": str(launch["manifest_path"]),
                   "input_target_path": str(launch["copied"]),
                   "native_ledger_path": str(root / LEDGER_FILENAME)},
    )


# ---------------------------------------------------------------------------
# Entry points.
# ---------------------------------------------------------------------------

def _public(entry: dict) -> dict:
    return {k: v for k, v in entry.items() if not k.startswith("_")}


def _collect(root: Path, context, *, write: bool):
    launch = _launch(root, context)
    native = _native_settings(root)
    if launch["manifest"]["schema"] == "trex.bindcraft2.launch.v2":
        from .multitarget import parse_multitarget
        entries, records, referenced = parse_multitarget(
            root, context, launch["manifest"], launch["settings"], _rows, _identity, _metrics,
            native=native, write=write)
    else:
        entries, records, referenced = _single_target(root, context, launch, native, write=write)
    entries = entries + _trajectory_entries(root, native)
    state = native["state"] or {}
    counters = {key: state[key] for key in ("trajectories", "accepted", "rejections") if key in state}
    if counters:
        counters["semantics"] = ".campaign_state.json: native claims/accepted/rejection counters"
    ledger = _build_ledger(
        family=FAMILY, backend_revision=BACKEND_REVISION, entries=[_public(e) for e in entries],
        launch={"output_dir": str(root), "candidate_id": launch["manifest"].get("candidate_id"),
                "target_id": launch["manifest"].get("target_id"),
                "requested_length_range": launch["settings"].get("binder_lengths"),
                "forced_targeting": bool(launch["manifest"].get("forced_targeting")),
                "settings_sha256": launch["manifest"].get("settings_sha256"),
                "protocol_key": native["protocol_key"],
                "explicit_action_overrides": launch["manifest"].get("explicit_action_overrides", {}),
                "resolved_design_settings": native["resolved_design_settings"]},
        filter_settings=native["filter_settings"], autotune=native["autotune"],
        native_counters=counters, unaccounted=_unaccounted(root, referenced))
    return ledger, records


def build_ledger(output_dir) -> dict:
    """Read-only ledger (writes nothing); provenance is taken from the manifest."""
    root = Path(output_dir).resolve()
    ledger, _ = _collect(root, None, write=False)
    return ledger


def _parse(output_dir: Path, context) -> list[ResultRecord]:
    root = output_dir.resolve()
    ledger, records = _collect(root, context, write=True)
    try:
        write_ledger(root, ledger)
    except OSError:
        pass  # A read-only replay still parses; the ledger is derived data.
    return records


def parse_output(output_dir, context):
    try:
        return _parse(Path(output_dir), context)
    except ParseError:
        raise
    except Exception as exc:
        # Normalize all backend parser exceptions to the host's handled path.
        # KeyboardInterrupt/SystemExit are intentionally not swallowed.
        raise ParseError(f"BindCraft2 parse rejected: {type(exc).__name__}: {exc}") from exc

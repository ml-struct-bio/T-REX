"""One final SU recomputation of a drained campaign archive.

The live ``run_su_count`` is the last evidence tick's value: canonical L evaluated after the
drain has no later tick, and per-tick values move as the strict pool is re-clustered (measured
GLP1R 82 -> 79). The reported SU is therefore computed once, after the drain, from every strict
canonical L row of the archive, with the live SU definition
(``trex.evidence.attribution.is_canonical_su_record``; Foldseek easy-cluster of the binder chain,
alignment type 1, ``trex.foldseek_clusterer.cluster_archive_pdbs``), at the run's frozen SU TM
(``foldseek_su_tm_score`` as the run recorded it, the TM the export uses) and as a sweep at
0.5, 0.6 and 0.8. Read-only: nothing in the archive changes.

``trex drain`` writes ``final_su.json`` once its receipt says drained. As for an
undrained export, a result computed while the latest POST drain receipt is not
``drained`` is marked ``provisional_not_drained``; a drained one is ``final``. Under an
allocation cutoff ``trex readout`` writes it instead, as ``final_at_cutoff`` (closed,
unchanged cutoff) or ``provisional_cutoff``.

Every unreadable ResultRecord/ActionCandidate row is located (file, byte
offset, SHA256 of its bytes, reason). An operator who reviewed such rows lists them in
``RUN_DIR/final_su_acknowledgements.json`` (outside ``archive/``); only rows matched exactly stop
forcing ``unknown``. The acknowledgement covers nothing else.

    python -m trex.final_su RUN_DIR [--foldseek PATH] [--out FILE]

RUN_DIR is a prepared run (``archive/`` and ``target_constraint.json``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import is_dataclass
from pathlib import Path
from types import SimpleNamespace

from .identity import digest, require_digest

SCHEMA = "trex.final-su.v1"
TM_SWEEP = (0.5, 0.6, 0.8)
#: Foldseek pass statuses that cluster every requested structure.
COMPLETE_STATUSES = frozenset({"ok", "cached_ok", "no_structures"})
PROFILE_ENV = "TREX_CANONICAL_OBSERVATION_PROFILE"
#: Archive files whose unreadable rows make the final SU unknown.
ARCHIVE_INPUTS = frozenset({"result_records.jsonl", "action_candidates.jsonl"})
#: Why the archive reader skips a row (it counts ``non_object`` as schema drift).
UNREADABLE_REASONS = frozenset({"json_decode", "non_object", "schema_drift"})
ACKNOWLEDGEMENTS = "final_su_acknowledgements.json"
ACKNOWLEDGEMENT_SCHEMA = "trex.final-su-acknowledgements.v1"
ACKNOWLEDGEMENT_ENTRY = ("file", "offset", "line_sha256", "reason")
SCOPE = {"numerator": "strict canonical L rows of the whole archive (POST drain L included), clustered per TM; "
                      "admitted L closed without a complete evaluation is not in it and is counted in "
                      "drain.admitted_L_unevaluated",
         "denominator": "campaign worker-wall GPU-h: controller elapsed wall time at the campaign stop x worker "
                        "GPUs; the POST drain is not included"}


#: Scope under a profile whose Complexa finals are judged by Complexa's own AF2 check.
SCOPE_COMPLEXA_INLINE = {
    **SCOPE, "numerator": "strict canonical rows of the whole archive (POST drain L included), clustered per TM: "
                          "canonical L rows of non-Complexa designs and Complexa finals judged strict by "
                          "Complexa's own launch-pinned AF2 check (no L); admitted L closed without a complete "
                          "evaluation is not in it and is counted in drain.admitted_L_unevaluated, which counts "
                          "admitted L obligations only (Complexa finals without a complete inline verdict are "
                          "not counted there)"}



def _af2_model_counts(results, strict_ids) -> dict:
    """Strict rows per drawn AF2-Multimer model and Complexa rows whose AF2 receipt ran another
    model than the launch requested (for people; never shown to the LLMs)."""
    by_model: dict[str, int] = {}
    for record in results:
        bins = getattr(record, "bins", None) or {}
        if record.result_id in strict_ids:
            name = bins.get("af2_model_name") or "unrecorded"
            by_model[name] = by_model.get(name, 0) + 1
    mismatch = sum((getattr(record, "bins", None) or {}).get("af2_model_mismatch") == "1" for record in results)
    return {"strict_rows_by_af2_model": dict(sorted(by_model.items())), "af2_model_mismatch_rows": mismatch}

def _fingerprint(value) -> str:
    """Change detection only: unlike ``identity.digest``, a non-finite metric does not raise."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=True).encode()).hexdigest()


def objective_tm(run_dir) -> tuple[float, str]:
    """The run's frozen live SU TM and where it came from (the same rule the export applies)."""
    from .export_best_n import DEFAULT_SU_TM_SCORE, run_settings
    tm = run_settings(Path(run_dir) / "archive")["su_tm_score"]
    if tm is None:
        return DEFAULT_SU_TM_SCORE, "default: the archive records no foldseek_su_tm_score (legacy)"
    return tm, "archive/run_provenance.json controller.foldseek_su_tm_score"


def _historical_profile() -> str:
    """The canonical observation profile of a run that records none (an archive that predates an
    explicit profile): ``campaign_profiles.unconfigured_observation_profile``, never the ambient env."""
    from .campaign_profiles import unconfigured_observation_profile
    return unconfigured_observation_profile()


def archive_observation_profile(archive_root: Path) -> tuple[str, str]:
    """The archive's frozen profile and its source, else the env-unset default; never the ambient env.

    A tranche config that records no profile resolves as every tranche reader resolves it
    (``evaluation_policy.archive_policy``); only an archive without that config takes the env-unset
    default. ``export_best_n`` and ``finalize_panel`` resolve the profile here too."""
    from .export_best_n import run_settings
    archive_root = Path(archive_root)
    profile = run_settings(archive_root)["observation_profile"]
    if profile:
        return profile, "archive/tranche_controller_config.json observation_profile"
    if (archive_root / "tranche_controller_config.json").is_file():
        from .archive import Archive
        from .evaluation_policy import archive_policy
        default = archive_policy(Archive(archive_root)).observation_profile
        return default, (f"tranche default ({default}): archive/tranche_controller_config.json records no "
                         "observation_profile")
    default = _historical_profile()
    return default, f"historical default ({default}): the archive records no observation profile"


def _observation_profile(run: Path) -> tuple[str, str]:
    """The run's frozen profile, else the env-unset default; never the ambient env."""
    return archive_observation_profile(run / "archive")


def _foldseek_pin(run: Path, foldseek_binary: str) -> dict:
    """The binary used here against the one prepare bound (as the drain command checks)."""
    import shutil
    from .af2_observation import file_sha256
    try:
        manifest = json.loads((run / "runtime_executables.json").read_text())
    except FileNotFoundError:
        manifest = {}  # a run prepared without bound executables
    except (OSError, ValueError) as exc:
        # A prepared pin that cannot be read is not an absent pin.
        return {"status": "unreadable_prepare_pin", "binary": foldseek_binary, "error": f"{type(exc).__name__}: {exc}"}
    try:
        ref = manifest["executables"]["foldseek_binary"]
    except KeyError:
        ref = None
    except TypeError as exc:
        return {"status": "unreadable_prepare_pin", "binary": foldseek_binary, "error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(ref, dict) or ref.get("status") != "bound":
        return {"status": "unverified_no_prepare_pin", "binary": foldseek_binary}
    found = shutil.which(foldseek_binary)
    observed = file_sha256(Path(found).resolve()) if found else None
    return {"status": "verified" if observed == ref.get("sha256") else "differs_from_prepare_pin",
            "binary": foldseek_binary, "pinned_sha256": ref.get("sha256"), "observed_sha256": observed}


def _ledger_state(run: Path) -> tuple[dict | None, bool, dict]:
    """The obligation/batch states final SU depends on, whether admitted L is outstanding, and
    the admitted work closed without a complete evaluation by terminal basis: canonical L
    incomplete and quarantined; every incomplete observation, since an advisory one is never
    quarantined (``observations.ledger.auto_quarantine``) and ``incomplete`` is terminal for it.

    Read through the ledger's own load and normalisation without its shared lock, which would
    create or open the lock file for writing: writers replace the file atomically, and a frozen run
    directory may be read-only."""
    if not (run / "archive" / "sequence_tranches.json").is_file():
        return None, False, {"admitted_L_unevaluated": {}, "advisory_observations_unevaluated": {}}
    from .execution.tranches import TrancheLedger, drain_complete
    from .observations.ledger import records
    ledger = TrancheLedger(run / "archive")
    state = ledger._read()
    view = {"obligations": {oid: o.get("status") for oid, o in state.get("obligations", {}).items()},
            "batches": {bid: b.get("batch_sealed") for bid, b in state.get("batches", {}).items()}}

    def closed(rows, *, quarantined):  # no-budget closures (administrative_no_budget) and other terminal incompletes
        counts = {}
        for row in rows.values():
            if row.get("status") == "incomplete" and (row.get("quarantined") or not quarantined):
                basis = row.get("terminal_basis") or "unrecorded"
                counts[basis] = counts.get(basis, 0) + 1
        return counts
    unevaluated = {"admitted_L_unevaluated": closed(state.get("obligations", {}), quarantined=True),
                   "advisory_observations_unevaluated": closed(records(state), quarantined=False)}
    return view, not drain_complete(ledger._barrier(state)), unevaluated


def _unreadable_rows(root: Path, skips: dict) -> list[dict]:
    """Where the rows the archive reader skipped are: a read-only scan with the reader's rules
    (``Archive.iter_records``: stripped non-empty lines, JSON, an object, ``_reconstruct``).

    Only files the reader skipped rows of are scanned. ``offset`` is the line's first byte;
    ``line_sha256`` covers the line's bytes without its newline."""
    from .archive import RECORD_FILES, _reconstruct
    rows = []
    for cls, name in sorted(RECORD_FILES.items(), key=lambda item: item[1]):
        if name not in ARCHIVE_INPUTS or not any(key.split(":")[0] == name for key in skips):
            continue
        offset = 0
        with (root / name).open("rb") as handle:
            for raw in handle:
                start, offset = offset, offset + len(raw)
                line = raw.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    reason = "json_decode"
                else:
                    if isinstance(value, dict):
                        try:
                            _reconstruct(cls, value)
                            continue
                        except (TypeError, KeyError, ValueError):
                            reason = "schema_drift"
                    else:
                        reason = "non_object"
                rows.append({"file": name, "offset": start, "reason": reason,
                             "line_sha256": hashlib.sha256(raw[:-1] if raw.endswith(b"\n") else raw).hexdigest()})
    return rows


class AcknowledgementError(ValueError):
    """``final_su_acknowledgements.json`` is malformed (the drain reports it as unknown)."""


def not_computed(exc: Exception) -> dict:
    """The ``final_su.json`` of a drained run whose final SU could not be computed.

    The reported fields read as "no SU" (never a stale earlier result); ``status_warning`` names the
    reason. Re-run ``python -m trex.final_su`` once the cause is fixed."""
    reason = (f"acknowledgement file invalid: {exc}" if isinstance(exc, AcknowledgementError)
              else f"final SU not computed: {type(exc).__name__}: {exc}")
    return {"schema": SCHEMA, "status": "unknown", "unknown_reasons": [reason], "su": None, "by_tm": {},
            "allocated_worker_gpu_h_total": None, "run_su_per_allocated_worker_gpu_h_total": None}


def _acknowledgements(run: Path) -> dict | None:
    """The operator's reviewed unreadable rows, ``RUN_DIR/final_su_acknowledgements.json``.

    Outside ``archive/``, so the archive identity is unchanged. Strict like the archive's operator
    interruption overlay: invalid JSON, an unknown schema, a missing reviewer or time, or a malformed
    or duplicate entry is an AcknowledgementError (a ValueError), never a partly applied file. Parsed
    from the bytes it is hashed from."""
    from datetime import datetime
    path = run / ACKNOWLEDGEMENTS
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        data = json.loads(raw)
    except ValueError as exc:  # JSON or UTF-8 decoding
        raise AcknowledgementError(f"Final SU acknowledgement file is not JSON ({exc}): {path}") from None
    if not isinstance(data, dict) or data.get("schema") != ACKNOWLEDGEMENT_SCHEMA:
        raise AcknowledgementError(f"Unknown final SU acknowledgement file: {path}")
    if set(data) != {"schema", "reviewer", "acknowledged_at", "entries"}:
        raise AcknowledgementError(
            f"Final SU acknowledgement fields must be schema, reviewer, acknowledged_at, entries: {path}")
    reviewer, when, entries = data["reviewer"], data["acknowledged_at"], data["entries"]
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise AcknowledgementError(f"Final SU acknowledgement has no reviewer: {path}")
    try:
        datetime.fromisoformat(when)
    except (TypeError, ValueError):
        raise AcknowledgementError(f"Final SU acknowledgement time is not ISO 8601: {path}") from None
    if not isinstance(entries, list):
        raise AcknowledgementError(f"Invalid final SU acknowledgement entries: {path}")
    seen = set()
    for entry in entries:
        # Type checks first; an unhashable file or reason is invalid, not a TypeError.
        valid = (isinstance(entry, dict) and set(entry) == {*ACKNOWLEDGEMENT_ENTRY, "note"}
                 and isinstance(entry["file"], str) and entry["file"] in ARCHIVE_INPUTS
                 and type(entry["offset"]) is int and entry["offset"] >= 0
                 and isinstance(entry["reason"], str) and entry["reason"] in UNREADABLE_REASONS
                 and isinstance(entry["note"], str) and entry["note"].strip())
        try:
            valid = valid and require_digest(entry["line_sha256"])
        except ValueError:
            valid = False
        if not valid or (entry["file"], entry["offset"]) in seen:
            raise AcknowledgementError(f"Invalid or duplicate final SU acknowledgement entry: {path}")
        seen.add((entry["file"], entry["offset"]))
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "reviewer": reviewer,
            "acknowledged_at": when, "entries": entries}


def _unreadable_decision(snapshots, acknowledgement) -> tuple[list[str], list[dict], list[dict]]:
    """Unknown reasons from unreadable rows of both snapshots, every located row, and the
    acknowledgement entries that matched one.

    A row is acknowledged only by an entry with the same file, offset, line hash and reason. An
    unacknowledged row, an entry matching no row (stale), or a reader count the scan does not
    account for keeps the result unknown; acknowledgements clear nothing else."""
    skips, rows, reasons = {}, {}, []
    for snap in snapshots:
        for key, count in snap.skips.items():
            skips[key] = max(skips.get(key, 0), count)
        for name in sorted(ARCHIVE_INPUTS):
            counted = sum(n for key, n in snap.skips.items() if key.split(":")[0] == name)
            located = sum(1 for row in snap.rows if row["file"] == name)
            if counted != located:
                reasons.append(f"{name}: the archive reader skipped {counted} rows, the read-only scan located {located}")
        rows.update({tuple(row[k] for k in ACKNOWLEDGEMENT_ENTRY): row for row in snap.rows})
    entries = {tuple(e[k] for k in ACKNOWLEDGEMENT_ENTRY): e for e in (acknowledgement or {}).get("entries", [])}
    pending = [rows[key] for key in sorted(rows) if key not in entries]
    reasons = list(dict.fromkeys(reasons))
    if pending or reasons:
        reasons.insert(0, f"unreadable archive rows: {dict(sorted(skips.items()))}")
    reasons += [f"unreadable archive row not acknowledged in {ACKNOWLEDGEMENTS}: {json.dumps(row, sort_keys=True)}"
                for row in pending]
    reasons += [f"stale acknowledgement in {acknowledgement['path']}: "
                f"{json.dumps({k: entries[key][k] for k in ACKNOWLEDGEMENT_ENTRY}, sort_keys=True)} "
                "matches no unreadable archive row" for key in sorted(entries) if key not in rows]
    return (reasons, [dict(rows[key], acknowledged=key in entries) for key in sorted(rows)],
            [entries[key] for key in sorted(entries) if key in rows])


def status_warning(out: dict) -> str | None:
    """Why ``out`` is not a final SU (None when it is); the standalone and the drain commands print it."""
    if out["status"] == "unknown":
        return f"no final SU is reported: {'; '.join(out['unknown_reasons'])}"
    if out["status"] == "clustering_incomplete":
        return ("the objective-TM Foldseek pass failed or did not cover every strict row; no final SU is reported "
                "(re-run `python -m trex.final_su` once Foldseek covers every strict row)")
    if out["status"] == "provisional_cutoff":
        return "Allocation cutoff unavailable or changed; computed SU is provisional, not a request for extra GPU work"
    if out["status"] not in {"final", "final_at_cutoff"}:
        return (f"the latest POST drain receipt is {out['drain']['status']} (admitted L outstanding: "
                f"{out['drain']['admitted_L_outstanding']}; inputs changed while computing: "
                f"{out['drain']['inputs_changed_during_computation']}); this final SU is provisional_not_drained "
                "(POST: trex drain)")
    return None


def _denominator(run: Path, target_id: str) -> dict:
    """Campaign worker-wall GPU-h from the controller checkpoint (the stop cutoff when written)."""
    from .execution.progress_checkpoint import read_controller_checkpoint
    checkpoint = read_controller_checkpoint(SimpleNamespace(root=run / "archive"))
    count = ((checkpoint or {}).get("evidence") or {}).get("worker_wall_gpu_count")
    if checkpoint is None or str(checkpoint.get("target_id")) != str(target_id) or not count:
        return {"basis": "unavailable", "allocated_worker_gpu_h_total": None,
                "reason": "no controller checkpoint of this target with a worker GPU count"}
    stop = checkpoint.get("elapsed_basis") == "campaign_stop"
    elapsed = float(checkpoint["elapsed_wall_h"])
    return {"basis": "campaign_stop_cutoff" if stop else "periodic_checkpoint_estimate",
            "source": "archive/controller_checkpoint.json"
                      + ("" if stop else " (periodic; a lower bound of the campaign's elapsed time)"),
            "elapsed_wall_h": elapsed, "worker_wall_gpu_count": float(count),
            "allocated_worker_gpu_h_total": elapsed * float(count), "updated_at_unix": checkpoint.get("updated_at_unix")}


def _structure_hashes(results, strict, provenance) -> tuple[list[str], dict]:
    """Clustered bytes (receipt hash) against the hash recorded at evaluation."""
    if provenance is None:
        return [], {"status": "unverified_no_clustering_receipt"}
    inputs, changed, unrecorded = provenance.get("inputs") or {}, [], 0
    for record in results:
        if record.result_id not in strict or record.result_id not in inputs:
            continue
        recorded = (record.artifacts or {}).get("pdb_sha256")
        if not recorded:
            unrecorded += 1
        elif inputs[record.result_id].get("structure_sha256") != recorded:
            changed.append(record.result_id)
    return changed, {"status": "changed" if changed else "verified" if not unrecorded else "partly_unverified",
                     "unverified_no_recorded_hash": unrecorded}


def compute(run_dir, *, foldseek_binary: str, timeout_seconds: int = 3600, cluster=None) -> dict:
    """Final SU of ``run_dir`` at each TM of ``TM_SWEEP``; ``cluster`` replaces Foldseek in tests.

    Status precedence: unknown > clustering_incomplete > provisional_not_drained
    > final. Unknown: unreadable ResultRecord/ActionCandidate rows not acknowledged in either
    snapshot, a strict structure whose bytes differ from its evaluation hash, or a Foldseek binary
    other than the prepared pin. Provisional: no drained receipt, admitted L outstanding, or a
    relevant archive/ledger change (archive identity included) between the two snapshots.
    With an allocation cutoff, a result that is not unknown and has a headline SU is
    ``final_at_cutoff`` (closed, unchanged cutoff and unchanged inputs) or ``provisional_cutoff``.
    """
    from .archive import Archive
    from .campaign.environment import applied_environment
    # The attribution primitives, not the live-tick modules.
    from .evidence.attribution import (_fallback_binder_chain_id, index_actions_by_spawned_result,
                                       is_canonical_su_record)
    from .foldseek_clusterer import cluster_archive_pdbs
    from .schemas import ActionCandidate, EvidenceSummary, ResultRecord, TargetConstraint, to_jsonable
    from .campaign_profiles import complexa_inline_profile
    from .evidence.attribution import is_complexa_inline_record
    from .output_identity import prepare_archive_results
    run = Path(run_dir)
    constraint = json.loads((run / "target_constraint.json").read_text())
    target = TargetConstraint(**constraint)
    profile, profile_source = _observation_profile(run)
    pin = _foldseek_pin(run, foldseek_binary)
    from .execution import cutoff
    config_path = run / "archive" / "tranche_controller_config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    cutoff_before = cutoff.read(run / "archive") if cutoff.enabled(config) else None
    acknowledgement = _acknowledgements(run)  # a malformed file stops here, before any clustering
    binder_chain = _fallback_binder_chain_id(target)
    cluster = cluster or cluster_archive_pdbs
    objective, objective_source = objective_tm(run)
    identity = run / "archive" / "archive_identity.json"

    def snapshot():
        archive = Archive(run / "archive")
        # The archive identity is an input of the snapshot, compared like the rows.
        archive_id = json.loads(identity.read_text()).get("archive_id") if identity.is_file() else None
        results = list(archive.iter_records(ResultRecord))
        complexa = [r for r in results if str(getattr(r, "method_family", "")).startswith("complexa_")]
        if complexa_inline_profile(profile) and complexa:
            # Complexa rows carry no L chain map of their own: cluster their verified output roles.
            prepared = {r.result_id: r for r in prepare_archive_results(complexa, run / "archive")}
            results = [prepared.get(r.result_id, r) for r in results]
        spawning = index_actions_by_spawned_result(list(archive.iter_records(ActionCandidate)), results)
        strict = sorted({r.result_id for r in results
                         if r.target_id == target.target_id and is_canonical_su_record(r, spawning)})
        rows = sorted((r.result_id, _fingerprint(to_jsonable(r)) if is_dataclass(r) else None)
                      for r in results if r.result_id in set(strict))
        skips = {key: count for key, count in getattr(archive, "read_skip_counts", dict)().items()
                 if key.split(":")[0] in ARCHIVE_INPUTS and count}
        return SimpleNamespace(archive=archive, archive_id=archive_id, results=results, strict=strict, skips=skips,
                               rows=_unreadable_rows(run / "archive", skips),
                               fingerprint=_fingerprint([archive_id, rows, _ledger_state(run)[0]]))

    unknown = ([f"Foldseek binary {foldseek_binary} is not the prepared pin"]
               if pin["status"] == "differs_from_prepare_pin" else
               [f"prepared Foldseek pin unreadable ({pin['error']})"]
               if pin["status"] == "unreadable_prepare_pin" else [])
    # The run's own canonical-SU rule and clustering, also outside the campaign environment.
    with applied_environment({PROFILE_ENV: profile}):
        first = snapshot()
        archive, results, strict = first.archive, first.results, first.strict
        by_tm, hash_check = {}, {}
        for tm in sorted(set(TM_SWEEP) | {objective}):
            clusters = cluster(results, target_id=target.target_id, foldseek_binary=foldseek_binary,
                               min_tm_score=tm, timeout_seconds=timeout_seconds, only_result_ids=set(strict),
                               binder_chain_id=binder_chain)
            covered = set(strict) & set(clusters.cluster_by_result_id)
            coverage = len(covered) / len(strict) if strict else None
            complete = clusters.status in COMPLETE_STATUSES and coverage in (None, 1.0)
            by_tm[f"{tm:g}"] = {"su": len(set(clusters.cluster_by_result_id[r] for r in covered)) if complete else None,
                                "status": clusters.status, "structures": clusters.n_structures, "coverage": coverage}
            changed, hash_check[f"{tm:g}"] = _structure_hashes(results, set(strict),
                                                                getattr(clusters, "provenance", None))
            unknown += [f"TM {tm:g}: structure of {rid} differs from its evaluation hash" for rid in changed]
        last = snapshot()
    # Rows that became unreadable while clustering count too (both snapshots' reads).
    unreadable_reasons, unreadable, acknowledged = _unreadable_decision((first, last), acknowledgement)
    unknown += unreadable_reasons
    changed_inputs = first.fingerprint != last.fingerprint
    _, outstanding, unevaluated = _ledger_state(run)
    live = None
    for evidence in archive.iter_records(EvidenceSummary):
        live = {"tick_id": evidence.tick_id, "run_su_count": evidence.run_su_count,
                "su_basis": getattr(evidence, "su_basis", None)}
    # The drain-status rule (latest POST drain receipt) decides final vs provisional.
    from .campaign_entry import DRAIN_SCHEMA, latest_drain_receipt
    receipt_path, receipt = latest_drain_receipt(run)
    drain = ("no_drain_receipt" if receipt_path is None else
             "invalid_receipt" if receipt.get("schema") != DRAIN_SCHEMA else receipt.get("status"))
    # A failed or partial Foldseek pass is unknown, not zero (as the live SU): the
    # headline is reported only when the objective TM clustered every strict row.
    headline = by_tm[f"{objective:g}"]
    if unknown:
        for row in by_tm.values():
            row["su"] = None
    status = ("unknown" if unknown else "clustering_incomplete" if headline["su"] is None else
              "provisional_not_drained" if drain != "drained" or outstanding or changed_inputs else "final")
    cutoff_after = cutoff.read(run / "archive") if cutoff_before is not None else None
    if cutoff_before is not None and not unknown and headline["su"] is not None:
        status = ("final_at_cutoff" if cutoff_before.get("status") == "closed"
                  and cutoff_before == cutoff_after and not changed_inputs else "provisional_cutoff")
    su = headline["su"] if status in {"final", "provisional_not_drained", "final_at_cutoff", "provisional_cutoff"} else None
    denominator = _denominator(run, target.target_id)
    gpu_h = denominator["allocated_worker_gpu_h_total"]
    return {"schema": SCHEMA, "status": status, "unknown_reasons": unknown,
            "drain": {"receipt": None if receipt_path is None else str(receipt_path), "status": drain,
                      "admitted_L_outstanding": outstanding, "inputs_changed_during_computation": changed_inputs,
                      **unevaluated},
            "archive_id": first.archive_id,
            "unreadable_archive_rows": unreadable,
            "acknowledged_unreadable_rows": None if acknowledgement is None else {
                **{k: acknowledgement[k] for k in ("path", "sha256", "reviewer", "acknowledged_at")},
                "rows": acknowledged},
            "target_id": target.target_id, "binder_chain_id": binder_chain,
            "strict_canonical_L_rows": len(strict), "strict_result_ids_sha256": digest(strict),
            **({"strict_rows_by_source": {
                "complexa_inline": sum(is_complexa_inline_record(r) for r in results if r.result_id in set(strict)),
                "canonical_L": sum(not is_complexa_inline_record(r) for r in results if r.result_id in set(strict))}}
               if complexa_inline_profile(profile) else {}),
            **(_af2_model_counts(results, set(strict)) if complexa_inline_profile(profile) else {}),
            "objective_tm": objective, "objective_tm_source": objective_source,
            "observation_profile": profile, "observation_profile_source": profile_source,
            "foldseek_pin": pin, "structure_hashes": hash_check,
            "su": su, "by_tm": by_tm,
            "allocated_worker_gpu_h_total": gpu_h,
            "run_su_per_allocated_worker_gpu_h_total": su / gpu_h if su is not None and gpu_h else None,
            "denominator": denominator,
            "scope": (SCOPE_COMPLEXA_INLINE if complexa_inline_profile(profile) else SCOPE) if cutoff_before is None else {
                "numerator": "Available strict canonical L corpus at the verified allocation cutoff; pending measurements excluded, not failed.",
                "denominator": "Worker-wall GPU-h through same-allocation worker cleanup; CPU readout reported separately."},
            **({"allocation_cutoff": cutoff_after} if cutoff_after is not None else {}),
            "last_live_tick": live,
            "definition": ("strict canonical rows (canonical L, and Complexa finals judged by Complexa's own AF2 "
                           "check) of the recorded corpus, Foldseek easy-cluster of the binder chain (alignment "
                           "type 1) per TM; SU = distinct clusters" if complexa_inline_profile(profile) else
                           "strict canonical L rows of the recorded corpus, Foldseek "
                           "easy-cluster of the binder chain (alignment type 1) per TM; SU = distinct clusters")}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir")
    parser.add_argument("--foldseek", default=os.environ.get("TREX_FOLDSEEK_BIN", "foldseek"))
    parser.add_argument("--timeout-s", type=int, default=3600)
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    out = compute(args.run_dir, foldseek_binary=args.foldseek, timeout_seconds=args.timeout_s)
    text = json.dumps(out, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    warning = status_warning(out)
    if warning:
        print(f"WARNING: {warning}", file=sys.stderr)
    bad = [tm for tm, row in out["by_tm"].items() if row["status"] not in COMPLETE_STATUSES]
    return 1 if bad or out["su"] is None else 0  # No headline SU is a failed run of this command


if __name__ == "__main__":
    sys.exit(main())

"""Complexa output parser.

Reads:
    <output_dir>/rewards_search_binder_local_pipeline_0.csv
    (rewards_<base_config_name>_<job_id>.csv; ``REWARDS_CSV``)

CSV fields:
  Required columns:
    pdb_path                    — PDB output path on disk
    sample_type                 — "final" or "lookahead". Filter to "final".
    af2folding_plddt_log        — canonical model_1 pLDDT in 0-1 (use ×100)
    af2folding_i_pae            — canonical model_1 normalized iPAE [0-1]
    af2folding_rmsd             — canonical model_1 design-vs-prediction Cα RMSD in Å
  Optional (diagnostic):
    af2folding_i_ptm_log        — interface pTM
    af2folding_min_ipae         — min iPAE across models
    af2folding_avg_ipsae        — averaged interface pSAE
    af2folding_max_ipsae        — max iPAE-sub-error
    af2folding_con              — contact loss (lower = more contacts)
    af2folding_i_con            — interface contact loss (lower = more contacts)
    af2folding_fape             — FAPE loss

Filter rules:
  - Only emit ResultRecord for rows with `sample_type == "final"`
  - Rows with missing core metrics are emitted as diagnostic records; only
    rows with usable structure artifacts are marked for canonical scoring.
  - If that rewards CSV is missing → ParseError
  - If empty (no final samples) → return []

ResultRecord mapping:
  Native namespace (always):
    complexa_native_pLDDT / _iPAE / _binder_scRMSD := af2folding core axes
        (pLDDT via the declared fraction-unit adapter × 100)
    complexa_native_ipTM, _min_ipae, _avg_ipsae, _max_ipsae, _contact_loss,
    _interface_contact_loss, _fape := the optional af2folding diagnostics (the contact
        axes are losses; *_contact_density stays readable as an alias)
        (campaign/canonical-L scope; the native_af2 observation profile writes them
        under the unprefixed names ipTM, min_ipae, avg_ipsae, max_ipsae,
        contact_density, interface_contact_density, fape)
  native_af2 observation profile only (no campaign profile selects it): the
  controller forces the official Complexa AF2
  gate (model_1, num_recycles=3, use_initial_guess=True, use_multimer=True), so
  the original T-REX contract trusts af2folding as direct strict/SU evidence and
  ALSO writes canonical pLDDT/iPAE/binder_scRMSD/ipTM when the core axes and a
  structure exist (``strict_score_source=complexa_af2folding_canonical``).
  Canonical observation profiles: a native row never
  carries canonical keys; strict/SU come only from canonical L.
  Emission order: ``final_emission_ordinal`` = native rewards-CSV row index
  (``complexa_rewards_csv_row_order``: Complexa's prediction save order).
  result_id        := hash(target_id, candidate_id, launch namespace,
                           sample_index, pdb basename)
  parent_ids       := [ctx.candidate_id] (worker spawn point)
  method_family   := from ctx.method_family (complexa_beam, complexa_best_of_n,
  complexa_fk_steering, complexa_mcts)
  target_id        := ctx.target_id
  gpu_h := parser placeholder; the controller assigns measured job compute after
  parsing.
"""

from __future__ import annotations

import csv
import re
import hashlib
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ..identity import StorageWriteError, storage_write
from ..schemas import ResultRecord
from .native_metrics import NATIVE_PLDDT_UNITS, NativeUnitError, native_diagnostics, plddt_percent
from .types import ParseError, ParserContext

EMISSION_SOURCE = "complexa_rewards_csv_row_order"


# Parser fallback cost; the controller replaces it with measured job compute.
COMPLEXA_GPU_H_PER_FINAL = 0.5


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


#: Complexa's rewards CSV carries the whole complex's residue types as a
#: comma-separated integer string (upstream ``generate.py:358``:
#: ``",".join(residue_type.detach().cpu().numpy().astype(str))``), laid out as
#: ``target x3 || binder || pad``, and the ``pdb_path`` basename carries the real
#: (unpadded) complex length as ``_n_<N>_``. Both are enough to spot a binder that is a
#: verbatim fragment of the target **before** the structure is copied into the archive
#: and before any GPU is spent evaluating it.
_N_IN_BASENAME = re.compile(r"_n_(\d+)(?:_|$)")


def _decode_aatype(value) -> list[int] | None:
    """The rewards CSV ``aatype`` column as integer residue types; None if unusable."""
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return [int(part) for part in text.split(",")]
    except ValueError:
        return None


def _target_repeat_length(codes: list[int], total: int) -> int | None:
    """Largest ``t`` with ``codes[:3t]`` a threefold repeat and ``3t < total``.

    The target block is the homotrimer, so it is literally the same protomer three
    times. Taking the LARGEST such ``t`` is what makes this unambiguous: a protomer with
    an internal repeat could also satisfy a smaller ``t``, and a smaller ``t`` would put
    part of the target into the binder slice.
    """
    for t in range(total // 3, 0, -1):
        if 3 * t >= total:
            continue
        first = codes[:t]
        if codes[t:2 * t] == first and codes[2 * t:3 * t] == first:
            return t
    return None


def binder_is_target_copy(aatype, pdb_path: str) -> bool | None:
    """Is this row's binder a verbatim fragment of the target? ``None`` = cannot tell.

    Fails **closed**: every step that cannot be verified returns ``None``, which adds no
    bin and changes no behaviour, so a row is never mislabelled on a guess. The decoded
    layout must be self-consistent before any verdict is given -- a genuine threefold
    repeat at the front, the declared length inside the decoded array, and a homogeneous
    pad after it.

    Containment is tested in **integer space**, on the codes exactly as the CSV carries
    them. Containment is invariant under any injective relabelling, so this needs no
    residue-type alphabet and cannot drift if the upstream encoding is renumbered; the
    codes are mapped to private characters only to reuse
    ``tranche_controller.target_copy_chain`` unchanged (same predicate, same 12-residue
    floor).
    """
    codes = _decode_aatype(aatype)
    match = _N_IN_BASENAME.search(Path(pdb_path).name if pdb_path else "")
    if codes is None or match is None:
        return None
    total = int(match.group(1))
    if not 0 < total <= len(codes):
        return None
    pad = codes[total:]
    if len(set(pad)) > 1:                    # the pad must be one repeated residue type
        return None
    t = _target_repeat_length(codes, total)
    if t is None:
        return None
    binder, target = codes[3 * t:total], codes[:t]
    if not binder:
        return None
    from ..native.target_copy import target_copy_chain
    glyph = lambda seq: "".join(chr(ord("A") + (c % 26)) for c in seq)
    return target_copy_chain(glyph(binder), {"A": glyph(target)}) is not None


def _result_id(
    target_id: str,
    candidate_id: str,
    launch_namespace: str,
    sample_index: int,
    pdb_path: str,
) -> str:
    pdb_name = Path(pdb_path).name if pdb_path else ""
    blob = (
        f"{target_id}::{candidate_id}::{launch_namespace}::"
        f"{sample_index}::{pdb_name}"
    ).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


#: The one rewards table a T-REX Complexa launch writes. Complexa names it
#: ``rewards_{base_config_name}_{job_id}.csv`` (generate.py ``save_rewards_to_csv``), and
#: every launch pins ``++base_config_name=search_binder_local_pipeline`` and ``++job_id=0``
#: (backends.complexa.build_complexa_overrides). No other table in the directory is read.
REWARDS_CSV = "rewards_search_binder_local_pipeline_0.csv"


def _find_rewards_csv(output_dir: Path) -> Path | None:
    """The launch's rewards CSV (``REWARDS_CSV``), or None when it was not written."""
    path = output_dir / REWARDS_CSV
    return path if path.is_file() else None


def _resolve_structure_path(raw_path: str, output_dir: Path) -> str | None:
    """Return an absolute existing structure path, or None if unusable."""
    raw_path = (raw_path or "").strip()
    if not raw_path:
        return None
    p = Path(raw_path)
    candidates = [p] if p.is_absolute() else [output_dir / p, p]
    for cand in candidates:
        try:
            if cand.exists() and cand.suffix.lower() in {".pdb", ".cif", ".mmcif"}:
                return str(cand.resolve())
        except OSError:
            continue
    return None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _durable_structure(raw_path: str, output_dir: Path, result_id: str, archive_dir: str) -> tuple[str | None, str | None, str | None]:
    """Keep external Complexa PDBs with the worker archive, including replay.

    Native Complexa writes structures under its backend checkout. A JSONL record
    pointing there is not durable if the checkout is cleaned or replaced. The
    archive copy is content-checked and never silently overwritten by a changed
    upstream file with the same result identity.
    """
    source_name = Path(raw_path).name
    suffix = Path(source_name).suffix.lower()
    source = _resolve_structure_path(raw_path, output_dir)
    if not archive_dir:
        return source, None, None
    if not source_name or suffix not in {".pdb", ".cif", ".mmcif"}:
        return source, None, None
    archive_root = Path(archive_dir).resolve()
    staged = archive_root / f"{result_id}{suffix}"
    checksum = staged.with_name(staged.name + ".sha256")
    if source is None:
        # A restart can reparse the rewards CSV after the backend checkout has
        # disappeared. Only a previously checksummed archive copy is trusted.
        # Reading that copy is controller storage; an I/O error is retried.
        with storage_write(f"Complexa artifact archive {staged.name}"):
            if staged.is_file() and checksum.is_file():
                expected = checksum.read_text().strip()
                if len(expected) == 64 and _file_sha256(staged) == expected:
                    return str(staged.resolve()), expected, raw_path
        return None, None, None
    source_path = Path(source)
    if source_path.is_relative_to(archive_root):
        return source, None, None
    try:
        source_sha = _file_sha256(source_path)
    except OSError as error:
        raise ParseError(f"Cannot archive Complexa structure {source_path}: {error}") from error
    # The archive copy is controller storage. A failed write (ENOSPC) is
    # retried as a StorageWriteError, not a parse failure; the retry reads the worker's source
    # first, so an unreadable source still ends as a ParseError. A non-transient error
    # (missing path, permission) keeps its original ParseError.
    try:
        with storage_write(f"Complexa artifact archive {staged.name}"):
            staged.parent.mkdir(parents=True, exist_ok=True)
            if staged.exists():
                if (_file_sha256(staged) != source_sha or
                        (checksum.is_file() and checksum.read_text().strip() != source_sha)):
                    raise ParseError(f"Complexa structure changed after archival: {source_path}")
            else:
                with tempfile.NamedTemporaryFile(dir=staged.parent, prefix=f".{result_id}.", suffix=".tmp", delete=False) as temporary:
                    temporary_path = Path(temporary.name)
                    with source_path.open("rb") as original:
                        shutil.copyfileobj(original, temporary)
                    temporary.flush()
                    os.fsync(temporary.fileno())
                try:
                    if _file_sha256(temporary_path) != source_sha or _file_sha256(source_path) != source_sha:
                        raise ParseError(f"Complexa structure changed while archiving: {source_path}")
                    os.replace(temporary_path, staged)
                finally:
                    temporary_path.unlink(missing_ok=True)
            if not checksum.is_file():
                # Recover a crash between the atomic structure move and checksum
                # publication only when the source still matches the copied bytes.
                with tempfile.NamedTemporaryFile(mode="w", dir=staged.parent, prefix=f".{result_id}.", suffix=".sha256.tmp", delete=False) as temporary:
                    checksum_temp = Path(temporary.name)
                    temporary.write(source_sha + "\n")
                    temporary.flush()
                    os.fsync(temporary.fileno())
                try:
                    os.replace(checksum_temp, checksum)
                finally:
                    checksum_temp.unlink(missing_ok=True)
            return str(staged.resolve()), source_sha, source
    except StorageWriteError:
        raise
    except OSError as error:
        raise ParseError(f"Cannot archive Complexa structure {source_path}: {error}") from error


def parse_complexa_output(
    output_dir: Path, ctx: ParserContext
) -> list[ResultRecord]:
    """Convert a Complexa inference output directory into T-REX ResultRecords."""
    if not output_dir.exists():
        raise ParseError(f"Complexa output dir missing: {output_dir}")

    csv_path = _find_rewards_csv(output_dir)
    if csv_path is None:
        raise ParseError(f"Complexa output dir has no rewards_*.csv: {output_dir}")

    records: list[ResultRecord] = []
    # Prefer the spawning candidate family, then the candidate-ID family, then the
    # parser default.
    if ctx.method_family:
        family = ctx.method_family
    elif ":" in ctx.candidate_id:
        family = ctx.candidate_id.split(":")[-1]
    else:
        family = "complexa_beam"

    from ..af2_protocol import selected_observation_profile
    from ..campaign_profiles import CANONICAL_OBSERVATION_PROFILES, complexa_inline_profile
    profile = selected_observation_profile()
    # A profile judging Complexa designs by Complexa's own AF2 check takes the strict axes
    # from this row (the controller then verifies the structure and launch settings).
    inline = complexa_inline_profile(profile)
    audited = profile in CANONICAL_OBSERVATION_PROFILES and not inline
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if (row.get("sample_type") or "").strip() != "final":
                continue
            plddt_log = _safe_float(row.get("af2folding_plddt_log"))
            i_pae     = _safe_float(row.get("af2folding_i_pae"))
            rmsd      = _safe_float(row.get("af2folding_rmsd"))
            metrics: dict[str, float] = {}
            unit_violation = None
            try:
                plddt = plddt_percent(plddt_log, declared_unit=NATIVE_PLDDT_UNITS["complexa"])
            except NativeUnitError as exc:
                plddt, unit_violation = None, str(exc)
            has_core = (
                plddt is not None and i_pae is not None and rmsd is not None
            )
            if has_core:
                _maybe(metrics, "complexa_native_pLDDT", plddt)
                _maybe(metrics, "complexa_native_iPAE", i_pae)
                _maybe(metrics, "complexa_native_binder_scRMSD", rmsd)
            native_iptm = _safe_float(row.get("af2folding_i_ptm_log"))
            # Native diagnostics use the same explicit namespace in every profile.
            metrics.update(native_diagnostics(family if family.startswith("complexa_") else "complexa_beam", {
                "ipTM": native_iptm,
                "min_ipae": _safe_float(row.get("af2folding_min_ipae")),
                "avg_ipsae": _safe_float(row.get("af2folding_avg_ipsae")),
                "max_ipsae": _safe_float(row.get("af2folding_max_ipsae")),
                "contact_loss": _safe_float(row.get("af2folding_con")),
                "interface_contact_loss": _safe_float(row.get("af2folding_i_con")),
                "fape": _safe_float(row.get("af2folding_fape")),
            }))
            # native_af2 contract (no campaign profile selects it) and the Complexa inline
            # profile: the controller forces Complexa's
            # AF2RewardModel to the official verifier settings (AF2-Multimer,
            # model_1, num_recycles=3, use_initial_guess=True), so af2folding
            # is the trusted strict/SU measurement there (canonical keys
            # added below once a structure is confirmed). Other canonical
            # observation profiles never take strict axes from a native row.
            trusted = {} if audited else {"pLDDT": plddt, "iPAE": i_pae,
                                          "binder_scRMSD": rmsd, "ipTM": native_iptm}

            pdb_path_raw = (row.get("pdb_path") or "").strip()
            # `candidate_id` can intentionally repeat for warm-start Complexa
            # launches across ticks. Include a launch namespace so each
            # physical output row has a unique ResultRecord identity.
            launch_namespace = "::".join(
                part for part in (ctx.tick_id, output_dir.name) if part
            )
            rid = _result_id(
                ctx.target_id, ctx.candidate_id, launch_namespace, idx,
                pdb_path_raw,
            )
            # A binder that is a verbatim fragment of the target is disqualified
            # by construction. Spotting it here, from the rewards CSV alone, skips
            # the durable archival copy as well -- the row is still emitted in full, with
            # a bin, so nothing is silently dropped and the admission guard still decides.
            # None means "could not verify", and then nothing changes.
            is_target_copy = binder_is_target_copy(row.get("aatype"), pdb_path_raw)
            if is_target_copy:
                pdb_path, pdb_sha256, source_pdb_path = "", None, pdb_path_raw
            else:
                pdb_path, pdb_sha256, source_pdb_path = _durable_structure(
                    pdb_path_raw, output_dir, rid, ctx.artifact_archive_dir)

            bins = {"sample_index": str(idx), "final_emission_ordinal": str(idx),
                    "final_emission_ordinal_source": EMISSION_SOURCE}
            if is_target_copy is not None:
                bins["binder_is_target_copy"] = "1" if is_target_copy else "0"
            if is_target_copy:
                bins["artifact_status"] = "skipped_binder_is_target_copy"
            if unit_violation:
                bins["native_unit_violation"] = unit_violation
            if has_core and pdb_path and audited:
                bins["complexa_af2folding_status"] = "native_not_canonical_under_observation_profile"
                bins["needs_canonical_score_conversion"] = "1"
            elif has_core and pdb_path:
                metrics.update({k: v for k, v in trusted.items() if v is not None})
                bins["strict_score_source"] = "complexa_af2folding_canonical"
            elif has_core:
                bins["complexa_af2folding_status"] = "missing_structure_artifact"
                bins["score_conversion_status"] = "missing_structure_artifact"
            else:
                bins["complexa_af2folding_status"] = "missing_core_metrics"
                if pdb_path:
                    bins["needs_canonical_score_conversion"] = "1"
                else:
                    bins["score_conversion_status"] = "missing_structure_artifact"
            if pdb_path_raw and not pdb_path and not is_target_copy:
                # A deliberately skipped target copy already carries its own
                # artifact_status; it is not a missing or unusable path.
                bins["artifact_status"] = "missing_or_unusable_pdb_path"

            records.append(ResultRecord(
                result_id=rid,
                parent_ids=list(ctx.parent_ids),
                method_family=family,
                target_id=ctx.target_id,
                metrics=metrics,
                gpu_h=COMPLEXA_GPU_H_PER_FINAL,
                exit_status="ok",
                bins=bins,
                artifacts=(
                    {"pdb_path": pdb_path,
                     **({"pdb_sha256": pdb_sha256, "native_source_pdb_path": source_pdb_path}
                        if pdb_sha256 else {})}
                    if pdb_path else {}
                ),
                tick_id=(ctx.tick_id or None),
            ))
    return records


def _maybe(d: dict, key: str, value: float | None) -> None:
    if value is not None:
        d[key] = value

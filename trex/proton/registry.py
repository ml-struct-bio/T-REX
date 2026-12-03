"""Content-frozen campaign parents and center plans.

Registry files are execution authority. LLM input is an opaque registered ID,
never a path, tier, arbitrary source row or resource estimate. Imported archive
namespaces are registered here without writing anything to the source archive.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from ..af2_observation import file_sha256, verify_observation
from ..archive_import import resolve_import_namespace
from ..campaign_profiles import CAMPAIGN_DE_NOVO_GENERATORS as GENERATORS, STRUCTURAL_PROFILES
from ..identity import RecordRef, atomic_json, digest, exclusive_lock, pose_identity, require_digest
from ..output_identity import resolve_output_chains
from ..schemas import ResultRecord, to_jsonable
from . import cache
from .admission import classify_parent
from .contracts import PROTOCOL_ID, paired_arms, arm_key

# GENERATORS is the one campaign de novo generator list (also used by the export).


def checked_json(path, sha):
    """Hash-checked JSON (digest memoized by exact file signature)."""
    return cache.checked_json(path, sha)


def verify_files(files):
    if not isinstance(files, dict) or not files:
        raise ValueError("Review has no backing artifact hashes")
    for name, sha in files.items():
        if not cache.matches(Path(name), sha):
            raise ValueError("Backing review artifact changed")


def _bound_review(spec, *, parent_sha, target_sha, schema):
    """``schema`` is one schema name or a set of accepted names. A full-target review
    (``observations.geometry``) binds its subject as ``subject_sha256``; the target-frame
    full-ECD review uses ``parent_sha256``. Every other requirement is shared: the review
    must name this exact subject and target profile, carry an explicit reviewer and
    rationale, and its backing artifacts must still hash to the recorded values."""
    value = checked_json(spec["path"], spec["sha256"])
    schemas = {schema} if isinstance(schema, str) else set(schema)
    subject = value.get("subject_sha256", value.get("parent_sha256"))
    if (value.get("schema") not in schemas or subject != parent_sha
            or value.get("target_profile_sha256") != target_sha):
        raise ValueError("Review belongs to another parent or target profile")
    review = value.get("review", {})
    if not review.get("reviewer") or not review.get("rationale"):
        raise ValueError("Explicit geometry/lineage review provenance required")
    verify_files(review.get("files"))
    return value


def register_parent(adapter, manifest: dict) -> dict:
    """Import a native de novo root; arbitrary descendant migrations stay closed.

    The first migration profile accepts native generator roots only. A redesign
    parent needs a separately reviewed typed lineage graph, not inferred string
    parent_ids. Canonical AF2 is independently remeasured; the source archive's
    scores do not enter the new campaign's SU accounting.
    """
    from ..record_reconstruction import _reconstruct
    if manifest.get("schema") != "trex.ph-parent-import.v1":
        raise ValueError("Unknown parent import manifest")
    source = Path(manifest["source_archive"]).resolve()
    source_bytes = (source / "result_records.jsonl").read_bytes()
    rows = [json.loads(line) for line in source_bytes.splitlines() if line.strip()]
    matches = [r for r in rows if r.get("result_id") == manifest["source_result_id"]]
    if len(matches) != 1 or digest(matches[0]) != manifest["source_row_sha256"]:
        raise ValueError("Ambiguous or changed source archive row")
    row = matches[0]
    if row["method_family"] not in GENERATORS or row["exit_status"] != "ok":
        raise ValueError("This import profile requires a complete native de novo root")
    namespace = resolve_import_namespace(source,
        result_records_sha256=hashlib.sha256(source_bytes).hexdigest())
    origin, namespace_kind = namespace["archive_id"], namespace["kind"]
    source_ref = RecordRef(origin, "result", row["result_id"], digest(row))
    original_path = Path(row["artifacts"].get("pdb_path") or row["artifacts"].get("cif_path", ""))
    if file_sha256(original_path) != manifest["source_design_sha256"]:
        raise ValueError("Native original design artifact changed")
    parent = adapter._freeze(Path(manifest["parent_pdb"]))
    sha = file_sha256(parent)
    if sha != manifest["parent_sha256"]:
        raise ValueError("Imported design pose changed")
    mapping = resolve_output_chains(parent, adapter.target_pdb, tuple(adapter.target.chain_ids))
    identity = pose_identity(parent, target_chains=tuple(mapping["target_chains"]), binder_chain=mapping["binder_chain"])
    from .structures import read_parent
    targets = tuple(mapping["target_chains"])
    target_arg = targets[0] if len(targets) == 1 else targets
    # The parent must be the original heavy-atom design; AF predictions are not a replacement.
    read_parent(parent, mapping["binder_chain"], target_arg)
    lineage = _bound_review(manifest["lineage_review"], parent_sha=sha, target_sha=digest(adapter.target_profile),
                           schema="trex.design-lineage-review.v1")
    if (lineage.get("source_ref") != source_ref.to_dict()
            or lineage.get("source_design_sha256") != manifest["source_design_sha256"]
            or lineage.get("derivation") not in {"native_design_exact", "target_crop_coordinates_preserved"}
            or lineage.get("known_control") is not False or lineage.get("campaign_denovo") is not True):
        raise ValueError("No verified campaign de novo lineage/crop derivation")
    # Coordinate preservation is checked, not merely asserted by a review.
    source_model = read_parent(original_path, mapping["binder_chain"], target_arg)
    child_model = read_parent(parent, mapping["binder_chain"], target_arg)
    for chain, residues in child_model["chains"].items():
        native_by_key = {r["key"]: r for r in source_model["chains"][chain]}
        if chain == mapping["binder_chain"] and len(residues) != len(native_by_key):
            raise ValueError("Import lost native binder residues")
        for residue in residues:
            before = native_by_key.get(residue["key"])
            if (before is None or before["name"] != residue["name"]
                    or set(before["atoms"]) != set(residue["atoms"])
                    or any(not np.array_equal(before["atoms"][a], residue["atoms"][a]) for a in residue["atoms"])):
                raise ValueError("Crop changed original residue/atom coordinates")
    report_path = Path(manifest["L_report"]["path"])
    report = checked_json(report_path, manifest["L_report"]["sha256"])
    raw = verify_observation(report, report_path.parent)
    adapter._verify_evaluator(report)
    if (report["execution_input"]["input_sha256"] != sha
            or report["metric_audit"]["metric_reference_sha256"] != sha
            or report["execution_input"]["binder_chain"] != mapping["binder_chain"]
            or not _same_chain_set(report["execution_input"]["target_chain"], targets)):
        raise ValueError("Canonical observation does not measure original imported design")
    qualification = checked_json(manifest["qualification"]["path"], manifest["qualification"]["sha256"])
    if (qualification.get("schema") != "trex.ph-scope-qualification.v1"
            or qualification.get("evaluator_profile_sha256") != digest(adapter.evaluator)
            or qualification.get("target_profile_sha256") != digest(adapter.target_profile)):
        raise ValueError("PH qualification is not scoped to this protocol")
    verify_files(qualification.get("receipt_files"))
    observation_profile = getattr(adapter, "observation_profile", "canonical_af2_target_aligned")
    # A binder-aligned campaign parent is reviewed under the full-target geometry
    # schema (trex.observations.geometry); target-frame
    # keeps its full-ECD schema. ``reviewed`` is accepted as a synonym of ``clear``.
    geometry = _bound_review(manifest["geometry_review"], parent_sha=sha,
                            target_sha=digest(adapter.target_profile),
                            schema=(GEOMETRY_SCHEMAS if observation_profile in STRUCTURAL_PROFILES
                                    else "trex.full-ecd-geometry-review.v1"))
    if geometry.get("status") == "reviewed":
        geometry = {**geometry, "status": "clear"}
    with np.load(report["metric_audit"]["confidence_file"], allow_pickle=False) as saved:
        iptm = float(saved["native_iptm"]) if "native_iptm" in saved else None
    admission = classify_parent(metrics={"pLDDT": raw["plddt"] * 100, "ipTM": iptm,
        "scRMSD": raw["binder_scrmsd_ca"], "iPAE": raw["i_pae"]},
        common={"campaign_denovo": True, "known_control": False, "sequence_mapping_valid": True,
                "target_unchanged": True, "complete_L": True, "same_L_profile": True,
                "files_verified": True, "geometry_status": geometry["status"]}, qualification=qualification,
        policy=getattr(getattr(adapter, 'evaluation_policy', None), 'values', None),
        ph_p2_enabled=False, **({} if observation_profile == "canonical_af2_target_aligned"
                                else {"observation_profile": observation_profile}))
    rid = "import_" + digest(source_ref.to_dict())
    imported = replace(_reconstruct(ResultRecord, row), result_id=rid, parent_ids=[], target_id=adapter.target.target_id,
        metrics={},  gpu_h=0.,
        artifacts={"pdb_path": str(parent), "metric_reference_pdb": str(parent)},
        bins={"archive_id": adapter.origin, "imported_native_root": "true",
              "source_ref": json.dumps(source_ref.to_dict(), sort_keys=True),
              "binder_sequence": identity["chain_sequences"][mapping["binder_chain"]],
              "imported_historical_cost": "excluded_from_new_campaign_spend"})
    registration = {"schema": "trex.ph-parent-registration.v1", "manifest": manifest,
        "source_ref": source_ref.to_dict(), "source_row": row, "namespace_kind": namespace_kind,
        "source_namespace": namespace,
        "local_ref": RecordRef(adapter.origin, "result", rid, digest(to_jsonable(imported))).to_dict(),
        "root_ref": source_ref.to_dict(), "root_cluster": None,
        "origin_parent_key": digest(source_ref.to_dict()), "target_profile_sha256": digest(adapter.target_profile),
        "evaluator_profile_sha256": digest(adapter.evaluator), "frozen_parent": {"path": str(parent), "sha256": sha},
        "chain_map": mapping, "identity": identity, "admission": admission,
        "lineage_review": lineage, "full_ecd_geometry": geometry}
    registration_id = digest(registration)
    registration["registration_id"] = registration_id
    directory = adapter.archive.root / "proton_registry" / "parents"
    directory.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(directory / ".lock"):
        found = [r for r in adapter.archive.iter_records(ResultRecord) if r.result_id == rid]
        if found and (len(found) != 1 or found[0] != imported):
            raise ValueError("Local imported record collision")
        if not found:
            adapter.archive.append(imported)
        path = directory / f"{registration_id}.json"
        if path.exists() and json.loads(path.read_text()) != registration:
            raise ValueError("Registered parent changed")
        if not path.exists():
            atomic_json(path, registration)
    return {"path": str(path), "sha256": file_sha256(path), **registration}


def _same_chain_set(reported: str, targets) -> bool:
    """Target chains as an exact set; the report's comma order is not identity."""
    listed = [c for c in str(reported).split(",") if c]
    return len(listed) == len(set(listed)) and sorted(listed) == sorted(targets)


REGISTRY_V2 = "trex.ph-parent-registration.v2"
GEOMETRY_SCHEMAS = {"trex.full-ecd-geometry-review.v1", "trex.full-target-geometry-review.v1"}


def _registry(root) -> Path:
    return Path(root) / "proton_registry"


# ---------------------------------------------------------------------------
# Geometry review receipts. Never auto-cleared: absent -> unresolved.
# ---------------------------------------------------------------------------

def _automated_review(value) -> bool:
    """Automated (advisory observation) receipts declare it; anything else is a human/operator review."""
    reviewer = str((value.get("review") or {}).get("reviewer", ""))
    return value.get("automated") is True or reviewer.startswith("automated:")


def geometry_status(root, *, subject_sha256s, target_profile_sha256) -> dict:
    """Bound full-target geometry review for a design/prediction subject.

    Reviews live in ``proton_registry/geometry_reviews/*.json`` with a subject
    (``subject_sha256``, or ``parent_sha256`` for a full-ECD review), the target profile,
    a status in {clear|reviewed, blocked, review_required}, and an explicit
    review (reviewer, rationale, hashed backing files). Automated geometry
    receipts from the observation package use the same contract and mark
    themselves ``automated`` (reviewer ``automated:...``). Nothing is auto-cleared.

    Precedence, applied per subject:

    * any valid ``blocked`` review (automated mapping error, automated rule
      profile or human) is ``blocked``; a later human ``clear`` never supersedes it;
    * a valid human/operator review bound to the same ``subject_sha256``
      supersedes an *automated* ``review_required`` receipt (recorded as
      ``superseded_by`` on that receipt and ``precedence`` on the status);
    * an automated observation receipt (``trex.full-target-geometry-review.v1``)
      computed under another definition than the current one
      (``observations.geometry.receipt_definition_current``: algorithm, flags
      definition, rule profile) is ``stale_definition`` and never counts, so a
      corrected definition replaces it after recomputation;
    * the remaining reviews decide: none -> ``review_required``
      (``no_bound_geometry_review``, or ``automated_geometry_review_outdated_definition``
      when only stale receipts exist); all ``clear`` -> ``clear``; all
      ``review_required`` -> ``review_required``; otherwise (conflict, invalid
      review) -> ``review_required``.
    """
    from ..observations.geometry import SCHEMA as AUTOMATED_SCHEMA, receipt_definition_current
    subjects = {require_digest(s) for s in subject_sha256s if s}
    directory = _registry(root) / "geometry_reviews"
    found = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        try:
            receipt_signature = cache.signature(path)
            value = cache.json_file(path)  # parse memoized by file signature
            if not isinstance(value, dict):
                raise ValueError("Geometry review must be a JSON object")
            for field in ("schema", "subject_sha256", "parent_sha256", "status"):
                if field in value and not isinstance(value[field], str):
                    raise ValueError(f"Geometry review {field} must be a string")
            if not isinstance(value.get("review", {}), dict):
                raise ValueError("Geometry review provenance must be a JSON object")
            for field in ("rule_profile", "target_geometry"):
                if value.get(field) is not None and not isinstance(value[field], dict):
                    raise ValueError(f"Geometry review {field} must be a JSON object")
        except (OSError, ValueError, TypeError) as exc:
            # Optional diagnostic evidence cannot interrupt parent admission.
            # An unreadable receipt is unknown, never a clear geometry review.
            found.append({"path": str(path), "status": "invalid_review",
                          "subject_sha256": None, "automated": False,
                          "error_type": type(exc).__name__, "reason": str(exc)[:300]})
            continue
        subject = value.get("subject_sha256", value.get("parent_sha256"))
        if subject not in subjects:
            continue
        automated = _automated_review(value)
        if (value.get("schema") not in GEOMETRY_SCHEMAS
                or value.get("target_profile_sha256") != target_profile_sha256):
            found.append({"path": str(path), "status": "invalid_review_scope", "subject_sha256": subject,
                          "automated": automated})
            continue
        review = value.get("review", {})
        try:
            if not review.get("reviewer") or not review.get("rationale"):
                raise ValueError("Explicit geometry review provenance required")
            verify_files(review.get("files"))
        except (OSError, ValueError) as exc:
            found.append({"path": str(path), "status": "invalid_review", "reason": str(exc),
                          "subject_sha256": subject, "automated": automated})
            continue
        status = {"reviewed": "clear"}.get(value.get("status"), value.get("status"))
        if status not in {"clear", "blocked", "review_required"}:
            status = "invalid_review_status"
        try:
            receipt_sha = cache.sha256(path)
            if cache.signature(path) != receipt_signature:
                raise ValueError("Geometry review changed while reading")
            item = {"path": str(path), "sha256": receipt_sha, "status": status,
                    "subject_sha256": subject, "automated": automated}
            if automated and value.get("schema") == AUTOMATED_SCHEMA and not receipt_definition_current(value):
                item["stale_definition"] = True
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            found.append({"path": str(path), "status": "invalid_review",
                          "subject_sha256": subject, "automated": automated,
                          "error_type": type(exc).__name__, "reason": str(exc)[:300]})
            continue
        found.append(item)
    current = [item for item in found if not item.get("stale_definition")]
    valid = {"clear", "blocked", "review_required"}
    human = {}
    for item in current:
        if not item["automated"] and item["status"] in valid:
            human.setdefault(item["subject_sha256"], []).append({"path": item["path"], "sha256": item["sha256"]})
    superseded = []
    for item in current:
        if item["automated"] and item["status"] == "review_required" and item["subject_sha256"] in human:
            item["superseded_by"] = human[item["subject_sha256"]]
            superseded.append(item)
    effective = [item for item in current if not item.get("superseded_by")]
    statuses = {item["status"] for item in effective}
    if not found:
        status, reason = "review_required", "no_bound_geometry_review"
    elif not current:
        status, reason = "review_required", "automated_geometry_review_outdated_definition"
    elif "blocked" in statuses:
        status, reason = "blocked", "confirmed_geometry_failure"
    elif statuses == {"clear"}:
        status, reason = "clear", "bound_review"
    elif statuses == {"review_required"}:
        status, reason = "review_required", "bound_review_requires_review"
    else:
        status, reason = "review_required", "conflicting_or_invalid_geometry_reviews"
    out = {"status": status, "reason": reason, "reviews": found}
    if superseded:
        out["precedence"] = "human_review_supersedes_automated_review_required"
    return out


def _qualification(view) -> dict:
    """PH-P1 scope/control qualification receipt bound in the frozen config."""
    spec = (view.config.get("proton") or {}).get("ph_p1_qualification")
    if not spec:
        return {"status": "missing", "reason": "no_PH_P1_scope_qualification_receipt"}
    try:
        from .ph_p1_qualification import verify_receipt
        value = checked_json(spec["path"], spec["sha256"])
        # Only a receipt built by the PH-P1 qualification tool (actual canonical L of a
        # declared control panel on this frozen profile, never fixture-only) admits PH-P1.
        verify_receipt(value, observation_profile=getattr(view, "observation_profile", "canonical_af2_target_aligned"),
                       evaluator_profile_sha256=digest(view.evaluator),
                       target_profile_sha256=digest(view.target_profile))
        verify_files(value.get("receipt_files"))
    except (OSError, ValueError, KeyError) as exc:
        return {"status": "invalid", "reason": f"{type(exc).__name__}: {exc}"}
    return value


# ---------------------------------------------------------------------------
# Campaign view: works from a live adapter or read-only from the archive files.
# ---------------------------------------------------------------------------

class CampaignView:
    def __init__(self, archive, *, origin, config, ledger_state, target_profile, evaluator, observation_profile):
        from ..evaluation_policy import validate_binding
        self.archive, self.origin, self.config = archive, origin, config
        self.ledger_state, self.target_profile, self.evaluator = ledger_state, target_profile, evaluator
        self.observation_profile = observation_profile
        self.evaluation_policy = validate_binding(config, observation_profile)

    @classmethod
    def from_adapter(cls, adapter, ledger_state=None):
        return cls(adapter.archive, origin=adapter.origin, config=adapter.config,
                   ledger_state=ledger_state if ledger_state is not None else adapter.ledger.read(),
                   target_profile=adapter.target_profile, evaluator=adapter.evaluator,
                   observation_profile=getattr(adapter, "observation_profile", "canonical_af2_target_aligned"))

    @classmethod
    def from_archive(cls, archive):
        from ..execution.tranches import TrancheLedger
        from ..identity import archive_uuid
        config = json.loads((Path(archive.root) / "tranche_controller_config.json").read_text())
        return cls(archive, origin=archive_uuid(archive.root), config=config,
                   ledger_state=TrancheLedger(archive.root).read(), target_profile=config["target_profile"],
                   evaluator=config["evaluator_profile"],
                   observation_profile=config.get("observation_profile", "canonical_af2_target_aligned"))

    def solver_profile(self) -> dict:
        from .profiles import campaign_profile
        return campaign_profile(self.observation_profile, self.config.get("proton"))


def _row_ref_ok(rows, ref: dict, origin) -> ResultRecord | None:
    typed = RecordRef(**ref)
    matches = rows.get(typed.local_id, [])
    if typed.archive_id != origin or len(matches) != 1 or digest(to_jsonable(matches[0])) != typed.row_sha256:
        return None
    return matches[0]


def _cluster(roots, ref: dict):
    """Root-cluster lookup (RecordRef or its dict form). Root cluster or None (unknown). A lookup failure or a non-string
    cluster id is unknown, never an exception that aborts admission."""
    if roots is None:
        return None
    try:
        try:
            value = roots.cluster_of(ref)
        except (TypeError, AttributeError, KeyError):
            value = roots.cluster_of(RecordRef(**ref))
    except (TypeError, AttributeError, KeyError, ValueError):
        return None
    return value if isinstance(value, str) and value else None


def _lineage(view, source: ResultRecord, candidates: dict, rows=None) -> dict:
    """Campaign root or an exactly traceable descendant, irrespective of method."""
    if source.bins.get("imported_native_root"):
        return {"status": "imported_root_requires_explicit_import_registration"}
    launching = [candidates[c] for c in source.parent_ids if c in candidates]
    if len(launching) != 1 or launching[0].method_family != source.method_family:
        return {"status": "launch_lineage_unverified", "family": source.method_family}
    if launching[0].parent_result_id is not None or source.method_family not in GENERATORS:
        from .lineage import design_origin
        return design_origin(view, source, candidates,
                             rows if rows is not None else cache.result_index(view.archive))
    return {"status": "campaign_de_novo_root", "family": source.method_family,
            "launch_candidate_id": launching[0].candidate_id}


def _encoding_context(frozen: dict, chain_map: dict, *, family: str, L_row) -> dict:
    """Potts encoding context of a campaign parent, memoized by file signature.

    A full-atom frozen design pose is its own encoding pose (``design_pose_v1``). A backbone-only
    design pose is encoded on its exact canonical-L AF2 prediction
    (``canonical_L_af2_prediction_v1``), independently of the generating family.
    The frozen design and any separate canonical-L metric reference retain their own identities.
    """
    from . import encoding
    design = Path(frozen["path"])
    report = Path(L_row.artifacts["af2_report_path"]) if L_row is not None else None
    report_sha = L_row.artifacts.get("af2_report_sha256") if L_row is not None else None
    paths = [design] + ([report] if report is not None and report.is_file() else [])
    reference = None
    if frozen.get('reference_sha256', frozen['file_sha256']) != frozen['file_sha256']:
        if not frozen.get('reference_path') or not frozen.get('reference_sha256'):
            raise ValueError('Frozen L metric reference is missing')
        reference = {'path': frozen['reference_path'], 'sha256': frozen['reference_sha256']}
        paths.append(Path(reference['path']))
    key = (frozen["file_sha256"], chain_map["binder_chain"], tuple(chain_map["target_chains"]), family, report_sha,
           digest(reference))

    def compute():
        return encoding.resolve(design, frozen["file_sha256"], chain_map, family=family,
                                L_report_path=report, L_report_sha256=report_sha, L_metric_reference=reference)
    context = cache.memo_files("encoding_context", paths, key, compute)
    pose = context["pose"]
    if context["profile_id"] != encoding.DESIGN_POSE and not cache.matches(Path(pose["path"]), pose["sha256"]):
        raise ValueError("Prediction encoding pose changed")
    return context


def campaign_parent_entries(view: CampaignView, roots=None, *, index=None) -> list[dict]:
    """PH tier for every complete canonical primary L of the campaign.

    Pure with respect to the archive: reads frozen inputs and receipts, writes
    nothing. The configured three-axis floor and exact input/evaluation identity
    apply. Geometry and PH-P1/P2 qualification never authorize work.
    ``index`` is the projection's single result-id index.
    """
    from .parent_policy import classify as classify_campaign_parent
    from ..observations.geometry import review_required
    require_geometry = review_required(view.config)
    rows = index if index is not None else cache.result_index(view.archive)
    candidates = cache.candidate_index(view.archive)
    qualification = _qualification(view)
    from .ph_p1_qualification import control_molecules
    # Known positive binder controls of the PH-P1 panel never become redesign parents.
    known_controls = control_molecules(qualification)
    target_sha = digest(view.target_profile)
    reference_targets = _reference_target_multiset(view.target_profile)
    entries = []
    for oid, obs in sorted(view.ledger_state.get("obligations", {}).items()):
        if obs.get("status") != "complete" or not obs.get("canonical_primary", True) or not obs.get("receipt_ref"):
            continue
        from ..campaign_profiles import COMPLEXA_INLINE_SOURCE
        if obs.get("evaluation_source") == COMPLEXA_INLINE_SOURCE:
            # Judged by Complexa's own AF2 check: no canonical L report, so not a Proton parent.
            entries.append({"obligation_id": oid, "local_ref": obs["source_ref"],
                            "canonical_evaluation_ref": obs["receipt_ref"], "parent_key": digest(obs["source_ref"]),
                            "evaluation_key": obs.get("evaluation_key"), "lineage_root_ref": obs["source_ref"],
                            "root_cluster": None, "details": ["complexa_inline_evaluation_has_no_canonical_L"],
                            "lineage": {"status": "complexa_inline_evaluated"}, "admission": None,
                            "status": "complexa_inline_not_parent", "tier": None, "geometry": None})
            continue
        L_row = _row_ref_ok(rows, obs["receipt_ref"], view.origin)
        source = _row_ref_ok(rows, obs["source_ref"], view.origin)
        entry = {"obligation_id": oid, "local_ref": obs["source_ref"], "canonical_evaluation_ref": obs["receipt_ref"],
                 "parent_key": digest(obs["source_ref"]), "evaluation_key": obs.get("evaluation_key"),
                 "lineage_root_ref": obs["source_ref"], "root_cluster": None, "details": []}
        if (L_row is None or source is None
                or any(r.bins.get('archive_id', view.origin) != view.origin
                       for r in (L_row, source) if r is not None)):
            entry.update(lineage={"status": "receipt_row_changed"}, admission=None, status="incomplete",
                         tier=None, geometry=None)
            entry["details"].append("archive_row_revision_mismatch")
            entries.append(entry)
            continue
        lineage = _lineage(view, source, candidates, rows)
        entry["lineage"] = lineage
        if lineage["status"] not in {"campaign_de_novo_root", "campaign_design_descendant"}:
            # Unsupported descendants and imported roots are not admissions.
            entry.update(admission=None, status="not_parent_lineage", tier=None, geometry=None)
            entry["details"].append(lineage["status"])
            entries.append(entry)
            continue
        entry['lineage_root_ref'] = lineage.get('root_ref', obs['source_ref'])
        bins, m = L_row.bins, L_row.metrics
        from ..execution.tranches import obligation_frozen_input, request_target_sha256
        try:  # An obligation references its final row (storage v2)
            frozen = obligation_frozen_input(view.ledger_state, obs)
        except ValueError as exc:
            frozen = obs["frozen_input"]
            entry["details"].append(f"frozen_input_reference: {exc}")
        chain_map = frozen.get("chain_map") or {}
        identity = frozen.get("identity") or {}
        files_ok, mapping_ok = True, True
        try:
            if not cache.matches(Path(frozen["path"]), frozen["file_sha256"]):
                raise ValueError("frozen design input changed")
            if not cache.matches(Path(L_row.artifacts["af2_report_path"]), L_row.artifacts["af2_report_sha256"]):
                raise ValueError("L report changed")
            if Path(frozen["path"]).suffix.lower() != ".pdb":
                raise ValueError("Proton parent pose must be a PDB design input")
            # A heavy-atom design pose, or a backbone-only pose encoded on its
            # exact canonical-L AF2 prediction (never another pose).
            entry["encoding_context"] = _encoding_context(frozen, chain_map, family=lineage.get("family"),
                                                          L_row=L_row)
        except (OSError, ValueError, KeyError) as exc:
            files_ok = False
            entry["details"].append(f"files: {type(exc).__name__}: {exc}")
        # A different frozen target profile is a confirmed scope/mapping failure.
        # A target-chain multiset that differs only in this representation (the
        # L input already matched the reference target sequences) is unresolved,
        # never a confirmed failure.
        target_ok = request_target_sha256(frozen.get("request_identity")) == target_sha
        unresolved = ()
        if target_ok and _target_multiset(identity, chain_map) != reference_targets:
            unresolved = ("target_chain_multiset_representation_mismatch_unresolved",)
            entry["details"].append(unresolved[0])
        if bins.get("molecule_key") != obs["molecule_key"] or identity.get("molecule_key") != obs["molecule_key"]:
            mapping_ok = False
            entry["details"].append("molecule_identity_mismatch")
        same_profile = (bins.get("observation_profile") == view.observation_profile
                        and bins.get("scoring_protocol_status") == "verified")
        complete_L = (bins.get("evaluation_status") == "complete"
                      and bins.get("canonical_primary") in {True, "true"})
        geometry = (geometry_status(view.archive.root, subject_sha256s=[frozen.get("file_sha256")],
                                    target_profile_sha256=target_sha) if require_geometry else None)
        common = {"campaign_denovo": True, "known_control": obs["molecule_key"] in known_controls,
                  "sequence_mapping_valid": mapping_ok, "target_unchanged": bool(target_ok),
                  "complete_L": complete_L, "same_L_profile": same_profile, "files_verified": files_ok,
                  **({"geometry_status": geometry["status"]} if require_geometry else {})}
        metrics = {"pLDDT": m.get("pLDDT"), "ipTM": m.get("iptm", m.get("ipTM")),
                   "scRMSD": m.get("binder_scRMSD"), "iPAE": m.get("iPAE")}
        try:
            admission = classify_campaign_parent(metrics=metrics, common=common, config=view.config,
                                        policy=getattr(getattr(view, 'evaluation_policy', None), 'values', None),
                                        observation_profile=view.observation_profile, unresolved=unresolved)
        except ValueError as exc:
            entry.update(admission=None, status="incomplete", tier=None, geometry=geometry)
            entry["details"].append(f"metrics: {exc}")
            entries.append(entry)
            continue
        entry.update(admission=admission, status=admission["status"], tier=admission["tier"],
                     geometry=geometry, frozen_parent={"path": frozen["path"], "sha256": frozen["file_sha256"]},
                     chain_map=chain_map, identity=identity,
                     root_cluster=_cluster(roots, entry['lineage_root_ref']) if roots is not None else None)
        entries.append(entry)
    return entries


def _reference_target_multiset(target_profile) -> list:
    """Frozen campaign target chains (three-letter residues) as an unordered multiset."""
    chains = {}
    for row in target_profile["residue_mapping"]:
        chain, _, _, name = row["pdb"]
        chains.setdefault(chain, []).append(name)
    if sorted(chains) != sorted(target_profile["target_chains"]):
        raise ValueError("Target residue mapping does not cover the target chains")
    return sorted(json.dumps(v) for v in chains.values())


def _target_multiset(identity, chain_map) -> list | None:
    """Design input target chains as a multiset; chain letters may be renamed by a generator."""
    from .structures import AA3
    try:
        return sorted(json.dumps([AA3[a] for a in identity["chain_sequences"][c]])
                      for c in chain_map["target_chains"])
    except (KeyError, TypeError):
        return None


def _registration_v2(view, entry, profile) -> dict:
    from .profiles import profile_digest
    context = entry.get("encoding_context") or {}
    reference = context.get("canonical_L_metric_reference")
    return {"schema": REGISTRY_V2, "kind": "campaign_canonical_L", "archive_id": view.origin,
            "local_ref": entry["local_ref"], "canonical_evaluation_ref": entry["canonical_evaluation_ref"], "obligation_id": entry["obligation_id"],
            "evaluation_key": entry["evaluation_key"], "root_ref": entry["lineage_root_ref"],
            "origin_parent_key": entry["parent_key"], "lineage": entry["lineage"],
            "target_profile_sha256": digest(view.target_profile), "evaluator_profile_sha256": digest(view.evaluator),
            "observation_profile": view.observation_profile, "solver_profile_id": profile["profile_id"],
            "solver_profile_sha256": profile_digest(profile),
            "frozen_parent": entry["frozen_parent"], "chain_map": entry["chain_map"], "identity": entry["identity"],
            "admission": entry["admission"], "full_ecd_geometry": entry["geometry"], "root_cluster": None,
            "root_cluster_source": "live_structural_roots_map_not_registration_identity",
            # The encoding context is recorded only when non-default. A separate canonical L reference
            # remains bound even when encoding uses the default design pose.
            **({"encoding_context": entry["encoding_context"]}
               if context.get("profile_id", "design_pose_v1") != "design_pose_v1"
               else {"canonical_L_metric_reference": reference} if reference else {})}


def _compact_entry(entry: dict) -> dict:
    """Snapshot form of an admission entry (bounds disk growth).

    The full PH-P1 qualification receipt is stored once per snapshot instead of
    once per entry, and the frozen pose identity (all chain sequences) stays in
    the ledger obligation and the registration, referenced by its digest.
    """
    out = {k: v for k, v in entry.items() if k not in {"identity", "encoding_context"}}
    if entry.get("encoding_context") is not None:  # profile and pose digest; full record in the registration
        out["encoding_context"] = {"profile_id": entry["encoding_context"]["profile_id"],
                                   "pose_sha256": entry["encoding_context"]["pose"]["sha256"]}
    if entry.get("identity") is not None:
        out["identity_ref"] = {"molecule_key": entry["identity"].get("molecule_key"),
                               "pose_sha256": entry["identity"].get("pose_sha256"),
                               "identity_sha256": digest(entry["identity"]),
                               "source": "ledger obligation frozen_input.identity"}
    if entry.get("admission") and "qualification" in entry["admission"]:
        out["admission"] = {**entry["admission"],
                            "qualification": {"snapshot_field": "qualification",
                                              "sha256": digest(entry["admission"]["qualification"])}}
    return out


def admit_campaign_parents(adapter, roots=None, *, ledger_state=None, index=None) -> dict:
    """Controller-driven admission each snapshot. Writes only registrations
    for admissible parents plus a content-addressed admission receipt."""
    view = CampaignView.from_adapter(adapter, ledger_state)
    profile = view.solver_profile()
    entries = campaign_parent_entries(view, roots, index=index)
    directory = _registry(adapter.archive.root) / "parents"
    directory.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        if entry["status"] != "admissible":
            continue
        registration = _registration_v2(view, entry, profile)
        registration_id = digest(registration)
        registration["registration_id"] = registration_id
        with exclusive_lock(directory / ".lock"):
            path = directory / f"{registration_id}.json"
            if path.exists() and json.loads(path.read_text()) != registration:
                raise ValueError("Registered parent changed")
            if not path.exists():
                atomic_json(path, registration)
        entry["registration_id"] = registration_id
    # Content-addressed by the admission state itself (not the ledger revision),
    # so unchanged ticks reuse one receipt instead of growing the registry.
    qualification = next((e["admission"]["qualification"] for e in entries if e.get("admission")), None)
    receipt = {"schema": "trex.ph-admission-snapshot.v2", "archive_id": view.origin,
               "observation_profile": view.observation_profile,
               "solver_profile_id": profile["profile_id"], "entries": [_compact_entry(e) for e in entries],
               "qualification": qualification,
               "entry_compaction": "qualification stored once; pose identity by digest",
               "roots_receipt": getattr(roots, "receipt", None) if roots is not None else None}
    receipt["snapshot_id"] = digest(receipt)
    snapshots = _registry(adapter.archive.root) / "admission_snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    path = snapshots / f"{receipt['snapshot_id']}.json"
    with exclusive_lock(snapshots / ".lock"):
        if not path.exists():
            atomic_json(path, receipt)
        atomic_json(snapshots / "latest.json", {"snapshot_id": receipt["snapshot_id"],
                                                 "sha256": file_sha256(path),
                                                 "ledger_revision": view.ledger_state.get("revision")})
    return receipt


def load_parent(adapter, parent_id, *, index=None, require_current_admission=True):
    """Re-verify a registration. ``index`` is the caller's single result-id index;
    without one the per-revision cached index is used, never a fresh scan
    per call. No ledger read here: this runs inside reservation transactions.

    ``require_current_admission=False`` (the evidence path of already executed
    groups) still verifies the registration's integrity (digest, scope, rows, frozen
    bytes, L receipt, profiles) but does not refuse it when the admission evidence
    changed since admission (PH-P1 qualification, PH-P2 enable, geometry review or
    policy, exploratory reclassification); the result then carries
    ``parent_admission_current: False`` and the reason."""
    path = adapter.archive.root / "proton_registry" / "parents" / f"{require_digest(parent_id)}.json"
    value = cache.json_file(path)
    payload = {k: v for k, v in value.items() if k != "registration_id"}
    if value["registration_id"] != parent_id or digest(payload) != parent_id:
        raise ValueError("Parent registration digest mismatch")
    from .geometry_admission import selected_policy
    if "namespace_kind" in value and value["namespace_kind"] != "native_archive_uuid":
        raise ValueError("Parent registration requires a recorded archive UUID")
    if (value["target_profile_sha256"] != digest(adapter.target_profile)
            or value["evaluator_profile_sha256"] != digest(adapter.evaluator)):
        raise ValueError("Parent registry belongs to another protocol")
    if ('parent_criteria' not in value['admission'] and selected_policy(adapter.config)
            and value['admission']['tier'] != 'PH-P0'):
        raise ValueError('Selected Proton policy requires a canonical strict parent')
    def row(ref):
        found = _row_ref_ok(index if index is not None else cache.result_index(adapter.archive, append_only_prefix=True),
                            ref, adapter.origin)
        if found is None and index is None:  # prefix miss: refresh once from the current archive
            found = _row_ref_ok(cache.result_index(adapter.archive), ref, adapter.origin)
        return found
    if row(value["local_ref"]) is None:
        raise ValueError("Registered parent row changed")
    if value.get('lineage', {}).get('status') in {'campaign_mpnn_descendant', 'campaign_design_descendant'}:
        # May run under the reservation ledger lock: recheck frozen row/candidate
        # hashes without recursively reading the ledger. The registration binds
        # the canonical links verified during admission.
        lineage = value['lineage']
        candidates = cache.candidate_index(adapter.archive)
        if (lineage.get('root_ref') != value['root_ref']
                or not lineage.get('ancestor_refs') or not lineage.get('launch_refs')
                or any(row(ref) is None for ref in lineage['ancestor_refs'])
                or any(candidates.get(ref['candidate_id']) is None
                       or digest(to_jsonable(candidates[ref['candidate_id']])) != ref['row_sha256']
                       for ref in lineage['launch_refs'])):
            raise ValueError('Registered design ancestry changed')
    if not cache.matches(Path(value["frozen_parent"]["path"]), value["frozen_parent"]["sha256"]):
        raise ValueError("Frozen parent bytes changed")
    reference = value.get("canonical_L_metric_reference")
    if reference and not cache.matches(Path(reference['path']), reference['sha256']):
        raise ValueError('Registered canonical L metric reference changed')
    context = value.get("encoding_context")
    if context is not None:  # the encoding pose is part of the registered parent
        from .encoding import AF2_PREDICTION
        if (context.get("profile_id") != AF2_PREDICTION
                or context.get("metric_reference_sha256") != value["frozen_parent"]["sha256"]
                or not cache.matches(Path(context["pose"]["path"]), context["pose"]["sha256"])):
            raise ValueError("Registered prediction encoding pose changed or is inconsistent")
        reference = context.get('canonical_L_metric_reference')
        if reference and not cache.matches(Path(reference['path']), reference['sha256']):
            raise ValueError('Registered canonical L metric reference changed')
    if value.get("schema") == REGISTRY_V2:
        from .profiles import campaign_profile, profile_digest, is_official
        L_row = row(value["canonical_evaluation_ref"])
        if L_row is None:
            raise ValueError("Registered parent L receipt row changed")
        if not cache.matches(Path(L_row.artifacts["af2_report_path"]), L_row.artifacts["af2_report_sha256"]):
            raise ValueError("Registered parent L report changed")
        if value["observation_profile"] != getattr(adapter, "observation_profile", "canonical_af2_target_aligned"):
            raise ValueError("Parent registry belongs to another observation profile")
        configured = campaign_profile(value['observation_profile'], adapter.config.get('proton'))
        if configured['profile_id'] != value['solver_profile_id']:
            raise ValueError('Parent registration belongs to another solver profile')
        if is_official(configured) and profile_digest(configured) != value.get('solver_profile_sha256'):
            raise ValueError('Parent registration belongs to different native settings')
        try:
            change = _admission_change(adapter, value)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if require_current_admission:
                raise
            change = f"admission evidence not verifiable now: {type(exc).__name__}: {exc}"[:300]
        if change is not None:
            if require_current_admission:
                raise ValueError(change)
            return {"path": str(path), "sha256": cache.sha256(path), **value,
                    "parent_admission_current": False, "parent_admission_change": change}
        return {"path": str(path), "sha256": cache.sha256(path), **value}
    observed = value["manifest"]["L_report"]
    report, _ = cache.verified_observation(Path(observed["path"]), observed["sha256"])
    adapter._verify_evaluator(report)
    verify_files(value["admission"]["qualification"]["receipt_files"])
    for review in (value["lineage_review"], value["full_ecd_geometry"]):
        verify_files(review["review"]["files"])
    return {"path": str(path), "sha256": cache.sha256(path), **value}


def _admission_change(adapter, value) -> str | None:
    """Why a v2 registration's admission evidence is no longer current, or None
    (``load_parent`` decides whether that refuses)."""
    if 'parent_criteria' in value['admission']:
        from .parent_policy import classify
        old = value['admission']
        fresh = classify(metrics=old['raw_L'], common=old['common'], config=adapter.config,
                         observation_profile=value['observation_profile'],
                         policy=getattr(getattr(adapter, 'evaluation_policy', None), 'values', None),
                         unresolved=old.get('unresolved', ()))
        if fresh != old or fresh['status'] != 'admissible':
            return 'Proton parent criteria or admission changed since registration'
        return None
    qualification = value["admission"]["qualification"]
    if qualification != _qualification(adapter):
        return "PH-P1 qualification changed since admission"
    if value["admission"]["PH_P2_enabled"] != (adapter.config.get("proton") or {}).get("ph_p2_enabled", False):
        return "PH-P2 enable changed since admission"
    from ..observations.geometry import review_required
    require_geometry = review_required(adapter.config)
    if require_geometry != ("geometry_status" in value["admission"]["common"]):
        return "Parent geometry review requirement changed since admission"
    current = None
    if require_geometry:
        current = geometry_status(adapter.archive.root, subject_sha256s=[value["frozen_parent"]["sha256"]],
                                  target_profile_sha256=value["target_profile_sha256"])
        if current["status"] != value["full_ecd_geometry"]["status"]:
            return "Parent geometry review changed since admission"
    from .geometry_admission import selected_policy, apply_policy
    selected = selected_policy(adapter.config)
    if selected != value['admission'].get('geometry_admission_policy'):
        return 'Parent geometry admission policy changed since admission'
    if selected:
        old = value['admission']
        common = {**old['common'], **({'geometry_status': current['status']} if require_geometry else {})}
        fresh = classify_parent(metrics=old['raw_L'], common=common, require_geometry=require_geometry,
            policy=getattr(getattr(adapter, 'evaluation_policy', None), 'values', None),
            qualification=qualification, ph_p2_enabled=old['PH_P2_enabled'],
            full_ecd_observation=old['full_ecd_observation'], observation_profile=value['observation_profile'])
        fresh = apply_policy(fresh, current, config=adapter.config)
        if fresh != old or fresh['status'] != 'admissible':
            return 'Exploratory parent evidence changed since admission'
    return None


# ---------------------------------------------------------------------------
# Center-plan source identity and explicit retirement.
# ---------------------------------------------------------------------------

RETIREMENT_SCHEMA = "trex.proton-plan-retirement.v1"
RETIRE_REASONS = frozenset({"adapter_source_changed", "parent_registration_unavailable",
                            "parent_not_admissible", "operator"})


class PlanStale(ValueError):
    """A registered, unexecuted plan was prepared under other Proton adapter source.

    ``encoded_context_id`` hashes every ``trex/proton/*.py``; the runner would
    reject the reconstruction only after fresh HBPLUS/encoding work, so a stale
    plan is refused before reservation or dispatch instead.
    """


class ParentUnavailable(ValueError):
    """The plan's parent registration no longer verifies or is no longer admissible."""


def current_source_hashes() -> dict:
    """Exactly the runner's ``adapter_source_hashes`` for this source tree."""
    return {p.name: cache.sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def source_revision() -> str:
    return digest(current_source_hashes())


def _retirement_path(root, group_id) -> Path:
    return _registry(root) / "retired_plans" / f"{require_digest(group_id)}.json"


def retirement(root, group_id) -> dict | None:
    """The immutable retirement receipt of a plan, or None."""
    path = _retirement_path(root, group_id)
    if not path.exists():
        return None
    value = cache.json_file(path)
    if (value.get("schema") != RETIREMENT_SCHEMA or value.get("center_plan_id") != group_id
            or value.get("reason") not in RETIRE_REASONS):
        raise ValueError("Invalid center plan retirement receipt")
    return value


def reserved_groups(state) -> set:
    """Groups held by a paired block; a block that provably never started releases its group."""
    from ..execution.tranches import never_started
    return {b.get("paired_group_id") for b in state.get("batches", {}).values()
            if b.get("admission_mode") == "paired_block" and not never_started(b)}


def retire_plan(adapter, group_id, *, reason, detail, actor="controller") -> dict:
    """Remove a registered plan from future selection while preserving its bytes.

    Paired blocks retain their plan reservation until proven never
    started. Retirement and paired reservation share the ledger lock; a paired
    plan cannot be both reserved and retired. Existing work and archived outputs
    remain intact. The receipt records the reason and source revision.
    """
    if reason not in RETIRE_REASONS:
        raise ValueError("Unknown center plan retirement reason")
    plan_path = _registry(adapter.archive.root) / "plans" / f"{require_digest(group_id)}.json"
    path = _retirement_path(adapter.archive.root, group_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(adapter.ledger.lock):
        state = adapter.ledger._read()
        if group_id in reserved_groups(state):
            raise ValueError("A reserved paired plan cannot be retired")
        existing = retirement(adapter.archive.root, group_id)
        if existing is not None:
            return existing
        value = {"schema": RETIREMENT_SCHEMA, "center_plan_id": group_id,
                 "registered_plan_sha256": cache.sha256(plan_path), "reason": reason,
                 "detail": str(detail)[:2000], "actor": actor, "ledger_revision": state["revision"],
                 "source_revision": source_revision(), "retired_at": time.time(),
                 "semantics": "excluded from future selection; registered bytes and existing work retained"}
        atomic_json(path, value)
    return value


def _parent_confirmed_blocked(adapter, plan) -> bool:
    """Parent loss of a geometry-gated registration: a bound geometry review confirmed a failure.

    Reviews are append-only, so ``blocked`` never returns to ``clear``. Other
    parent verification failures (an unreadable or changed receipt) may be
    transient or operator-repairable and never retire automatically.
    """
    from ..observations.geometry import review_required
    if not review_required(adapter.config):
        return False
    try:
        path = _registry(adapter.archive.root) / "parents" / f"{require_digest(plan['parent_id'])}.json"
        registration = cache.json_file(path)
        if 'parent_criteria' in registration.get('admission', {}):
            # Current parent authority is quality/input identity; geometry is diagnostic.
            return False
        status = geometry_status(adapter.archive.root, subject_sha256s=[registration["frozen_parent"]["sha256"]],
                                 target_profile_sha256=registration["target_profile_sha256"])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return status["status"] == "blocked"


def retire_unusable_plans(adapter, *, parent_keys=None, actor="controller") -> list[dict]:
    """Retire unreserved plans that can never execute: prepared under other
    Proton source, or whose parent has a confirmed geometry failure.

    Anything else that makes a plan unavailable (unreadable files, a changed
    receipt, a qualification that no longer verifies) leaves it registered and
    visibly unavailable; the operator may retire it explicitly (``retire_plan``).
    """
    directory = _registry(adapter.archive.root) / "plans"
    reserved = reserved_groups(adapter.ledger.read())
    out = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        group = path.stem
        if group in reserved or retirement(adapter.archive.root, group) is not None:
            continue
        plan = cache.json_file(path)
        if parent_keys is not None and _plan_parent_key_or_none(adapter, plan) not in parent_keys:
            continue
        try:
            load_plan(adapter, group)
            continue
        except PlanStale as exc:
            reason, detail = "adapter_source_changed", str(exc)
        except ParentUnavailable as exc:
            if not _parent_confirmed_blocked(adapter, plan):
                continue
            reason, detail = "parent_not_admissible", f"confirmed_geometry_failure: {exc}"
        except (OSError, ValueError, KeyError, TypeError):
            continue  # plan/runtime integrity problems stay visible as unavailable, never retired
        out.append(retire_plan(adapter, group, reason=reason, detail=detail, actor=actor))
    return out


def _registered_plans(root, *, include_retired=False) -> list[dict]:
    """Registered plans, excluding retired plans unless requested."""
    directory = _registry(root) / "plans"
    out = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        if not include_retired and retirement(root, path.stem) is not None:
            continue
        out.append(cache.json_file(path))
    return out


def stage_cap_check(registered: list[dict], *, parent_key: str, family: str) -> dict:
    """Compatibility summary; parent/family/stage counts do not grant or deny execution."""
    from .contracts import family_stage
    stage = family_stage(family)
    parents = {p['origin_parent_key'] for p in registered}
    return {'stage':stage, 'allowed':True, 'reasons':[],
            'registered_parent_count':len(parents | {parent_key})}


def _prepared_family(result: dict, family: str, plan_path: Path) -> None:
    """The preparation receipt must show this family's plan as prepared.

    A partially successful preparation (another family failed) still registers
    the families it prepared; receipts without per-family groups
    are accepted only when the whole run was ``prepared``.
    """
    groups = result.get("groups")
    if groups is None:
        if result.get("status") != "prepared":
            raise ValueError("Center preparation is not bound to registered parent")
        return
    entry = [g for g in groups if g.get("family") == family]
    if (result.get("status") not in {"prepared", "incomplete"} or len(entry) != 1
            or entry[0].get("status") != "prepared"
            or entry[0].get("center_plan_sha256") != file_sha256(plan_path)):
        raise ValueError("Center preparation for this family did not complete")


def register_plan(adapter, *, parent_id, prepared_root, family):
    from .contracts import family_stage
    from .profiles import campaign_profile, plan_profile, configured_families, profile_digest, is_official
    parent = load_parent(adapter, parent_id)
    expected = campaign_profile(getattr(adapter, "observation_profile", "canonical_af2_target_aligned"), adapter.config.get("proton"))
    if parent["admission"]["status"] != "admissible" or family not in configured_families(expected):
        raise ValueError("Ineligible parent/family")
    root = Path(prepared_root)
    request = json.loads((root / "request.json").read_text())
    result = json.loads((root / "run_result.json").read_text())
    if (request["mode"] != "prepare_centers" or request["parent_registration_sha256"] != parent["sha256"]
            or request["parent_sha256"] != parent["frozen_parent"]["sha256"]):
        raise ValueError("Center preparation is not bound to registered parent")
    plan_path = root / family / "center_plan.json"
    _prepared_family(result, family, plan_path)
    plan = json.loads(plan_path.read_text())
    group = plan["comparison_group_id"]
    invalid_conditions = ("arms" in plan) if is_official(expected) else plan.get("arms") != paired_arms()
    if digest({k: v for k, v in plan.items() if k != "comparison_group_id"}) != group or invalid_conditions:
        raise ValueError("Frozen plan identity/arm mismatch")
    if plan["family"] != family:
        raise ValueError("Prepared plan family mismatch")
    profile = plan_profile(plan)
    expected = campaign_profile(getattr(adapter, "observation_profile", "canonical_af2_target_aligned"), adapter.config.get("proton"))
    if profile_digest(profile) != profile_digest(expected):
        raise ValueError("Center plan solver profile/direction differs from the campaign profile")
    targets = list(parent["chain_map"]["target_chains"])
    if (len(targets) != len(adapter.target_profile["target_chains"])
            or plan.get("target_chains", targets) != targets):
        raise ValueError("Center plan target context differs from the campaign target chains")
    context_path = root / "context.json"
    context = json.loads(context_path.read_text())
    if (context["encoded_context_id"] != plan["context_hash"]
            or file_sha256(root / "encoded_context.npz") != context["encoded_context_sha256"]
            or context["parent_sha256"] != parent["frozen_parent"]["sha256"]):
        raise ValueError("Center tables/context mismatch")
    # The plan, its preparation context and the registered parent name one encoding context.
    from .encoding import DESIGN_POSE
    registered_context = parent.get("encoding_context") or {"profile_id": DESIGN_POSE}
    prepared_context = context.get("encoding_context") or {"profile_id": DESIGN_POSE}
    plan_context = plan.get("encoding_context") or {"profile_id": DESIGN_POSE}
    if not (registered_context["profile_id"] == prepared_context["profile_id"] == plan_context["profile_id"]):
        raise ValueError("Center plan encoding context differs from the registered parent")
    if registered_context["profile_id"] != DESIGN_POSE and not (
            registered_context["pose"]["sha256"] == prepared_context.get("encoding_pose_sha256")
            == plan_context.get("encoding_pose_sha256")
            and plan_context.get("metric_reference_sha256") == parent["frozen_parent"]["sha256"]):
        raise ValueError("Center plan was encoded on another pose than the registered prediction encoding pose")
    sources = context.get("adapter_source_hashes")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("Preparation context lacks the Proton adapter source hashes")
    if sources != current_source_hashes():
        raise PlanStale("Center preparation used other Proton adapter source than this controller")
    if retirement(adapter.archive.root, group) is not None:
        raise ValueError("This center plan identity was retired; a new plan needs a new preparation identity")
    stage = family_stage(family)  # Describes center composition, not a prerequisite.
    destination = adapter.archive.root / "proton_registry" / "plans"
    destination.mkdir(parents=True, exist_ok=True)
    frozen_plan = adapter._freeze(plan_path)
    frozen_baseline = adapter._freeze(root / family / "pinned_baseline.json")
    frozen_context = adapter._freeze(context_path)
    diagnostics_path = root / family / "normalization_diagnostics.json"
    frozen_diagnostics = adapter._freeze(diagnostics_path) if diagnostics_path.exists() else None
    registered = {"schema": "trex.registered-proton-plan.v1", "parent_id": parent_id, "family": family,
        "protocol_id": plan["protocol_id"], "center_plan_id": group, "comparison_group_id": group,
        "plan_path": str(frozen_plan), "plan_sha256": file_sha256(frozen_plan),
        "pinned_baseline": {"path": str(frozen_baseline), "sha256": file_sha256(frozen_baseline)},
        "preparation_result": str(root / "run_result.json"), "preparation_result_sha256": file_sha256(root / "run_result.json"),
        "runtime_manifest": request["runtime_manifest"], "runtime_manifest_sha256": request["runtime_manifest_sha256"],
        "cpu_threads": request["cpu_threads"], "design_keys": [arm_key(group, arm) for arm in paired_arms()]}
    if is_official(profile):
        registered.pop("design_keys")  # Exact output keys are created by execution conditions.
    registered.update(stage=stage, origin_parent_key=parent["origin_parent_key"],
                      solver_profile_id=profile["profile_id"], adapter_source_hashes=sources,
                      source_revision=digest(sources),
                      preparation_context={"path": str(frozen_context), "sha256": file_sha256(frozen_context)})
    if frozen_diagnostics is not None:
        registered["normalization_diagnostics"] = {"path": str(frozen_diagnostics),
                                                   "sha256": file_sha256(frozen_diagnostics)}
    with exclusive_lock(destination / ".lock"):
        path = destination / f"{group}.json"
        if path.exists():
            if json.loads(path.read_text()) != registered:
                raise ValueError("Registered plan revision collision")
            return registered
        atomic_json(path, registered)
    return registered


def profile_is_legacy(profile) -> bool:
    from .profiles import is_default_acidic_on
    return is_default_acidic_on(profile)


def _plan_parent_key(adapter, plan) -> str:
    if plan.get("origin_parent_key"):
        return plan["origin_parent_key"]
    path = adapter.archive.root / "proton_registry" / "parents" / f"{require_digest(plan['parent_id'])}.json"
    return json.loads(path.read_text())["origin_parent_key"]


def _plan_parent_key_or_none(adapter, plan):
    try:
        return _plan_parent_key(adapter, plan)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _plan_source_hashes(plan: dict, native: dict) -> dict | None:
    recorded = plan.get("adapter_source_hashes")
    if recorded is not None:
        return recorded
    # A registration without recorded hashes: the preparation context
    # next to the bound run_result names them (and must be that plan's context).
    try:
        context = cache.json_file(Path(plan["preparation_result"]).parent / "context.json")
    except (ValueError, KeyError) as exc:  # an unreadable file (OSError) stays an I/O failure
        raise PlanStale(f"Center plan source revision is unverifiable: {type(exc).__name__}: {exc}") from exc
    if context.get("encoded_context_id") != native.get("context_hash"):
        raise PlanStale("Center plan source revision is unverifiable: preparation context mismatch")
    return context.get("adapter_source_hashes")


def load_plan(adapter, group_id, *, index=None, execution=True):
    """Re-verify a registered plan. ``execution=True`` (reservation, dispatch,
    LLM offer) also refuses a plan prepared under other Proton adapter source;
    evidence of an already reserved/executed group uses
    ``execution=False`` so a later source change never hides measured arms, and
    neither does a later change of the parent's admission evidence: its
    registration is verified for integrity only and flagged
    (``parent_admission_current``)."""
    from .profiles import campaign_profile, plan_profile, profile_digest
    path = adapter.archive.root / "proton_registry" / "plans" / f"{require_digest(group_id)}.json"
    plan = cache.json_file(path)
    retired = retirement(adapter.archive.root, group_id)
    if retired is not None:
        raise ValueError(f"Center plan retired: {retired['reason']}")
    native = checked_json(plan["plan_path"], plan["plan_sha256"])
    if native["comparison_group_id"] != group_id or plan["comparison_group_id"] != group_id:
        raise ValueError("Registered group ID mismatch")
    if execution and _plan_source_hashes(plan, native) != current_source_hashes():
        raise PlanStale("Center plan is stale: Proton adapter source changed since preparation; "
                        "retire it and re-prepare under the current source")
    try:
        parent = load_parent(adapter, plan["parent_id"], index=index, require_current_admission=execution)
    except ValueError as exc:
        raise ParentUnavailable(f"Parent registration unavailable: {exc}") from exc
    if parent["admission"]["status"] != "admissible":
        raise ParentUnavailable("Parent not admitted")
    if not cache.matches(Path(plan["runtime_manifest"]), plan["runtime_manifest_sha256"]):
        raise ValueError("Registered runtime changed")
    profile = plan_profile(native)
    if profile_digest(profile) != profile_digest(campaign_profile(getattr(adapter, "observation_profile", "canonical_af2_target_aligned"),
                                                 adapter.config.get("proton"))):
        raise ValueError("Registered plan belongs to another solver profile/direction")
    if plan.get("normalization_diagnostics"):
        checked_json(plan["normalization_diagnostics"]["path"], plan["normalization_diagnostics"]["sha256"])
    return plan, parent


def execution_contract(adapter, candidate, *, index=None, loaded=None):
    from .contracts import family_stage
    from .encoding import request_fields as encoding_request_fields
    from .profiles import plan_profile, request_fields
    plan, parent = loaded if loaded is not None else load_plan(adapter, candidate.config_delta["center_plan_id"],
                                                               index=index)
    if candidate.parent_result_id != parent["local_ref"]["local_id"]:
        raise ValueError("Proton candidate refers to a different parent")
    checked_json(plan["runtime_manifest"], plan["runtime_manifest_sha256"])
    python = adapter.config["proton"]["python"]
    if not cache.matches(Path(python), adapter.config["proton"]["python_sha256"]):
        raise ValueError("Proton Python executable changed")
    profile = plan_profile(checked_json(plan["plan_path"], plan["plan_sha256"]))
    request = {"mode": "paired_qualification",
        "runtime_manifest": plan["runtime_manifest"], "runtime_manifest_sha256": plan["runtime_manifest_sha256"],
        "parent_pdb": parent["frozen_parent"]["path"], "parent_sha256": parent["frozen_parent"]["sha256"],
        "parent_registration": parent["path"], "parent_registration_sha256": parent["sha256"],
        "binder_chain": parent["chain_map"]["binder_chain"],
        **request_fields(profile, parent["chain_map"]["target_chains"]),
        **encoding_request_fields(parent.get("encoding_context")),
        "cpu_threads": plan["cpu_threads"], "families": [plan["family"]],
        "center_plan": plan["plan_path"], "center_plan_sha256": plan["plan_sha256"]}
    from .contracts import EXECUTION_METADATA_FIELDS, select_execution
    authority = {"request": request, "python": python, "parent_ref": parent["local_ref"],
            "origin_parent_key": parent["origin_parent_key"], "root_ref": parent["root_ref"],
            "comparison_group_id": plan["comparison_group_id"], "design_keys": plan.get("design_keys", []),
            **({} if profile_is_legacy(profile) and family_stage(plan["family"]) == "A"
               else {"stage": family_stage(plan["family"]), "family": plan["family"],
                     "solver_profile_id": profile["profile_id"]})}
    selected = select_execution(authority, candidate.config_delta)
    contract = getattr(candidate, "intent_contract", None)
    recorded = contract.get("proton_execution") if isinstance(contract, dict) else None
    if isinstance(recorded, dict) and any(key in recorded for key in EXECUTION_METADATA_FIELDS):
        # Reconstruct the complete recorded authority from verified inputs, never from
        # recorded label values. The full equality checks stay exact.
        return {**selected, **{key: authority[key] for key in EXECUTION_METADATA_FIELDS if key in authority}}
    return selected


def bind_candidate(adapter, candidate):
    authority = execution_contract(adapter, candidate)
    return replace(candidate, intent_contract={**candidate.intent_contract, "proton_execution": authority})


def registry_view(adapter, roots=None, *, ledger_state=None, index=None) -> dict:
    """Snapshot projection that never halts planning: integrity failures
    of a registration/plan become typed unavailable entries with reasons; a
    stale plan (other adapter source) is unavailable with ``stale=True`` and a
    retired plan is listed separately, never offered."""
    from types import SimpleNamespace
    root = _registry(adapter.archive.root)
    state = ledger_state if ledger_state is not None else adapter.ledger.read()
    index = index if index is not None else cache.result_index(adapter.archive)
    reserved = reserved_groups(state)
    parents, plans, unavailable, retired = [], [], [], []
    for path in sorted((root / "parents").glob("*.json")) if (root / "parents").is_dir() else []:
        try:
            parent = load_parent(adapter, path.stem, index=index)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            unavailable.append({"kind": "parent_registration", "registration_id": path.stem,
                                "reason": f"{type(exc).__name__}: {exc}"})
            continue
        parent["root_cluster"] = _cluster(roots, parent["root_ref"]) if roots is not None else parent.get("root_cluster")
        parents.append(parent)
    for path in sorted((root / "plans").glob("*.json")) if (root / "plans").is_dir() else []:
        try:
            receipt = retirement(adapter.archive.root, path.stem)
            if receipt is not None:
                retired.append({"center_plan_id": path.stem, "reason": receipt["reason"],
                                "retired_at": receipt["retired_at"]})
                continue
            plan, parent = load_plan(adapter, path.stem, index=index)
            candidate = SimpleNamespace(config_delta={"center_plan_id": path.stem},
                                        parent_result_id=parent["local_ref"]["local_id"])
            contract = execution_contract(adapter, candidate, loaded=(plan, parent))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            unavailable.append({"kind": "center_plan", "center_plan_id": path.stem,
                                "stale": isinstance(exc, PlanStale),
                                "reservation_status": "already_reserved" if path.stem in reserved else "unreserved",
                                "reason": f"{type(exc).__name__}: {exc}"})
            continue
        plans.append({"center_plan_id": path.stem, "parent_ref": parent["local_ref"], "family": plan["family"],
                      "stage": plan.get("stage", "A"), "parent_admission": parent["admission"],
                      "origin_parent_key": parent["origin_parent_key"],
                      "reservation_status": "already_reserved" if path.stem in reserved else "available",
                      "proton_execution": contract})
    return {"parents": parents, "plans": plans, "unavailable": unavailable, "retired": retired}


def supply_summary(archive, roots) -> dict:
    """PH parent/root supply from the archive's own frozen config, ledger and receipts.

    Each value carries ``status`` measured|unknown. Unknown roots never count as
    independent; without a root map the root-dependent values are unknown.
    Read-only: no registration is written here.
    """
    def unknown(reason):
        return {"value": None, "status": "unknown", "reason": reason}
    try:
        view = CampaignView.from_archive(archive)
        if not view.config.get("proton"):
            reason = "pH_lane_not_configured"
            return {k: unknown(reason) for k in ("PH_admissible_parents", "PH_admissible_distinct_roots",
                                                 "pilot_coverage_shortfall", "cost_gpu_h_per_new_eligible_root")}
        entries = campaign_parent_entries(view, roots)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        return {k: unknown(reason) for k in ("PH_admissible_parents", "PH_admissible_distinct_roots",
                                             "pilot_coverage_shortfall", "cost_gpu_h_per_new_eligible_root")}
    return supply_from_entries(entries, roots, view.ledger_state)


def supply_from_entries(entries, roots, ledger_state) -> dict:
    """Same summary from an already computed admission pass (no second scan)."""
    admissible = [e for e in entries if e["status"] == "admissible"]
    known = {e["root_cluster"] for e in admissible if e["root_cluster"] is not None}
    unknown_roots = sum(e["root_cluster"] is None for e in admissible)
    roots_measured = roots is not None and unknown_roots == 0
    by_status = {}
    for e in entries:
        by_status[e["status"]] = by_status.get(e["status"], 0) + 1
    spent = ledger_state.get("spent_gpu_h")
    out = {
        "PH_admissible_parents": {"value": len(admissible), "status": "measured",
            "by_tier": {t: sum(e["tier"] == t for e in admissible) for t in ("PH-P0", "PH-configured", "PH-P1", "PH-P2")},
            "canonical_evaluations_assessed": len(entries), "by_admission_status": by_status},
        "PH_admissible_distinct_roots": ({"value": len(known), "status": "measured"} if roots_measured else
            {"value": len(known), "status": "unknown", "unknown_root_parents": unknown_roots,
             "reason": "root_map_unavailable" if roots is None else "unknown_root_never_independent",
             "interpretation": "known distinct clusters only; a lower bound"}),
        "pilot_coverage_shortfall": {'status':'not_applicable',
            'rule':'No parent-count or root-diversity requirement for campaign execution'},
        # This is a cumulative average over the whole campaign, not the
        # marginal cost of the next root (which would need a root-arrival history).
        "cost_gpu_h_per_new_eligible_root": ({"value": spent / len(known), "status": "measured",
                                              "aggregation": "cumulative_average_not_marginal",
                                              "numerator_spent_worker_gpu_h": spent, "denominator_roots": len(known),
                                              "definition": "cumulative spent worker GPU-h / admissible distinct roots"}
                                             if roots_measured and known and spent is not None else
                                             {"value": None, "status": "unknown",
                                              "aggregation": "cumulative_average_not_marginal",
                                              "reason": "no_admissible_root" if roots_measured else "root_map_unavailable_or_unknown_roots",
                                              "numerator_spent_worker_gpu_h": spent}),
        "ledger_revision": ledger_state.get("revision"),
        "experimental_pH_selectivity": "unmeasured"}
    from ..execution.tranches import shared_goal_budget
    if shared_goal_budget(ledger_state.get("ph_limits")):
        out.pop("pilot_coverage_shortfall")
    return out

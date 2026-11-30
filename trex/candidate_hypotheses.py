"""Exact, archive-scoped hypothesis revisions for admitted execution candidates."""
from __future__ import annotations

from copy import deepcopy

from .identity import RecordRef, archive_uuid, digest
from .schemas import hypothesis_description


def _checked_refs(values) -> list[RecordRef]:
    if not isinstance(values, list):
        raise ValueError("hypothesis_refs must be a list")
    refs = [value if isinstance(value, RecordRef) else RecordRef.from_json(value, "hypothesis_refs")
            for value in values]
    if any(ref.kind != "hypothesis" for ref in refs):
        raise ValueError("hypothesis_refs must refer to hypotheses")
    return refs


def candidate_hypothesis_refs(candidate) -> list[RecordRef]:
    """Read exact admitted source revisions without a logical-ID substitution."""
    if isinstance(candidate, dict):
        if "hypothesis_refs" not in candidate or "hypothesis_ids" in candidate:
            raise ValueError("Candidate requires exact hypothesis_refs")
        return _checked_refs(candidate["hypothesis_refs"])
    from .schemas import ActionCandidate
    if not isinstance(candidate, ActionCandidate):
        raise TypeError("An ActionCandidate record is required")
    return _checked_refs(candidate.hypothesis_refs)


def candidate_hypothesis_ids(candidate, *, archive_id=None) -> list[str]:
    """Project logical IDs from exact refs, scoped to the requested archive."""
    if candidate is None:
        return []
    return list(dict.fromkeys(ref.local_id for ref in candidate_hypothesis_refs(candidate)
                              if archive_id is None or ref.archive_id == archive_id))


def hypothesis_ref(card, *, archive_id: str) -> RecordRef:
    """Bind the exact source card supplied to the compiler, never a latest-ID lookup."""
    from .schemas import HYPOTHESIS_RECORD_TYPES, hypothesis_record_type, to_jsonable

    if isinstance(card, dict):
        hypothesis_record_type(card)
        row = card
    elif type(card) in HYPOTHESIS_RECORD_TYPES:
        row = to_jsonable(card)
    else:
        raise TypeError("A source hypothesis record is required")
    return RecordRef(archive_id=archive_id, kind="hypothesis",
                     local_id=row["hypothesis_id"], row_sha256=digest(row))


def resolve_hypothesis_ref(archive, ref) -> object:
    """Read the exact archived revision, including a superseded same-ID row.

    The archive's read cache avoids repeated file reads. The selected row is
    privately owned; callers cannot mutate an archive snapshot through this API.
    """
    from .schemas import HypothesisCard, to_jsonable

    ref = ref if isinstance(ref, RecordRef) else RecordRef.from_json(ref, "hypothesis_ref")
    if ref.kind != "hypothesis":
        raise ValueError("Expected an exact hypothesis reference")
    if ref.archive_id != archive_uuid(archive.root):
        raise ValueError("Hypothesis reference belongs to a different archive")
    for card in archive.iter_records(HypothesisCard, copy_records=False):
        if card.hypothesis_id == ref.local_id and digest(to_jsonable(card)) == ref.row_sha256:
            return deepcopy(card)
    raise ValueError("Exact hypothesis revision is absent from the source archive")


def hypothesis_revision_index(cards):
    """Index supplied source content once; no latest-ID substitution or archive claim."""
    from .schemas import to_jsonable

    out = {}
    for card in cards:
        row = card if isinstance(card, dict) else to_jsonable(card)
        if isinstance(row.get("hypothesis_id"), str):
            out[(row["hypothesis_id"], digest(row))] = card
    return out


def candidate_source_hypotheses(candidate, by_revision, *, archive_id=None):
    """Select the exact supplied content, enforcing archive origin when known."""
    refs = candidate_hypothesis_refs(candidate)
    return [by_revision[(ref.local_id, ref.row_sha256)] for ref in refs
            if (archive_id is None or ref.archive_id == archive_id)
            and (ref.local_id, ref.row_sha256) in by_revision]



def intent_fields(card) -> dict:
    """The current source card owns description and requested comparisons."""
    out = {key: getattr(card, key) for key in
           ("description", "intent", "comparison_refs", "requested_observations")}
    if getattr(card, "reference_origin", None):
        out["reference_origin"] = card.reference_origin
    return out


def candidate_intent_contracts(candidate, by_revision=None, *, archive_id=None):
    """Read every exact source intent through the minimal planning binding.

    Source-free system contracts retain their typed execution meaning.
    Callers own unavailable/deferral feedback; missing sources never become an
    empty semantic contract. The supplied revision index is built once in their
    existing archive/snapshot pass, rather than read per candidate here.
    """
    from .schemas import hypothesis_record_type, to_jsonable

    contract = (candidate.get("intent_contract") if isinstance(candidate, dict)
                else candidate.intent_contract)
    if (not isinstance(contract, dict)
            or not all(key in contract for key in ("snapshot_id", "execution_parent_ref"))):
        return [deepcopy(contract)]
    refs = candidate_hypothesis_refs(candidate)
    if not refs or archive_id is None:
        raise ValueError("Exact source intent unavailable: source references or archive origin missing")
    index = by_revision if by_revision is not None else {}
    contexts, seen = [], set()
    for ref in refs:
        identity = (ref.archive_id, ref.kind, ref.local_id, ref.row_sha256)
        if identity in seen:
            continue
        seen.add(identity)
        if ref.archive_id != archive_id:
            raise ValueError("Exact source intent unavailable: source belongs to a different archive")
        source = index.get((ref.local_id, ref.row_sha256))
        if source is None:
            raise ValueError("Exact source intent unavailable: hypothesis revision missing")
        try:
            row = source if isinstance(source, dict) else to_jsonable(source)
            if not isinstance(row, dict):
                raise ValueError("source is not a hypothesis record")
            source_type = hypothesis_record_type(row)
            if hypothesis_ref(source, archive_id=archive_id) != ref:
                raise ValueError("hypothesis revision differs from its exact source reference")
            source_card = source_type(**row) if isinstance(source, dict) else source
            semantic = intent_fields(source_card)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Exact source intent unavailable: {exc}") from exc
        contexts.append({**deepcopy(semantic), **deepcopy(contract)})
    return contexts


def complete_hypothesis_sources(cards, candidates, archive):
    """Add referenced source revisions without changing the supplied-ID authority.

    Supplemental exact revisions precede the supplied cards. This read view
    does not replace the caller's current action authority.
    """
    from .schemas import HypothesisCard, to_jsonable

    provided = list(cards)
    by_revision = hypothesis_revision_index(provided)
    pending = []
    for candidate in candidates:
        pending.extend(ref for ref in candidate_hypothesis_refs(candidate) or []
                       if (ref.local_id, ref.row_sha256) not in by_revision)
    if not pending:
        return provided
    origin = archive_uuid(archive.root)
    missing = {(ref.local_id, ref.row_sha256) for ref in pending if ref.archive_id == origin}
    if not missing:
        return provided
    extra = []
    needed_ids = {key[0] for key in missing}
    for card in archive.iter_records(HypothesisCard, copy_records=False):
        if card.hypothesis_id not in needed_ids:
            continue
        key = (card.hypothesis_id, digest(to_jsonable(card)))
        if key in missing:
            extra.append(deepcopy(card))
            missing.remove(key)
    return extra + provided


def candidate_purpose(candidate, by_revision=None, *, archive_id=None):
    """Present an existing source or typed execution facts without storing prose twice."""

    if isinstance(candidate, dict):
        value = candidate.get
    else:
        value = lambda key, default=None: getattr(candidate, key, default)
    family = value("method_family", "unknown method")
    parent = value("parent_result_id")
    config = value("config_delta") or {}
    if config.get("evaluator_canary_id") is not None:
        return (f"Evaluator canary {config['evaluator_canary_id']}; accounting only, "
                "no strict or SU credit.")
    if config.get("observation_id") and config.get("kind") and config.get("protocol_id"):
        return (f"Advisory {config['kind']} observation ({config['protocol_id']}); "
                "no canonical strict or SU credit.")
    role = value("refilter_role")
    if family == "structure_refilter" and role == "canonical_score_conversion":
        return f"Canonical AF2 evaluation for result {parent}."
    sources = candidate_source_hypotheses(candidate, by_revision or {}, archive_id=archive_id)
    prose = []
    for card in sources:
        if isinstance(card, dict):
            text = card.get("description")
        else:
            text = hypothesis_description(card)
        if text and text not in prose:
            prose.append(text)
    refs = candidate_hypothesis_refs(candidate) or []
    if prose:
        if len(sources) != len(refs):
            prose.append("Some exact source hypothesis revisions are unavailable.")
        return "\n\n".join(prose)
    if family == "structure_refilter" and role == "parent_model_refold":
        return f"Advisory structure refold for result {parent}; no canonical strict or SU credit."
    facts = f"Run {family}" + (f" on result {parent}" if parent else "") + "."
    return facts + (" Exact source hypothesis revision is unavailable." if refs else "")


def observation_input_refs(candidates, state):
    """Read admitted observation inputs once; a missing/mismatched record stays unknown."""
    from .observations.dispatch import payload
    from .observations.ledger import records

    admitted = records(state)
    out = {}
    for candidate in candidates:
        value = candidate.get if isinstance(candidate, dict) else lambda key, default=None: getattr(candidate, key, default)
        config = value("config_delta") or {}
        oid = config.get("observation_id")
        if not oid:
            continue
        out[oid] = None
        record = admitted.get(oid)
        if (record is None or record.get("observation_id") != oid
                or record.get("execution_family") != value("method_family")):
            continue
        try:
            if payload(record, config.get("attempt")) != config:
                continue
            ref = RecordRef.from_json(record["input_ref"])
        except (KeyError, TypeError, ValueError):
            continue
        if state.get("archive_id") and ref.archive_id != state["archive_id"]:
            continue
        out[oid] = ref
    return out


def load_observation_input_refs(archive, candidates, *, read_only=False):
    """Use the existing read-only ledger view only when new advisory inputs are needed."""
    candidates = list(candidates)
    needed = observation_input_refs(candidates, {})
    from os import PathLike
    from pathlib import Path
    root = Path(archive if isinstance(archive, (str, PathLike)) else archive.root)
    if not needed or not (root / "sequence_tranches.json").is_file():
        return needed
    from .execution.tranches import TrancheLedger
    ledger = TrancheLedger(root)
    # Writers replace committed ledgers atomically. Exports must not open a lock
    # file for writing; live contexts retain the existing locked cached view.
    state = ledger._read() if read_only else ledger._read_view()
    return observation_input_refs(candidates, state)


def candidate_evidence_refs(candidate, by_revision=None, *, archive_id=None, observation_inputs=None):
    """Use exact source evidence and admitted observation inputs without copies."""
    if isinstance(candidate, dict):
        value = candidate.get
    else:
        value = lambda key, default=None: getattr(candidate, key, default)
    config = value("config_delta") or {}
    if config.get("observation_id"):
        ref = (observation_inputs or {}).get(config["observation_id"])
        return [ref.key] if isinstance(ref, RecordRef) else []
    parent = value("parent_result_id")
    if value("refilter_role") == "canonical_score_conversion":
        if config.get("source_ref") is not None:
            ref = RecordRef.from_json(config["source_ref"])
            if archive_id is not None and ref.archive_id != archive_id:
                return []
            return [ref.key]
        return [parent] if parent else []
    if value("method_family") == "esmfold2_full" and parent:
        return [parent]
    refs = candidate_hypothesis_refs(candidate) or []
    if refs:
        sources = candidate_source_hypotheses(candidate, by_revision or {}, archive_id=archive_id)
        evidence = []
        for card in sources:
            values = card.get("evidence_refs") if isinstance(card, dict) else card.evidence_refs
            for ref in values or []:
                if ref not in evidence:
                    evidence.append(ref)
        return evidence
    return [parent] if parent else []

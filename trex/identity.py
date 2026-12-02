"""Immutable origin references and exact computational input identities.

Reading a historical archive never invents its UUID. Register an immutable copy
explicitly, or pass the origin manifest preserved when cloning/resuming it.
Paths are locators only. Approximate structure matching belongs to diversity,
not this module.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def require_digest(value: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Expected a lowercase SHA256 digest")
    return value


def _require_archive_uuid(value: Any) -> str:
    """Malformed JSON identities fail through the existing validation boundary."""
    if not isinstance(value, str):
        raise ValueError("Invalid archive UUID: expected a canonical UUID string")
    try:
        canonical = str(uuid.UUID(value))
    except ValueError as exc:
        raise ValueError("Invalid archive UUID: expected a canonical UUID string") from exc
    if canonical != value:
        raise ValueError("Invalid archive UUID: expected a canonical UUID string")
    return value


class StorageWriteError(OSError):
    """A durable archive, ledger or frozen-input write failed; a retry may succeed.

    A storage failure is not a worker outcome, so settlement waits
    for the retry instead of recording a failure or sealing a partial batch."""


def transient_failure(exc: BaseException) -> bool:
    """True for an error that retrying the same input can clear (a storage hiccup such as
    ESTALE/EIO, a probe or subprocess timeout); a missing or unreadable input is not one.

    This is the single classification; ``validation`` re-exports it and
    ``storage_write`` applies it. Defined here so this stdlib-only module imports nothing."""
    if isinstance(exc, subprocess.TimeoutExpired):
        return True
    return isinstance(exc, OSError) and not isinstance(
        exc, (FileNotFoundError, NotADirectoryError, IsADirectoryError, PermissionError))


@contextmanager
def storage_write(what: str) -> Iterator[None]:
    """A transient OSError (``transient_failure``) is a retryable StorageWriteError.

    Any other OSError propagates unchanged, so a missing path keeps
    its caller's meaning and a permission error stays a failure, never an endless retry."""
    try:
        yield
    except StorageWriteError:
        raise
    except OSError as exc:
        if not transient_failure(exc):
            raise
        raise StorageWriteError(f"{what}: {type(exc).__name__}: {exc}") from exc


@contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def atomic_json(path: Path, value: Any) -> None:
    """Durable replace while caller holds the owning transaction lock."""
    data = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def archive_uuid(root: Path, *, create: bool = False) -> str:
    """Create only at an explicit writer boundary; clones keep this file."""
    path = Path(root) / "archive_identity.json"
    if not path.exists() and not create:
        raise ValueError(f"Archive origin is not registered: {path}")
    if create:
        with exclusive_lock(path.with_suffix(".lock")):
            if not path.exists():
                atomic_json(path, {"schema": "trex.archive-identity.v1", "archive_id": str(uuid.uuid4())})
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or data.get("schema") != "trex.archive-identity.v1":
        raise ValueError("Unknown archive identity schema")
    return _require_archive_uuid(data.get("archive_id"))


class ContextIntegrityError(ValueError):
    """A bound context or evidence snapshot failed its archive/hash binding.

    Never a model-recoverable lookup refusal: the role call ends on every profile.
    """


class SnapshotReadError(OSError):
    """A storage error (not a missing file) while reading a bound evidence snapshot.

    Says nothing about the snapshot's content: the role call ends, never as a model-visible
    lookup refusal, and the controller retries the planning tick like any other tick error.
    """


class ResumeConfigurationChanged(ValueError):
    """Startup failure: a resumed archive froze another configuration; restarting cannot fix it."""


@dataclass(frozen=True)
class RecordRef:
    archive_id: str
    kind: str
    local_id: str
    row_sha256: str

    def __post_init__(self):
        _require_archive_uuid(self.archive_id)
        if not isinstance(self.kind, str) or self.kind not in {"result", "candidate", "launch", "hypothesis", "evidence", "receipt"}:
            raise ValueError("Unknown reference kind")
        if not isinstance(self.local_id, str) or not self.local_id or len(self.local_id) > 512:
            raise ValueError("Invalid local record ID")
        require_digest(self.row_sha256)

    @classmethod
    def from_json(cls, value: Any, field: str = "Typed record ref") -> "RecordRef":
        """Untrusted JSON (model output, lookup requests): an exact typed ref or ValueError.

        The error names ``field`` and what is wrong (type, missing or unexpected
        members), never Python's call text, so a model can correct its next output."""
        fields = ("archive_id", "kind", "local_id", "row_sha256")
        if not isinstance(value, dict):
            raise ValueError(f"{field} must be a typed ref object with {', '.join(fields)} copied exactly "
                             f"from task_context, not a {type(value).__name__}")
        missing, extra = [k for k in fields if k not in value], sorted(set(value) - set(fields))
        if missing or extra:
            raise ValueError(f"{field} must have exactly {', '.join(fields)}"
                             + (f"; missing {missing}" if missing else "") + (f"; unexpected {extra}" if extra else ""))
        try:
            return cls(**value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field}: {exc}") from None

    @property
    def key(self) -> str:
        # JSON encoding avoids ambiguous separators in user/native IDs.
        return json.dumps([self.archive_id, self.kind, self.local_id], separators=(",", ":"))

    def to_dict(self) -> dict:
        return {"archive_id": self.archive_id, "kind": self.kind,
                "local_id": self.local_id, "row_sha256": self.row_sha256}


def validated_snapshot_id(entries: list[tuple[RecordRef, dict]], *, _owned_rows=None) -> str:
    """Verify every row revision and unique record key before computing the snapshot ID."""
    revisions = {}
    for ref, row in entries:
        if digest(row) != ref.row_sha256:
            raise ContextIntegrityError("Record hash does not match reference")
        key = ref.key
        if key in revisions:
            raise ContextIntegrityError("Duplicate namespaced record in snapshot")
        revisions[key] = ref.row_sha256
        if _owned_rows is not None:
            _owned_rows[key] = (ref, json.loads(json.dumps(row, allow_nan=False)))
    return digest(sorted(revisions.items()))


class EvidenceSnapshot:
    """Own verified row copies for subsequent exact-reference lookups."""
    def __init__(self, entries: list[tuple[RecordRef, dict]]):
        self._rows = {}
        self.snapshot_id = validated_snapshot_id(entries, _owned_rows=self._rows)

    def resolve(self, ref: RecordRef) -> dict:
        saved = self._rows.get(ref.key)
        if saved is None or saved[0] != ref:
            raise ValueError("Reference absent from snapshot or revision mismatch")
        return json.loads(json.dumps(saved[1]))


def reported_binder_sequence(record: Any) -> str | None:
    """Read the native-reported binder string; this does not verify a structure."""
    value = (getattr(record, "bins", None) or {}).get("binder_sequence")
    return value if isinstance(value, str) and value else None


def canonical_sequence(sequence: str) -> str:
    if not isinstance(sequence, str):
        raise ValueError("Sequence must be a string")
    value = sequence.strip().upper()
    if not value or any(aa not in "ACDEFGHIKLMNPQRSTVWY" for aa in value):
        raise ValueError("Expected a nonempty canonical 20-amino-acid sequence")
    return value


def molecule_key(sequence: str) -> str:
    return digest({"canonical_sequence": canonical_sequence(sequence)})


def pose_identity(path: Path, *, target_chains: tuple[str, ...], binder_chain: str) -> dict:
    """Exact parsed atom/residue identity, invariant to file/atom line ordering.

    Coordinates use the precision present in the source; no rounding, fitting,
    tolerance, or rigid-transform normalization. Missing target/binder, extra
    polymer chains, multiple models or ambiguous atoms are rejected.
    """
    from Bio.PDB import PDBParser, MMCIFParser
    from Bio.SeqUtils import seq1
    if not target_chains or binder_chain in target_chains or len(set(target_chains)) != len(target_chains):
        raise ValueError("Ambiguous target/binder chain assignment")
    parser = MMCIFParser(QUIET=True) if Path(path).suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    structure = parser.get_structure("input", str(path))
    models = list(structure)
    if len(models) != 1:
        raise ValueError("Expected exactly one structure model")
    model = models[0]
    assigned = set(target_chains) | {binder_chain}
    polymer_chains = {c.id for c in model if any(r.id[0] == " " for r in c)}
    if assigned != polymer_chains:
        raise ValueError("Structure polymer chains do not exactly match assignment")
    atoms, maps, sequences = [], [], {}
    for chain_id in (*target_chains, binder_chain):
        sequence = []
        residues = sorted((r for r in model[chain_id] if r.id[0] == " "), key=lambda r: (r.id[1], r.id[2]))
        for residue in residues:
            aa = seq1(residue.resname, undef_code="X")
            if aa not in "ACDEFGHIKLMNPQRSTVWY" or residue.is_disordered() or "CA" not in residue:
                raise ValueError("Noncanonical, ambiguous or CA-incomplete polymer residue")
            sequence.append(aa)
            residue_id = [chain_id, int(residue.id[1]), residue.id[2].strip(), aa]
            maps.append(residue_id)
            for atom in sorted(residue, key=lambda a: a.name):
                coords = [float(x) for x in atom.coord]
                if atom.is_disordered() or not all(math.isfinite(x) for x in coords):
                    raise ValueError("Ambiguous or nonfinite atom")
                atoms.append([*residue_id, atom.name, atom.element, *coords])
        sequences[chain_id] = canonical_sequence("".join(sequence))
    return {"pose_sha256": digest(atoms), "atom_map_sha256": digest([a[:6] for a in atoms]),
            "residue_map_sha256": digest(maps), "chain_sequences": sequences,
            "molecule_key": molecule_key(sequences[binder_chain])}


EVALUATION_TARGET_FIELDS = ("sequence_sha256", "structure_sha256", "mapping_sha256", "scope")


def evaluation_target(profile: dict) -> dict:
    """The target component of every evaluation and observation key.

    One definition for canonical L, alternate-pose, mouse and R
    observations: the whole frozen target profile as configured. It carries the
    target sequence/structure/mapping/scope digests plus the chain set and residue
    mapping they were frozen with; a narrower subset could equate two profiles that
    differ in a field the evaluation depends on. Completed canonical L keys in
    existing ledgers were computed with exactly this value, so they stay verifiable.
    """
    if not isinstance(profile, dict) or set(EVALUATION_TARGET_FIELDS) - profile.keys():
        raise ValueError("Incomplete evaluation identity")
    return dict(profile)


def af2_evaluation_key(*, molecule: str, target_profile: dict, input_pose_sha256: str, audit: dict,
                       reference_pose_sha256: str, evaluator: dict, seed: int,
                       evaluation_policy_sha256: str | None = None) -> str:
    """Exact key of one AF2 evaluation from its verified metric audit (the only AF2 rule).

    Used by canonical L admission/settlement, completed-binding verification and
    every AF2 observation (alternate pose, mouse), so equal evaluations have equal keys.
    """
    if evaluation_policy_sha256 is not None:
        evaluator = {**evaluator, 'evaluation_policy_sha256': require_digest(evaluation_policy_sha256)}
    return evaluation_key(
        molecule=molecule, target=target_profile,
        prepared_input={"pose_sha256": input_pose_sha256, "features_sha256": audit["prepared_features_sha256"],
                        "msa_sha256": audit["prepared_msa_sha256"], "template_sha256": audit["prepared_template_sha256"]},
        metric_reference={"pose_sha256": reference_pose_sha256, "atom_map_sha256": audit["reference_atom_map_sha256"]},
        evaluator=evaluator, seed=seed)


def evaluation_key(*, molecule: str, target: dict, prepared_input: dict,
                   metric_reference: dict, evaluator: dict, seed: int) -> str:
    """Final identity requires actual preparation, not only a requested recipe.

    Before preparation the scheduler uses a separately named request key. It
    must not promote that key to an exact observed evaluation identity. The
    target component is :func:`evaluation_target` (the whole frozen profile).
    """
    require_digest(molecule)
    target = evaluation_target(target)
    required = [(target, set(EVALUATION_TARGET_FIELDS)),
                (prepared_input, {"pose_sha256", "features_sha256", "msa_sha256", "template_sha256"}),
                (metric_reference, {"pose_sha256", "atom_map_sha256"}),
                (evaluator, {"revision_sha256", "weights_sha256", "settings_sha256"})]
    for value, fields in required:
        if not isinstance(value, dict) or fields - value.keys():
            raise ValueError("Incomplete evaluation identity")
        for name in fields:
            if name.endswith("sha256"):
                require_digest(value[name])
            elif not isinstance(value[name], str) or not value[name]:
                raise ValueError("Missing evaluation scope")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Invalid evaluator seed")
    return digest({"schema": "trex.evaluation-identity.v1", "molecule": molecule,
                   "target": target, "prepared_input": prepared_input,
                   "metric_reference": metric_reference, "evaluator": evaluator, "seed": seed})

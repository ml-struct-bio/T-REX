"""Shared immutable input/output contracts for optional scientific methods."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import uuid
from pathlib import Path

# Compatibility exports for integrations that import these names from here; families are plugin-owned.
from .catalog import definition_for, import_plugin, LEGACY_PROVIDERS
FAMILIES = tuple(LEGACY_PROVIDERS)
_LEGACY_CONSTANTS = {
    "ESM_REVISION": "esmfold2", "HERO_CRITICS": "esmfold2",
    "INVERSION_MODELS": "esmfold2", "SCALING_CRITICS": "esmfold2",
    "FOLD_PROTOCOL": "esmfold2", "GUIDEFLIP_REVISION": "guideflip",
    "PROTENIX_REVISION": "protenix", "PROTENIX_PROTOCOL": "protenix",
}
def __getattr__(name):
    if name not in _LEGACY_CONSTANTS:
        raise AttributeError(name)
    return getattr(import_plugin("trex_" + _LEGACY_CONSTANTS[name] + ".constants"), name)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    """Publish only complete JSON. Never use a partially written completion marker.

    The temporary file is unique to this writer, so two processes publishing the
    same output never write into, or rename away, each other's temporary file.
    """
    path = Path(path)
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(text)
        temp.replace(path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    path.relative_to(root)
    return path


MMCIF_B_FACTOR = "_atom_site.B_iso_or_equiv"


def _mmcif_source(path):
    """The mmCIF input handed to Biopython's structure builder.

    ``_atom_site.B_iso_or_equiv`` is an optional mmCIF item. PXDesign writes the
    AF2-selected structure of an AF2-IG-passing design (``chosen_struct_type=af2``,
    ``passing-AF2-IG-*/rank_N.cif``) without it, and Biopython's mmCIF builder then
    raises ``KeyError``, which would reject exactly the designs PXDesign's own filter
    passed. Such a file is read with Biopython's own convention for a
    missing PDB B factor (0.0). Every other atom_site item, including coordinates and
    occupancy, is still required and read unchanged; the B column is not a metric.
    """
    with Path(path).open(errors="replace") as handle:
        if MMCIF_B_FACTOR in handle.read():
            return str(path)
    import io
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from Bio.PDB.mmcifio import MMCIFIO
    mmcif = MMCIF2Dict(str(path))
    if "_atom_site.id" not in mmcif:
        return str(path)  # not an atom_site table: let the parser report it
    mmcif[MMCIF_B_FACTOR] = ["0.0"] * len(mmcif["_atom_site.id"])
    writer = MMCIFIO()
    writer.set_dict(mmcif)
    buffer = io.StringIO()
    writer.save(buffer)
    buffer.seek(0)
    return buffer


def read_protein(path):
    from Bio.PDB import PDBParser, MMCIFParser
    if Path(path).suffix.lower() in {".cif", ".mmcif"}:
        structure = MMCIFParser(QUIET=True).get_structure("complex", _mmcif_source(path))
    else:
        structure = PDBParser(QUIET=True).get_structure("complex", str(path))
    models = list(structure)
    if len(models) != 1:
        raise ValueError("Exactly one structure model is required")
    return models[0]


def residues(chain):
    from Bio.SeqUtils import seq1
    result = []
    for residue in chain:
        if residue.id[0] != " ":
            continue
        aa = seq1(residue.resname, undef_code="X")
        if aa == "X" or "CA" not in residue:
            raise ValueError("Unknown residue or missing CA in protein input")
        result.append((residue, aa))
    return result


def sequence(chain):
    return "".join(aa for _, aa in residues(chain))


def target_identity(path, chain):
    chain_ids = chain.split(",") if isinstance(chain, str) else list(chain)
    if not chain_ids or len(set(chain_ids)) != len(chain_ids):
        raise ValueError("Target chains must be nonempty and unique")
    if len(chain_ids) > 1:
        entries = [target_identity(path, name) for name in chain_ids]
        return {"chain": ",".join(chain_ids), "chains": entries,
                "sequence": "|".join(entry["sequence"] for entry in entries),
                "sha256": sha256(path)}
    chain = chain_ids[0]
    model = read_protein(path)
    rows = residues(model[chain])
    if not rows or any(r.id[2].strip() for r, _ in rows):
        raise ValueError("Empty target or insertion-code numbering requires an explicit mapping")
    return {"chain": chain, "sequence": "".join(aa for _, aa in rows),
            "residue_numbers": [r.id[1] for r, _ in rows], "sha256": sha256(path)}


def translate_hotspots(tokens, target):
    """Author chain/number -> checked one-based sequence position; never fixed offsets."""
    result = []
    for token in tokens:
        match = re.fullmatch(r"([A-Za-z0-9])([1-9][0-9]*)", token)
        entries = target.get("chains", [target])
        by_chain = {entry["chain"]: entry for entry in entries}
        if not match or match[1] not in by_chain:
            raise ValueError(f"Unmapped author-chain hotspot: {token}")
        entry = by_chain[match[1]]
        offset = sum(len(e["sequence"]) for e in entries[:entries.index(entry)])
        try:
            index = entry["residue_numbers"].index(int(match[2]))
        except ValueError as exc:
            raise ValueError(f"Hotspot absent from input: {token}") from exc
        result.append(f'{entry["sequence"][index]}{offset + index + 1}')
    if len(result) != len(set(result)):
        raise ValueError("Duplicate hotspot")
    return result


def complex_identity(path, target_sequence, binder_sequence=None):
    model = read_protein(path)
    chains = {c.id: sequence(c) for c in model if residues(c)}
    sequences = target_sequence.split("|")
    if not all(sequences) or len(chains) != len(sequences) + 1:
        raise ValueError("Output must preserve every physical target chain and one binder")
    remaining, targets = dict(chains), []
    for seq in sequences:
        matching = [c for c, observed in remaining.items() if observed == seq]
        if not matching:
            raise ValueError("Output full target sequence or copy count differs")
        name = matching[0]
        targets.append(name)
        remaining.pop(name)
    binder_chain = next(iter(remaining))
    if remaining[binder_chain] in sequences:
        raise ValueError("Binder is indistinguishable from a target copy")
    if binder_sequence is not None and chains[binder_chain] != binder_sequence:
        raise ValueError("Decoded binder sequence differs from structure")
    result = {"target_chain": ",".join(targets), "binder_chain": binder_chain,
              "binder_sequence": chains[binder_chain]}
    if len(targets) > 1:
        result["target_chains"] = targets
    return result


def canonical_pdb(cif, out, target, binder_sequence):
    """Preserve coordinates; normalize only chain IDs and the checked residue map."""
    from Bio.PDB import PDBIO, Structure, Model, Chain
    identity = complex_identity(cif, target["sequence"], binder_sequence)
    original = read_protein(cif)
    structure = Structure.Structure("canonical")
    model = Model.Model(0)
    structure.add(model)
    entries = target.get("chains", [target])
    names = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if len(entries) >= len(names):
        raise ValueError("Too many chains for canonical PDB output")
    specifications = [(source, names[i], entry["residue_numbers"])
        for i, (source, entry) in enumerate(zip(identity["target_chain"].split(","), entries))]
    specifications.append((identity["binder_chain"], names[len(entries)], range(1, len(binder_sequence) + 1)))
    for source, name, numbers in specifications:
        chain = Chain.Chain(name)
        model.add(chain)
        rows = residues(original[source])
        for (residue, _), number in zip(rows, numbers):
            # Bio.PDB copy detaches the parent before copying child atoms.
            # deepcopy(residue) also copies the entire parent structure per residue.
            new = residue.copy()
            new.id = (" ", number, " ")
            chain.add(new)
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(out))
    complex_identity(out, target["sequence"], binder_sequence)


def validate_critics(rows, sequences):
    constants = import_plugin("trex_esmfold2.constants")
    HERO_CRITICS, SCALING_CRITICS = constants.HERO_CRITICS, constants.SCALING_CRITICS
    expected = set(HERO_CRITICS + SCALING_CRITICS)
    for batch, sequence_value in enumerate(sequences):
        matching = [r for r in rows if r["batch_idx"] == batch]
        names = [r["critic_name"] for r in matching]
        if len(names) != len(expected) or set(names) != expected:
            raise ValueError(f"Incomplete/duplicate full critic ensemble for batch {batch}")
        for row in matching:
            if row["designed_sequence"] != sequence_value:
                raise ValueError("Critics evaluated different binder sequences")
            scaling = row["critic_name"] in SCALING_CRITICS
            if bool(row["is_scaling_critic"]) != scaling:
                raise ValueError("Critic class differs from official ensemble")
            if not scaling and row.get("complex") is None:
                raise ValueError("Hero critic has no complex")
    if len(rows) != len(sequences) * len(expected):
        raise ValueError("Unexpected critic batch")


def runtime_config(family, *, definition=None):
    path = os.environ.get("TREX_METHODS_RUNTIME", "")
    if not path:
        raise ValueError("TREX_METHODS_RUNTIME must name an operator-owned runtime JSON")
    config = json.loads(Path(path).read_text())
    runtime = config["methods"][family]
    repo = Path(runtime["repo"]).resolve()
    expected = (definition or definition_for(family)).spec["source_revision"]
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != expected:
        raise ValueError(f"{family}: expected source {expected}, got {revision}")
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True)
    if dirty:
        raise ValueError(f"{family}: modified upstream tracked files")
    python = Path(runtime["python"]).absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError(f"{family}: missing executable Python")
    return {**runtime, "repo": str(repo), "python": str(python), "revision": revision}


def guideflip_validators(runtime):
    """Compatibility API; the implementation lives with the plugin."""
    return import_plugin("trex_guideflip.adapter").guideflip_validators(runtime)

def resource_environment(runtime, family, *, definition=None):
    return (definition or definition_for(family)).resources(runtime)

#: SHA256 of asset files read in this process, keyed by their stat identity.
_ASSET_SHA256: dict = {}


def asset_identity(path):
    """Stat identity of an asset file: resolved path, size, mtime_ns, ctime_ns, inode, device."""
    file = Path(path)
    stat = file.stat()
    return [str(file.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, stat.st_dev]


def _verified_identity(path, expected):
    """The stat identity under which ``path`` has SHA256 ``expected``.

    A process reads each asset in full the first time it checks it, and again
    whenever its stat identity changed; an unchanged identity reuses that process's
    own hash. Every new process (prepare, qualification, each controller start)
    therefore still hashes the bytes; within a process a change is detected unless it
    leaves all six identity fields unchanged (ctime cannot be reset by utime).
    """
    identity = asset_identity(path)
    key = tuple(identity)
    if key not in _ASSET_SHA256:
        _ASSET_SHA256[key] = sha256(path)
    if _ASSET_SHA256[key] != expected:
        raise ValueError(f"Asset hash mismatch: {path}")
    return identity


def verified_asset_identities(runtime):
    """Path -> stat identity of every declared asset, each verified against its SHA256."""
    return {path: _verified_identity(path, expected) for path, expected in runtime.get("assets", {}).items()}


def verify_assets(runtime, family, *, definition=None, verified=None):
    """Hash all declared files; offline model refs must match the frozen snapshots.

    ``verified`` is the path -> stat identity record of a launch that verified these
    assets (``verified_asset_identities``). A file whose identity still equals that
    record is not read again; any other file is hashed in full.
    """
    assets = runtime.get("assets", {})
    if not assets:
        raise ValueError("An asset path -> SHA256 manifest is required")
    for path, expected in assets.items():
        if not re.fullmatch("[0-9a-f]{64}", expected):
            raise ValueError(f"Asset hash mismatch: {path}")
        if verified and verified.get(path) == asset_identity(path):
            continue
        _verified_identity(path, expected)
    definition = definition or definition_for(family)
    definition.validate_assets(runtime)
    return digest({"revision": runtime["revision"], "assets": assets,
                   "models": runtime.get("models", {}), "protocol": definition.protocol(runtime)})

def finite_metrics(metrics):
    if not metrics or any(isinstance(v, bool) or not isinstance(v, (int, float))
                          or not math.isfinite(v) for v in metrics.values()):
        raise ValueError("Missing or non-finite scientific metrics")
    return metrics

def integration_hash():
    source = Path(__file__).parent
    paths = list(source.glob("*.py"))
    trex = source.parent
    paths.extend(trex / name for name in (
        "backend_extensions.py", "backend_contracts.py", "backend_manifest.py",
        "design_contracts.py", "challenge_objectives.py", "output_identity.py",
        "execution/result_processing.py", "success_criteria.py"))
    return digest({str(p.relative_to(trex)): sha256(p) for p in sorted(paths)})

def environment_hash(runtime):
    """Pin installed distributions independently of cwd/PYTHONPATH source metadata.

    Source trees are pinned separately; editable checkouts can otherwise appear twice
    in importlib.metadata when the worker changes into the backend directory.
    """
    code = (
        "import importlib.metadata as m,json,sys; "
        "print(json.dumps(dict(python=sys.version,packages=sorted("
        "(d.metadata.get('Name',''),d.version) for d in m.distributions())),sort_keys=True))"
    )
    result = subprocess.run([runtime["python"], "-I", "-c", code], capture_output=True,
                            text=True, check=True, timeout=60)
    return digest(json.loads(result.stdout))

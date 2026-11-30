"""Fixtures and helpers that ``test_output_identity.py`` shares with other test modules."""

import hashlib
import json
from trex.schemas import ResultRecord


def _pdb(path, chains):
    lines = []
    serial = 0
    for chain, residues in chains.items():
        for i, residue in enumerate(residues, 1):
            serial += 1
            lines.append(
                f"ATOM  {serial:5d}  CA  {residue} {chain}{i:4d}    "
                f"{float(i):8.3f}{0.:8.3f}{0.:8.3f}  1.00 90.00           C"
            )
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


def _record(path, rid="r1", family="complexa_beam"):
    return ResultRecord(
        result_id=rid,
        parent_ids=[],
        target_id="test",
        method_family=family,
        
        metrics={"pLDDT": 95.0, "iPAE": 0.1, "binder_scRMSD": 0.5},
        
        
        gpu_h=0.25,
        exit_status="ok",
        bins={"target_chains": "B"}, artifacts={"pdb_path": str(path)},
    )


def _provenance(archive, target, config):
    from trex.identity import archive_uuid
    archive_uuid(archive.root, create=True)
    path = archive.root / "run_provenance.json"
    path.write_text(
        json.dumps(
            {
                "target": {
                    "pdb_path": str(target),
                    "pdb_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                    "config_path": str(config),
                    "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                }
            }
        )
    )

"""Native asset hashing, concurrent JSON publishing and the Complexa rewards-CSV parser."""
import hashlib
import json
import threading
from pathlib import Path

import pytest

from trex.methods import contracts, worker


class _Definition:
    def validate_assets(self, runtime):
        return None

    def protocol(self, runtime):
        return {}


def _runtime(tmp_path):
    assets = {}
    for name in ("checkpoint.bin", "ccd.pkl"):
        path = tmp_path / name
        path.write_bytes(name.encode() * 1000)
        assets[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"revision": "pinned", "assets": assets}


def test_assets_are_read_once_per_process_and_the_worker_compares_the_launch_record(monkeypatch, tmp_path):
    monkeypatch.setattr(contracts, "_ASSET_SHA256", {})
    reads = []
    real = contracts.sha256
    monkeypatch.setattr(contracts, "sha256", lambda path: reads.append(str(path)) or real(path))
    runtime, definition = _runtime(tmp_path), _Definition()

    # Controller process: start-up preflight reads every asset once ...
    digest = contracts.verify_assets(runtime, "fixture", definition=definition)
    assert sorted(reads) == sorted(runtime["assets"])
    # ... and each launch (check_runtime + launch record) only compares stat identities.
    assert contracts.verify_assets(runtime, "fixture", definition=definition) == digest
    record = json.loads(json.dumps(contracts.verified_asset_identities(runtime)))  # as in launch.json
    assert len(reads) == 2 and set(record) == set(runtime["assets"])

    # Worker process: nothing cached; an unchanged identity equals the launch record.
    monkeypatch.setattr(contracts, "_ASSET_SHA256", {})
    assert contracts.verify_assets(runtime, "fixture", definition=definition, verified=record) == digest
    assert len(reads) == 2
    # Without a record (prepare, qualification, older launch records) the bytes are hashed.
    assert contracts.verify_assets(runtime, "fixture", definition=definition) == digest
    assert len(reads) == 4

    # A changed asset is read again and rejected, in the controller and in the worker.
    changed = next(iter(runtime["assets"]))
    Path(changed).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Asset hash mismatch"):
        contracts.verify_assets(runtime, "fixture", definition=definition)
    monkeypatch.setattr(contracts, "_ASSET_SHA256", {})
    with pytest.raises(ValueError, match="Asset hash mismatch"):
        contracts.verify_assets(runtime, "fixture", definition=definition, verified=record)
    assert reads[-1] == changed


THREE = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS", "I": "ILE",
         "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER",
         "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR"}


def _pdb(chains):
    lines, serial = [], 1
    for chain, sequence, x0 in chains:
        for i, aa in enumerate(sequence, start=1):
            for j, atom in enumerate(("N", "CA", "C", "O")):
                lines.append("ATOM  %5d  %-3s %3s %s%4d    %8.3f%8.3f%8.3f  1.00 50.00           %s"
                             % (serial, atom, THREE[aa], chain, i, x0 + i * 3.8, j * 1.2, (i % 7) * 0.5, atom[0]))
                serial += 1
        lines.append("TER")
    return "\n".join(lines + ["END"]) + "\n"


def test_concurrent_json_writers_use_their_own_temporary_files(monkeypatch, tmp_path):
    """The worker and the controller's parse publish the same file: neither loses its rename."""
    target = tmp_path / "assessment_0.json"
    real_replace = Path.replace
    interleaved = []

    def replace(self, other):
        if not interleaved:  # the other process writes and renames between our write and rename
            interleaved.append(self)
            contracts.write_json(target, {"writer": "other"})
        return real_replace(self, other)

    monkeypatch.setattr(Path, "replace", replace)
    contracts.write_json(target, {"writer": "this"})
    assert json.loads(target.read_text()) == {"writer": "this"}
    assert [p.name for p in tmp_path.iterdir()] == ["assessment_0.json"]


def test_publish_waits_for_the_other_publisher_and_keeps_its_complete_output(tmp_path):
    from trex.identity import exclusive_lock
    target_sequence, binder = "ACDEFGHIKLMNPQRSTVWY" * 3, "MKKLLEEVAKRAEELAKKGNPEELLKKLLE"
    (tmp_path / "target.pdb").write_text(_pdb([("A", target_sequence, 0.0)]))
    native = tmp_path / "native_selected.pdb"
    native.write_text(_pdb([("A", target_sequence, 0.0), ("B", binder, 40.0)]))
    launch = {"family": "pxdesign", "target_id": "t", "seed": 7, "parent": None, "protocol": {"p": 1},
              "protocol_sha256": "x",
              "target": {"chain": "A", "sequence": target_sequence, "file": "target.pdb",
                         "residue_numbers": list(range(1, len(target_sequence) + 1)),
                         "sha256": contracts.sha256(tmp_path / "target.pdb")}}
    (tmp_path / "launch.json").write_text(json.dumps(launch))
    arguments = (tmp_path, launch, 0, binder, native, {"af2_iptm": 0.5}, {"note": "x"}, [native])

    holding, release, published = threading.Event(), threading.Event(), threading.Event()

    def other_process():  # e.g. the controller's incremental parse, mid-publish of index 0
        with exclusive_lock(tmp_path / ".publish.lock"):
            holding.set()
            release.wait(30)
            worker._publish(*arguments)

    other = threading.Thread(target=other_process)
    other.start()
    assert holding.wait(30)
    this = threading.Thread(target=lambda: (worker.publish(*arguments), published.set()))
    this.start()
    assert not published.wait(0.5)  # blocked while the other publisher writes
    release.set()
    other.join(30)
    stamps = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    this.join(30)
    assert published.is_set()
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == stamps  # kept, not rewritten
    marker = json.loads((tmp_path / "completed_0000.json").read_text())
    assert all(contracts.sha256(tmp_path / name) == digest for name, digest in marker["files"].items())


def _rewards(path, pdb_name):
    path.write_text("pdb_path,sample_type,af2folding_plddt_log,af2folding_i_pae,af2folding_rmsd\n"
                    f"{pdb_name},final,0.9,0.2,1.0\n")


def test_complexa_parser_reads_exactly_the_launch_rewards_csv(tmp_path):
    from trex.backends.complexa import build_complexa_overrides
    from trex.output_parsers import complexa
    from trex.output_parsers.types import ParseError, ParserContext
    for family in ("complexa_beam", "complexa_best_of_n", "complexa_fk_steering", "complexa_mcts"):
        pinned = dict(item[2:].split("=", 1) for item in build_complexa_overrides(
            family=family, candidate_id="c", config_delta={}, target_id="T", run_name="r",
            repo=tmp_path, campaign_seed=0) if item.startswith("++"))
        assert complexa.REWARDS_CSV == f"rewards_{pinned['base_config_name']}_{pinned['job_id']}.csv"

    context = ParserContext(target_id="T", runtime_bucket_id="rb", candidate_id="c", parent_ids=["c"],
                            method_family="complexa_beam")
    output = tmp_path / "launch"
    output.mkdir()
    for name in ("expected.pdb", "other.pdb"):
        (output / name).write_text("ATOM      1  CA  ALA B   1       0.0   0.0   0.0  1.00 90.00           C\nEND\n")
    # Another job's table and Complexa filter's accumulator are never read.
    _rewards(output / "rewards_other_config_1.csv", "other.pdb")
    _rewards(output / "all_rewards_search_binder_local_pipeline.csv", "other.pdb")
    with pytest.raises(ParseError, match="no rewards"):
        complexa.parse_complexa_output(output, context)
    _rewards(output / complexa.REWARDS_CSV, "expected.pdb")
    records = complexa.parse_complexa_output(output, context)
    assert [Path(r.artifacts["pdb_path"]).name for r in records] == ["expected.pdb"]

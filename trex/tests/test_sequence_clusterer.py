from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from trex.schemas import ResultRecord
from trex.sequence_clusterer import (
    _binder_sequence_from_pdb,
    apply_sequence_clusters_to_bins,
    cluster_archive_sequences,
)
from trex.success_criteria import STRICT_SUCCESS


_PASS_METRICS = {
    "pLDDT": STRICT_SUCCESS["pLDDT"][0] + 2.0,
    "iPAE": STRICT_SUCCESS["iPAE"][0] - 0.05,
    "binder_scRMSD": STRICT_SUCCESS["binder_scRMSD"][0] - 0.3,
}


def _make_complex_pdb(path: Path, *, chain_b_res: tuple[str, ...] = ("GLY", "SER")) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C",
        "TER",
    ]
    serial = 2
    for i, res in enumerate(chain_b_res, start=1):
        lines.append(
            f"ATOM  {serial:5d}  CA  {res} B{i:4d}       {float(i):6.3f}   1.000   0.000"
            "  1.00  0.00           C"
        )
        serial += 1
    lines.extend(["TER", "END"])
    path.write_text("\n".join(lines) + "\n")


def _result(rid: str, pdb: Path, *, target: str = "t1") -> ResultRecord:
    return ResultRecord(
        result_id=rid,
        parent_ids=[],
        target_id=target,
        method_family="complexa",
        
        metrics=dict(_PASS_METRICS),
        
        
        gpu_h=0.1,
        exit_status="ok",
        bins={"binder_chain": "B"},
        artifacts={"pdb_path": str(pdb)},
    )


def test_binder_sequence_from_pdb_prefers_chain_b(tmp_path: Path):
    pdb = tmp_path / "complex.pdb"
    _make_complex_pdb(pdb, chain_b_res=("GLY", "SER", "TYR"))

    seq, chain = _binder_sequence_from_pdb(pdb, preferred_chain="B")

    assert chain == "B"
    assert seq == "GSY"


def test_sequence_cluster_no_binary_is_visible_degrade(tmp_path: Path):
    pdb1 = tmp_path / "r1.pdb"
    pdb2 = tmp_path / "r2.pdb"
    _make_complex_pdb(pdb1, chain_b_res=("GLY", "SER"))
    _make_complex_pdb(pdb2, chain_b_res=("GLY", "TYR"))
    results = [_result("r1", pdb1), _result("r2", pdb2)]

    with patch("trex.sequence_clusterer.shutil.which", return_value=None):
        cl = cluster_archive_sequences(results, target_id="t1")

    assert cl.status == "no_binary"
    assert cl.n_sequences == 2
    assert cl.cluster_by_result_id == {}


def test_sequence_cluster_parses_mmseqs_easy_cluster_output(tmp_path: Path):
    pdb1 = tmp_path / "r1.pdb"
    pdb2 = tmp_path / "r2.pdb"
    _make_complex_pdb(pdb1, chain_b_res=("GLY", "SER"))
    _make_complex_pdb(pdb2, chain_b_res=("GLY", "SER"))
    results = [_result("r1", pdb1), _result("r2", pdb2)]

    def _fake_run(cmd, **_kwargs):
        out_prefix = Path(cmd[3])
        (out_prefix.parent / f"{out_prefix.name}_cluster.tsv").write_text(
            "s_00000\ts_00000\ns_00000\ts_00001\n"
        )
        return MagicMock(returncode=0, stderr="", stdout="")

    with patch("trex.sequence_clusterer.shutil.which", return_value="/fake/mmseqs"),\
         patch("trex.sequence_clusterer.subprocess.run", side_effect=_fake_run):
        cl = cluster_archive_sequences(results, target_id="t1")

    assert cl.status == "ok"
    assert cl.n_sequences == 2
    assert cl.n_clusters == 1
    assert cl.cluster_by_result_id == {
        "r1": "seq90:r1",
        "r2": "seq90:r1",
    }
    assert apply_sequence_clusters_to_bins(results, cl.cluster_by_result_id) == 2
    assert results[0].bins["strict_sequence_cluster_id"] == "seq90:r1"
    assert results[1].bins["strict_sequence_cluster_id"] == "seq90:r1"


def test_reported_binder_survives_archive_lookup_and_clustering(tmp_path):
    from dataclasses import replace
    from trex.archive import Archive
    from trex.identity import reported_binder_sequence, RecordRef, EvidenceSnapshot, archive_uuid, digest
    from trex.schemas import to_jsonable
    from trex.record_reconstruction import _reconstruct
    from trex.sequence_clusterer import _sequence_for_result
    row = _result("sequence_only", tmp_path / "absent.pdb")
    row = replace(row, bins={**row.bins, "binder_sequence": "GSY"}, artifacts={})
    archive = Archive(tmp_path / "archive")
    archive.append(row)
    restored, = Archive(archive.root).iter_records(ResultRecord)
    assert reported_binder_sequence(restored) == "GSY"
    assert _sequence_for_result(restored) == ("GSY", "reported_sequence")
    ref = RecordRef(archive_uuid(archive.root, create=True), "result", restored.result_id, digest(to_jsonable(restored)))
    frozen = EvidenceSnapshot([(ref, to_jsonable(restored))])
    assert reported_binder_sequence(_reconstruct(ResultRecord, frozen.resolve(RecordRef.from_json(ref.to_dict())))) == "GSY"
    clustered = cluster_archive_sequences([restored], target_id="t1")
    assert clustered.n_sequences == 1 and clustered.n_sequence_fallback == 0
    assert clustered.status == "ok" and clustered.n_clusters == 1
    absent = replace(restored, bins={"binder_chain": "B"})
    assert reported_binder_sequence(absent) is None
    assert _sequence_for_result(absent) == (None, None)

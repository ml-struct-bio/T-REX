"""The final SU recomputation of a drained archive (Foldseek faked)."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex import final_su


from trex.tests.fixtures.final_su import _archive  # noqa: F401


def test_final_su_clusters_every_strict_row_at_each_tm(tmp_path, monkeypatch):
    cluster, calls = _archive(tmp_path, monkeypatch, su_tm=0.6)
    out = final_su.compute(tmp_path, foldseek_binary="foldseek", cluster=cluster)
    assert [c[0] for c in calls] == [0.5, 0.6, 0.8]
    assert all(c[1] == ["r0", "r1", "r2", "r3"] and c[2] == "B" for c in calls)  # strict rows of this target only
    assert out["strict_canonical_L_rows"] == 4 and out["archive_id"] == "a1"
    assert {tm: row["su"] for tm, row in out["by_tm"].items()} == {"0.5": 1, "0.6": 2, "0.8": 4}
    assert out["su"] == 2 and out["last_live_tick"]["run_su_count"] == 2
    assert all(row["coverage"] == 1.0 for row in out["by_tm"].values())


@pytest.mark.parametrize("su_tm, headline, sweep", [
    (0.8, 4, ["0.5", "0.6", "0.8"]),
    (0.7, 3, ["0.5", "0.6", "0.7", "0.8"]),   # an objective outside the sweep is added to it
    (None, 2, ["0.5", "0.6", "0.8"]),         # legacy archive: export's default (0.60)
])
def test_headline_tm_is_the_runs_frozen_su_tm(tmp_path, monkeypatch, su_tm, headline, sweep):
    cluster, _ = _archive(tmp_path, monkeypatch, su_tm=su_tm)
    out = final_su.compute(tmp_path, foldseek_binary="foldseek", cluster=cluster)
    assert out["objective_tm"] == (0.6 if su_tm is None else su_tm)
    assert out["su"] == headline and sorted(out["by_tm"]) == sweep
    assert ("run_provenance.json" in out["objective_tm_source"]) is (su_tm is not None)


def test_final_su_imports_no_live_tick_module():
    """The final-SU helpers live in evidence.attribution, so final_su imports no trex.tick module; the trex.tick names still resolve."""
    from trex.evidence import attribution
    from trex.tick import archive_snapshot, evidence_clustering
    assert evidence_clustering._fallback_binder_chain_id is attribution._fallback_binder_chain_id
    assert archive_snapshot.index_actions_by_spawned_result is attribution.index_actions_by_spawned_result
    tree = ast.parse(Path(final_su.__file__).read_text())
    imported = [("trex." if node.level == 1 else "") + (node.module or "") for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom)]
    imported += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    assert not [name for name in imported if name == "trex.tick" or name.startswith("trex.tick.")]


@pytest.mark.parametrize("receipt, status", [(None, "provisional_not_drained"),
                                             ("incomplete", "provisional_not_drained"), ("drained", "final")])
def test_standalone_final_su_is_provisional_until_drained(tmp_path, monkeypatch, capsys, receipt, status):
    """Like an undrained export, an undrained archive's final SU stays provisional."""
    from trex.campaign_entry import DRAIN_SCHEMA
    cluster, _ = _archive(tmp_path, monkeypatch, su_tm=0.6)
    if receipt is not None:
        (tmp_path / "post").mkdir()
        (tmp_path / "post" / "drain_1.json").write_text(json.dumps(
            {"schema": DRAIN_SCHEMA, "status": receipt, "started_at": 1.0}))
    monkeypatch.setattr("trex.foldseek_clusterer.cluster_archive_pdbs", cluster)
    assert final_su.main([str(tmp_path), "--out", str(tmp_path / "final_su.json")]) == 0
    out = json.loads((tmp_path / "final_su.json").read_text())
    assert out["status"] == status and out["drain"]["status"] == (receipt or "no_drain_receipt")
    assert out["su"] == 2  # the recomputation itself is unchanged
    assert ("provisional_not_drained" in capsys.readouterr().err) is (status != "final")


@pytest.mark.parametrize("failure", ["failed", "partial"])
def test_failed_or_partial_foldseek_reports_no_final_su(tmp_path, monkeypatch, failure):
    """A failed or partial pass is unknown, not zero (as the live SU): no headline SU is reported."""
    cluster, _ = _archive(tmp_path, monkeypatch, su_tm=0.6)

    def broken(results, *, only_result_ids, min_tm_score, **kwargs):
        out = cluster(results, only_result_ids=only_result_ids, min_tm_score=min_tm_score, **kwargs)
        if failure == "failed":
            return SimpleNamespace(status="failed", n_structures=0, cluster_by_result_id={})
        return SimpleNamespace(status="ok", n_structures=out.n_structures,
                               cluster_by_result_id=dict(list(out.cluster_by_result_id.items())[:2]))
    out = final_su.compute(tmp_path, foldseek_binary="unused", cluster=broken)
    assert out["status"] == "clustering_incomplete" and out["su"] is None
    assert out["by_tm"]["0.6"]["status"] == ("failed" if failure == "failed" else "ok")

"""Fixtures and helpers that ``test_final_su.py`` shares with other test modules."""

import json
from types import SimpleNamespace


def _archive(tmp_path, monkeypatch, *, su_tm=None):
    """A fake run: 4 strict rows of target T; ``cluster`` splits them into 1/2/4 groups at TM 0.5/0.6/0.8."""
    (tmp_path / "archive").mkdir()
    (tmp_path / "archive" / "archive_identity.json").write_text(json.dumps({"archive_id": "a1"}))
    if su_tm is not None:  # what the controller records at start (run_provenance.json)
        (tmp_path / "archive" / "run_provenance.json").write_text(json.dumps({"controller": {"foldseek_su_tm_score": su_tm}}))
    (tmp_path / "target_constraint.json").write_text(json.dumps(
        {"target_id": "T", "target_class": "receptor", "chain_ids": ["A"], "hotspots": []}))
    rows = [SimpleNamespace(result_id=f"r{i}", target_id="T", strict=i < 4) for i in range(6)]
    rows.append(SimpleNamespace(result_id="other", target_id="X", strict=True))
    from trex import schemas

    class FakeArchive:
        def __init__(self, root):
            pass

        def iter_records(self, cls):
            if cls is schemas.ResultRecord:
                return iter(rows)
            if cls is schemas.EvidenceSummary:
                return iter([SimpleNamespace(tick_id="t9", run_su_count=2, su_basis="trusted")])
            return iter([])
    monkeypatch.setattr("trex.archive.Archive", FakeArchive)
    monkeypatch.setattr("trex.evidence.attribution.is_canonical_su_record", lambda r, spawning: r.strict)
    monkeypatch.setattr("trex.evidence.attribution.index_actions_by_spawned_result", lambda actions, results: {})
    calls = []

    def cluster(results, *, target_id, min_tm_score, only_result_ids, binder_chain_id, **_):
        calls.append((min_tm_score, sorted(only_result_ids), binder_chain_id))
        groups = {0.5: 1, 0.6: 2, 0.8: 4}.get(min_tm_score, 3)
        return SimpleNamespace(status="ok", n_structures=len(only_result_ids),
                               cluster_by_result_id={rid: str(i % groups) for i, rid in enumerate(sorted(only_result_ids))})
    return cluster, calls

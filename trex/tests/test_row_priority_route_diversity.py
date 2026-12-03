from trex.identity import digest


def test_duplicate_rich_route_cannot_hide_another_route_or_recorded_root():
    from trex.llm.row_priority import priority_order
    rows = []
    for i in range(32):
        rows.append({"ref": {"local_id": str(i)}, "family": "a" if i < 31 else "b",
                     "bins": {"root_cluster_id": "dominant" if i < 30 else "other"},
                     "structural_progress": {"status": "strict" if i < 30 else "native_only"}})
    legacy = priority_order(rows, set())
    assert all(row["family"] == "a" for row, _, _ in legacy[:24])
    modern = priority_order(rows, set(), diverse=True)
    assert {row["family"] for row, _, _ in modern[:3]} == {"a", "b"}
    assert {row["bins"]["root_cluster_id"] for row, _, _ in modern[:3]} == {"dominant", "other"}
    protected = digest(rows[10]["ref"])
    assert priority_order(rows, {protected}, diverse=True)[0][0] == rows[10]

"""Exact launch provenance must not erase an independently observed worker start."""

from trex.tests.fixtures.archive_views import append_all
from dataclasses import replace

import pytest

from trex.archive import Archive
from trex.live_tick import _execution_realization_summary
from trex.schemas import ActionCandidate, DispatchRecord, LaunchDecision, SupervisorDecision, to_jsonable


from trex.tests.fixtures.launch_exact_attribution import _case, BAD_LINKS  # noqa: F401


@pytest.mark.parametrize("kind", BAD_LINKS)
def test_unresolved_dispatch_source_never_borrows_a_candidate_mode(kind):
    candidate, launches, dispatch, supervisor = _case(kind)
    before = to_jsonable([candidate, launches, dispatch, supervisor])
    realization = _execution_realization_summary([candidate], launches, [dispatch], [], recent_started_window_k=5)
    summary = realization["mode_summary"]
    assert summary["started_by_mode"] == {"exploit": 0, "explore": 0, "rescue": 0, "unknown": 1}
    assert summary["started_by_family"] == {candidate.method_family: 1}
    assert [row["mode"] for row in realization["recent_started"]["items"]] == ["unknown"]
    assert [row["method_family"] for row in realization["recent_started"]["items"]] == [candidate.method_family]
    assert summary["selected_not_started_by_family"].get(candidate.method_family, 0) == 0

    execution = _execution_realization_summary([candidate], launches, [dispatch], [supervisor])
    row = execution["by_family"][candidate.method_family]
    assert row["started"] == 1
    assert row["selected_not_started"] == 0
    assert to_jsonable([candidate, launches, dispatch, supervisor]) == before


@pytest.mark.parametrize("kind", ["exact", "same_selection_round"])
def test_exact_source_survives_later_dispatch_and_newer_candidate_selection(kind):
    candidate, launches, dispatch, supervisor = _case(kind)
    realization = _execution_realization_summary([candidate], launches, [dispatch], [], recent_started_window_k=5)
    summary = realization["mode_summary"]
    assert summary["started_by_mode"] == {"exploit": 0, "explore": 1, "rescue": 0}
    assert summary["started_by_family"] == {candidate.method_family: 1}


@pytest.mark.parametrize("why,table", [
    ("stale scientific prefetch: obsolete", "stale_dropped"),
    ("high_cost_inflight_cap: active=1", "dispatch_deferred"),
])
def test_unresolved_failures_keep_actual_reason_and_family(why, table):
    candidate, launches, dispatch, _ = _case("unknown")
    dispatch = replace(dispatch, status="dispatch_deferred" if table == "dispatch_deferred" else "dispatch_failed", system_reason=why)
    realization = _execution_realization_summary([candidate], launches, [dispatch], [], recent_started_window_k=5)
    summary = realization["mode_summary"]
    assert summary[table + "_by_mode"]["unknown"] == 1
    assert summary[table + "_by_family"] == {candidate.method_family: 1}
    assert summary["dispatch_defer_reason_counts"] == {why.split(":")[0]: 1}
    assert summary["started_by_family"] == {}
    row = _execution_realization_summary([candidate], launches, [dispatch], [])["by_family"][candidate.method_family]
    assert row["started"] == 0
    assert row["dispatch_deferred"] == int(table == "dispatch_deferred")


@pytest.mark.parametrize("cid,expected", [("chain_eval", 0), ("task_eval_src_native", 1)])
def test_unresolved_system_scoring_preserves_existing_candidate_roles(cid, expected):
    candidate, launches, dispatch, _ = _case("unknown")
    candidate = replace(candidate, candidate_id=cid, method_family="structure_refilter")
    dispatch = replace(dispatch, candidate_id=cid, method_family=candidate.method_family)
    launches = [replace(launches[0], candidate_id=cid, mode="chain_refilter")]
    summary = _execution_realization_summary([candidate], launches, [dispatch], [])
    row = summary["by_family"].get(candidate.method_family, {})
    assert row.get("started", 0) == expected
    assert row.get("automatic_started", 0) == expected


@pytest.mark.parametrize("kind", ["missing", "unknown", "exact"])
def test_old_dispatch_identity_is_preserved_on_archive_roundtrip(tmp_path, kind):
    candidate, launches, dispatch, _ = _case(kind)
    archive = Archive(tmp_path)
    archive.append(candidate)
    append_all(archive, launches)
    archive.append(dispatch)
    paths = sorted(tmp_path.glob("*.jsonl"))
    original_bytes = {str(p): p.read_bytes() for p in paths}
    reloaded = list(archive.iter_records(DispatchRecord))
    assert len(reloaded) == 1 and to_jsonable(reloaded[0]) == to_jsonable(dispatch)
    assert {str(p): p.read_bytes() for p in paths} == original_bytes

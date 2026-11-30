"""Fixtures and helpers that ``test_evidence_quality.py`` shares with other test modules."""
from __future__ import annotations

from unittest.mock import patch


def _record_evidence_tick(archive, target, **kwargs):
    """Inspect actual evidence, then explicitly save it as fixture history.

    The production evidence-only return is a bounded monitoring projection. Capture
    its complete final record through the real summary builder, and round-trip it
    through the archive reader before adding the next historical fixture tick.
    """
    from trex import live_tick
    from trex.record_reconstruction import _reconstruct
    from trex.schemas import EvidenceSummary, to_jsonable

    from trex.identity import archive_uuid
    archive.bind_target(target.target_id)
    archive_uuid(archive.root, create=True)
    captured = {}
    summarize = live_tick.build_evidence_only_summary

    def capture_summary(**values):
        captured["evidence"] = values["evidence"]
        return summarize(**values)

    def no_provider(*args, **kwargs):
        raise AssertionError("Evidence inspection must not invoke a provider")

    kwargs["evidence_only"] = True
    with patch.object(live_tick, "build_evidence_only_summary", side_effect=capture_summary),\
         patch.object(live_tick, "call_planner", side_effect=no_provider),\
         patch.object(live_tick, "call_supervisor", side_effect=no_provider):
        summary = live_tick.run_live_tick(archive, target, **kwargs)
    evidence = _reconstruct(EvidenceSummary, to_jsonable(captured["evidence"]))
    archive.append(live_tick._archived_evidence(evidence))
    return summary

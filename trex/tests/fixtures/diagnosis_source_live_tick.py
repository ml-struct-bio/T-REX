"""Fixtures and helpers that ``test_diagnosis_source_live_tick.py`` shares with other test modules."""

from types import SimpleNamespace
import pytest
from trex import live_tick
from trex.archive import Archive
from trex.identity import archive_uuid
from trex.schemas import EvidenceSummary, TargetConstraint
from trex.tick.config import FoldseekConfig, LiveTickConfig, SequenceDedupConfig


@pytest.fixture(autouse=True)
def isolated_noncampaign_tick(monkeypatch):
    from trex.tasks import control
    monkeypatch.setattr(control, 'enabled', lambda : False)

    def forbidden(*args, **kwargs):
        raise AssertionError('An evidence-only source lookup must not invoke an LLM')
    monkeypatch.setattr(live_tick, 'call_planner', forbidden)
    monkeypatch.setattr(live_tick, 'call_supervisor', forbidden)


def new_archive(tmp_path, *, registered=True):
    archive = Archive(tmp_path / 'archive')
    archive.bind_target('t')
    origin = archive_uuid(archive.root, create=True) if registered else None
    return (archive, origin)


def run_actual_tick(archive, monkeypatch):
    captured = SimpleNamespace()
    assemble = live_tick.assemble_tick_evidence

    def capture_assembly(request):
        captured.assembly = request
        result = assemble(request)
        captured.evidence = result.evidence
        return result

    monkeypatch.setattr(live_tick, 'assemble_tick_evidence', capture_assembly)
    frozen = {path.name: path.read_bytes() for path in archive.root.glob('*.jsonl')}
    captured.summary = live_tick.run_live_tick(archive, TargetConstraint(target_id='t', target_class='test'), tick_id='t_005', tick_id_int=5, elapsed_wall_h=1.0, remaining_wall_h=47.0, cfg=LiveTickConfig(foldseek=FoldseekConfig(enabled=False), sequence_dedup=SequenceDedupConfig(enabled=False)), evidence_only=True)
    assert captured.summary['evidence_only'] is True
    assert {path.name: path.read_bytes() for path in archive.root.glob('*.jsonl')} == frozen
    assert list(archive.iter_records(EvidenceSummary)) == []
    return captured

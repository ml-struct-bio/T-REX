"""Known-origin historical lifecycle joins; current cards remain stateless.

Real phase readers and live ticks run. Only LLM providers are mocked; no workers,
predictors, clustering executable or GPU is invoked.
"""

from trex.tests.fixtures.diagnosis_source_live_tick import isolated_noncampaign_tick
from dataclasses import replace
from types import SimpleNamespace
import pytest
from trex import identity, live_tick
from trex.archive import Archive
from trex.candidate_comparisons import result_ref
from trex.candidate_hypotheses import hypothesis_ref
from trex.identity import archive_uuid
from trex.schemas import TargetConstraint
from trex.tick.config import FoldseekConfig, LiveTickConfig, SequenceDedupConfig
from trex.tests.fixtures.live_tick import _planner_ok, _sup_ok
LOCAL = '11111111-1111-4111-8111-111111111111'
FOREIGN = '22222222-2222-4222-8222-222222222222'
SOURCES = ['local', 'foreign', 'mixed', 'older', 'legacy', 'unknown', 'source-free']

@pytest.mark.parametrize('registered', [True, False])
@pytest.mark.parametrize('evidence_only', [True, False])
def test_actual_tick_read_only_origin_survives_inspection_refusal_and_resume(tmp_path, monkeypatch, registered, evidence_only):
    archive = Archive(tmp_path / 'resume')
    archive.bind_target('t')
    origin = archive_uuid(archive.root, create=True) if registered else None
    identity_file = archive.root / 'archive_identity.json'
    identity_bytes = identity_file.read_bytes() if registered else None
    events = []
    read_uuid = identity.archive_uuid
    assemble = live_tick.assemble_tick_evidence

    def tracked_uuid(root, **kwargs):
        events.append(('uuid', kwargs.get('create', False)))
        return read_uuid(root, **kwargs)

    def tracked_assembly(request):
        events.append(('evidence', request.archive_id))
        return assemble(request)

    monkeypatch.setattr(identity, 'archive_uuid', tracked_uuid)
    monkeypatch.setattr(live_tick, 'assemble_tick_evidence', tracked_assembly)
    monkeypatch.setattr(live_tick, 'call_planner', lambda *a, **k: _planner_ok())
    monkeypatch.setattr(live_tick, 'call_supervisor', lambda *a, **k: _sup_ok())
    cfg = LiveTickConfig(foldseek=FoldseekConfig(enabled=False), sequence_dedup=SequenceDedupConfig(enabled=False))
    for tick in (1, 2):
        events.clear()
        archive = Archive(archive.root)
        if evidence_only:
            from contextlib import nullcontext
            guard = nullcontext() if registered else pytest.raises(ValueError, match="Archive origin is not registered")
            with guard:
                live_tick.run_live_tick(archive, TargetConstraint(target_id='t', target_class='test'), tick_id=f'scope-{tick}', tick_id_int=tick, elapsed_wall_h=1.0, remaining_wall_h=47.0, cfg=cfg, evidence_only=True)
            assert events == ([('uuid', False), ('evidence', origin)] if registered else [('uuid', False)])
        else:
            with pytest.raises(ValueError, match='prepared T-REX controller'):
                live_tick.run_live_tick(archive, TargetConstraint(target_id='t', target_class='test'), tick_id=f'scope-{tick}', tick_id_int=tick, elapsed_wall_h=1.0, remaining_wall_h=47.0, cfg=cfg, evidence_only=False)
            assert events == []
        assert (identity_file.read_bytes() if identity_file.exists() else None) == identity_bytes

"""Exact historical sources reach actual live-tick diagnosis without taking authority.

The real evidence assembly/reducer runs. No provider, native inference, structural
clustering executable or worker is invoked; the source/archive fixtures are local.
"""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from trex import live_tick
from trex.archive import Archive
from trex.candidate_comparisons import result_ref
from trex.candidate_hypotheses import hypothesis_ref
from trex.diagnosis_outcome import compute_diagnosis_outcomes
from trex.identity import archive_uuid, digest
from trex.schemas import ActionCandidate, EvidenceSummary, HypothesisCard, TargetConstraint, to_jsonable
from trex.tests.fixtures.prototypes import _action, _card, _rec
from trex.tick.config import FoldseekConfig, LiveTickConfig, SequenceDedupConfig

from trex.tests.fixtures.diagnosis_source_live_tick import (  # noqa: F401
    isolated_noncampaign_tick,
    new_archive,
    run_actual_tick,
)


def source_evidence_fixture(tmp_path):
    (archive, origin) = new_archive(tmp_path)
    source = HypothesisCard('same-H', 1, 'Improve the ipTM-blocked previous design.', ['baseline-p'], proposals=[{'method_family': 'complexa_beam', 'config_delta': {}}])
    latest = replace(source, description='Later source revision; preserve the earlier attribution.', evidence_refs=[])
    action = ActionCandidate('action-A1', [hypothesis_ref(source, archive_id=origin)], None, 'complexa_beam', {}, intent_contract={'snapshot_id': 'a' * 64, 'execution_parent_ref': None, 'primary_comparison_ref': None})
    parent = _rec('baseline-p', [], pLDDT=92.0, iPAE=0.2, binder_scRMSD=1.2, complexa_native_ipTM=0.65)
    child = _rec('child-c', [action.candidate_id], pLDDT=93.0, iPAE=0.18, binder_scRMSD=1.1, complexa_native_ipTM=0.85)
    for row in (source, latest, action, parent, child):
        archive.append(row)
    return (archive, origin, source, latest, action, [parent, child])

def test_live_tick_recovers_source_only_evidence_for_parentless_uncompared_generation(tmp_path, monkeypatch):
    (archive, origin, source, latest, action, records) = source_evidence_fixture(tmp_path)
    assert action.parent_result_id is None and action.intent_contract['primary_comparison_ref'] is None
    expected = compute_diagnosis_outcomes(records, spawning_actions={'child-c': action}, hypotheses=[source, latest], archive_id=origin)
    assert expected['ipTM']['attempts'] == expected['ipTM']['improved'] == 1
    captured = run_actual_tick(archive, monkeypatch)
    assert captured.evidence.diagnosis_outcomes == expected
    assert to_jsonable(latest) in [to_jsonable(card) for card in captured.assembly.hypotheses]

def test_live_tick_diagnostic_sources_follow_visible_results_not_pending_or_hidden_actions(tmp_path, monkeypatch):
    (archive, origin, source, latest, action, records) = source_evidence_fixture(tmp_path)
    hidden_source = replace(source, hypothesis_id='hidden-H', description="Hidden result's old source")
    hidden_latest = replace(hidden_source, description="Hidden result's latest source")
    pending_source = replace(source, hypothesis_id='pending-H', description="Pending action's old source")
    pending_latest = replace(pending_source, description="Pending action's latest source")
    hidden_action = replace(action, candidate_id='hidden-action', hypothesis_refs=[hypothesis_ref(hidden_source, archive_id=origin)])
    pending_action = replace(action, candidate_id='pending-action', hypothesis_refs=[hypothesis_ref(pending_source, archive_id=origin)])
    hidden_result = _rec('hidden-result', [hidden_action.candidate_id], pLDDT=93.0, iPAE=0.18, binder_scRMSD=1.1, complexa_native_ipTM=0.85)
    for row in (hidden_source, hidden_latest, pending_source, pending_latest, hidden_action, pending_action, hidden_result):
        archive.append(row)
    prepare = live_tick.prepare_archive_results

    def visible_results(rows, root):
        return [row for row in prepare(rows, root) if row.result_id != hidden_result.result_id]
    monkeypatch.setattr(live_tick, 'prepare_archive_results', visible_results)
    captured = run_actual_tick(archive, monkeypatch)
    hashes = {digest(to_jsonable(card)) for card in captured.assembly.hypotheses}
    assert digest(to_jsonable(source)) in hashes
    assert digest(to_jsonable(hidden_source)) not in hashes
    assert digest(to_jsonable(pending_source)) not in hashes
    assert {digest(to_jsonable(card)) for card in (latest, hidden_latest, pending_latest)} <= hashes
    assert captured.summary['evidence']['n_all_results'] == 2
    assert captured.evidence.diagnosis_outcomes['ipTM']['attempts'] == 1



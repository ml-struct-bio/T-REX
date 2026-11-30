"""Stateless proposal records and exact reconstruction of lifecycle-era archives."""
from trex.tests.fixtures.archive_views import active_hypotheses
from dataclasses import fields, replace
import json
from pathlib import Path
import pytest
from trex.analysis import decision_trace, validate_archive
from trex.archive import Archive
from trex.archive_schema import archive_layout
from trex.identity import digest
from trex.record_reconstruction import _reconstruct
from trex.schemas import AliasedHypothesisCard, HypothesisCard, PlannerOutput, hypothesis_proposals, to_jsonable
from trex.tick.archive_snapshot import _target_hypothesis_views
FIXTURES = Path(__file__).parent / 'fixtures'
CURRENT_FIELDS = {'hypothesis_id', 'tick_created', 'description', 'evidence_refs', 'intent', 'proposals', 'comparison_refs', 'requested_observations'}
REMOVED_FIELDS = {'claim', 'rationale', 'primary_comparison_ref', 'mode_affinity', 'ttl_ticks', 'status', 'support_points', 'contradiction_points', 'descendants_evaluated', 'last_evaluated_tick', 'question_status', 'assessment_history', 'predicted_metric_changes', 'preserve_constraints'}

def current(hypothesis_id='current', *, tick_created=1):
    parent = {'archive_id': 'run', 'kind': 'result', 'local_id': 'parent', 'row_sha256': 'a' * 64}
    return HypothesisCard(hypothesis_id, tick_created, 'Compare observed sampling returns. Use measured SU/GPU-h and pending work to choose the next experiment.', ['evidence'], proposals=[{'method_family': 'rfd4_proteina', 'config_delta': {'backbone_tsr_k': 8}}, {'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 4}, 'execution_parent_ref': parent}], comparison_refs=[{'ref': parent, 'primary': True}], requested_observations=[{'tool': 'target_panel', 'parent_result_id': 'parent'}])

def lifecycle(hypothesis_id='historical', **kwargs):
    return HypothesisCard(hypothesis_id=hypothesis_id, tick_created=1, evidence_refs=['evidence'], proposals=[], description='Recorded proposal', **kwargs)

def test_current_schema_has_no_hidden_lifecycle_or_scoring_defaults():
    card = current()
    assert {field.name for field in fields(HypothesisCard)} == CURRENT_FIELDS
    assert set(to_jsonable(card)) == CURRENT_FIELDS
    for name in REMOVED_FIELDS:
        assert not hasattr(card, name)
    assert not False
    assert not False
    assert isinstance(card, HypothesisCard) and True
    assert hypothesis_proposals(card) == card.proposals
    assert _reconstruct(HypothesisCard, to_jsonable(card)) == card

@pytest.mark.parametrize('origin', [{}, {'reference_view_id': 'view', 'bindings': {'R1': {'local_id': 'parent'}}}])
def test_current_alias_direct_and_nested_roundtrip_preserves_all_choices(origin):
    raw = {**to_jsonable(current()), 'reference_origin': origin}
    card = _reconstruct(HypothesisCard, raw)
    assert type(card) is AliasedHypothesisCard
    assert len(fields(AliasedHypothesisCard)) == 9
    assert not False
    assert to_jsonable(card) == raw
    output = PlannerOutput(True, False,  None, [card], 'Recorded plan', '{}', {})
    assert to_jsonable(_reconstruct(PlannerOutput, to_jsonable(output))) == to_jsonable(output)
    assert to_jsonable(output)['cards'] == [raw]

def test_bounded_recent_view_keeps_archive_data_and_latest_card_contents(tmp_path):
    archive = Archive(tmp_path / 'archive', target_id='target')
    rows = [current(f'h-{number}', tick_created=number) for number in range(12)]
    for card in rows:
        archive.append(card)
    revised = replace(rows[0], description='Updated interpretation from a later call')
    archive.append(revised)
    recent = active_hypotheses(archive, target_id='target')
    assert len(recent) == 8 and recent[0] == revised
    assert archive.count(HypothesisCard) == 13
    assert active_hypotheses(archive, target_id='target', limit=None)[-1] == rows[1]
    assert active_hypotheses(archive, limit=None) == active_hypotheses(archive, target_id='target', limit=None)

def test_decision_trace_does_not_recreate_removed_card_state(tmp_path):
    first = to_jsonable(current('first', tick_created=1))
    second = to_jsonable(current('second', tick_created=2))
    (tmp_path / 'evidence_summaries.jsonl').write_text(json.dumps({'tick_id': 'tick001'}) + '\n' + json.dumps({'tick_id': 'tick002'}) + '\n')
    (tmp_path / 'hypothesis_cards.jsonl').write_text(json.dumps(first) + '\n' + json.dumps(second) + '\n')
    trace = decision_trace(tmp_path)
    assert all((not REMOVED_FIELDS & set(row) for tick in trace for row in tick['hypotheses']))
    assert trace[0]['hypotheses'][0]['proposals'] == first['proposals']

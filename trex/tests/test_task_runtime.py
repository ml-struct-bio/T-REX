"""Live policy semantics using CPU fakes; actual GPU smoke is a separate receipt."""
from trex.schemas import LaunchDecision
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import pytest
import yaml
from trex.archive import Archive
from trex.tasks.control import load_control, bind_target
from trex.tasks.runtime import guarded_dispatch, ledger, projection, settle, snapshot
from trex.tasks.evidence import ArtifactIntegrityError, cards_from_archive
from trex.tasks.export import export_portfolio
from trex.tasks.profiles import digest
from trex.tests.fixtures.task_portfolio import write_bundle, review_for
from trex.tests.fixtures.evidence_methods import pdb_file, record, candidate
from trex.execution.dispatch import PermanentDispatchSkip
from trex.schemas import SupervisorOutput, CandidateDecision

from trex.tests.fixtures.task_runtime import live_fixture  # noqa: F401


def test_live_zero_su_reserves_once_and_reconciles_failed_cost(tmp_path, monkeypatch):
    (control, archive, action, target, pdb) = live_fixture(tmp_path, monkeypatch)
    launched = []

    def dispatch():
        launched.append(action.candidate_id)
        return (SimpleNamespace(pid=1234), tmp_path, '', '', 'A', 'B')
    guarded_dispatch(action, archive, target, pdb, dispatch)
    before = ledger(archive, control)
    assert before['pending'] == 1 and before['committed_gpu_hours'] == pytest.approx(0.1)
    with pytest.raises(PermanentDispatchSkip, match='already reserved'):
        guarded_dispatch(action, archive, target, pdb, dispatch)
    settle(archive, action.candidate_id, 0.04, 1)
    after = ledger(archive, control)
    assert after['pending'] == 0 and after['committed_gpu_hours'] == 0
    assert after['spent_gpu_hours'] == pytest.approx(0.14)
    settle(archive, action.candidate_id, 0.04, 1)
    assert ledger(archive, control)['spent_gpu_hours'] == after['spent_gpu_hours']
    assert len(launched) == 1

def test_concurrent_and_restart_admission_cannot_duplicate(tmp_path, monkeypatch):
    (control, archive, action, target, pdb) = live_fixture(tmp_path, monkeypatch)

    def launch(_):
        try:
            return guarded_dispatch(action, Archive(archive.root), target, pdb, lambda : (SimpleNamespace(pid=1234), tmp_path)) is not None
        except PermanentDispatchSkip:
            return False
    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(launch, range(2))) == [False, True]
    assert ledger(Archive(archive.root), control)['pending'] == 1

def test_live_budget_and_deadline_fail_closed(tmp_path, monkeypatch):
    (control, archive, action, target, pdb) = live_fixture(tmp_path, monkeypatch)
    monkeypatch.setenv('TREX_PLANNING_DEADLINE_EPOCH', '1')
    with pytest.raises(PermanentDispatchSkip, match='deadline'):
        guarded_dispatch(action, archive, target, pdb, lambda : pytest.fail('not allowed'))
    assert ledger(archive, control)['pending'] == 0

def test_task_control_binds_structure_and_detects_changed_inputs(tmp_path, monkeypatch):
    (control, archive, action, target, pdb) = live_fixture(tmp_path, monkeypatch)
    bind_target(control, 'toy_a', pdb)
    with pytest.raises(ValueError, match='identity'):
        bind_target(control, 'other', pdb)
    pdb.write_text(pdb.read_text() + '\n')
    with pytest.raises(ValueError, match='mismatch'):
        load_control(control.path, expected_sha256=control.sha256)


def test_submission_cannot_launder_missing_or_damaged_artifacts(tmp_path, monkeypatch):
    (control, archive, action, target, pdb) = live_fixture(tmp_path, monkeypatch)
    (state, cards) = snapshot(archive, control)
    cards[0].sources[0]['artifact_sha256'] = 'a' * 64
    from trex.tasks.portfolio import build_portfolio
    state = build_portfolio(control.bundle, cards)
    with pytest.raises(ValueError, match='artifact changed'):
        export_portfolio(control.bundle, state, cards, review_for(state), tmp_path / 'bad', draft=True)

def test_draft_never_claims_researcher_approval(tmp_path, monkeypatch):
    (control, archive, action, target, pdb) = live_fixture(tmp_path, monkeypatch)
    (state, cards) = snapshot(archive, control)
    review = review_for(state)
    review['reviewer'] = ''
    for approval in review['candidates'].values():
        approval.update(approved=False, eligible=False, accept_incomplete=False, rationale='')
    report = export_portfolio(control.bundle, state, cards, review, tmp_path / 'draft', draft=True)
    assert report['draft_valid'] and (not report['full_submission_valid'])
    assert not report['researcher_review_complete']

def test_evaluation_backlog_pauses_generation(tmp_path, monkeypatch):
    (control, archive, action, target, pdb) = live_fixture(tmp_path, monkeypatch)
    data = yaml.safe_load(control.path.read_text())
    data['action_caps_s']['complexa_beam'] = 300
    data['max_unevaluated_candidates'] = 1
    control.path.write_text(yaml.safe_dump(data))
    control = load_control(control.path)
    for (key, value) in control.environment().items():
        monkeypatch.setenv(key, value)
    generation = candidate('complexa_beam', candidate_id='generate1')
    view = projection(archive, target.target_id)
    assert view['evaluation_queue']['generation_paused']
    assert view['evaluation_queue']['unevaluated_candidates'] == 1
    with pytest.raises(PermanentDispatchSkip, match='backlog'):
        guarded_dispatch(generation, archive, target, pdb, lambda : pytest.fail('generation should pause'))

@pytest.mark.native_library  # task-portfolio queue fed an unaudited AF2 report, accepted only on the native_af2 parser path
@pytest.mark.parametrize('legacy_report_only', [False, True])
@patch.dict('os.environ', {'TREX_CANONICAL_OBSERVATION_PROFILE': 'native_af2'})
def test_real_parser_contract_updates_portfolio_and_drains_queue(tmp_path, monkeypatch, legacy_report_only):
    from trex.af2_protocol import refilter_protocol, protocol_hash
    from trex.output_parsers.af2_refilter import parse_af2_refilter_output
    from trex.output_parsers.types import ParserContext
    (control, archive, action, target, pdb) = live_fixture(tmp_path, monkeypatch)
    protocol = refilter_protocol('af2_refold', model_names=['model_1_multimer_v3'], num_recycles=3, use_initial_guess=True)
    task_path = control.bundle.path.parent / 'task.yaml'
    task = yaml.safe_load(task_path.read_text())
    task.update(protocol_id='af2_refold', protocol_sha256=protocol_hash(protocol))
    task_path.write_text(yaml.safe_dump(task))
    control = load_control(control.path)
    for (key, value) in control.environment().items():
        monkeypatch.setenv(key, value)
    before = projection(archive, target.target_id)
    assert before['evaluation_queue']['unevaluated_candidates'] == 1
    guarded_dispatch(action, archive, target, pdb, lambda : (SimpleNamespace(pid=1234), tmp_path))
    output = tmp_path / 'worker'
    output.mkdir()
    structure = pdb_file(output / 'prediction.pdb')
    identity = dict(seed=42, target_chain='A', binder_chain='B', input_sha256=digest(structure.read_bytes()))
    report = dict(input_pdb=str(structure), target_chain='A', binder_chain='B', scoring_protocol=protocol, scoring_protocol_sha256=protocol_hash(protocol), execution_input=identity, prediction_sha256=digest(structure.read_bytes()), metrics=dict(plddt=0.65, i_pae=0.8, binder_scrmsd_ca=10, predicted_pdb=str(structure), model_names=['model_1_multimer_v3']))
    for (name, content) in {'af2_refilter_result.json': report, 'af2_expected_protocol.json': protocol, 'af2_expected_input.json': identity}.items():
        (output / name).write_text(json.dumps(content))
    result = parse_af2_refilter_output(output, ParserContext(target_id=target.target_id, candidate_id=action.candidate_id, parent_ids=[action.candidate_id, 'native'], runtime_bucket_id='rb', parent_result_id='native', refilter_role='canonical_score_conversion'))[0]
    assert result.artifacts['pdb_sha256'] == report['prediction_sha256']
    if legacy_report_only:
        result.artifacts.pop('pdb_sha256')
    archive.append(result)
    settle(archive, action.candidate_id, 0.05, 0)
    after = projection(archive, target.target_id)
    assert after['snapshot_id'] != before['snapshot_id']
    assert after['ranked'][0]['required_computations_complete']
    assert after['evaluation_queue']['unevaluated_candidates'] == 0
    assert after['evaluation_queue']['evaluated_candidates'] == 1
    assert after['evaluation_queue']['completed_evaluation_jobs'] == 1
    assert after['budget']['pending'] == 0 and after['budget']['committed_gpu_hours'] == 0
    structure.write_text(structure.read_text() + '\n')
    with pytest.raises(ArtifactIntegrityError):
        snapshot(archive, control)

def test_wait_age_persists_and_failure_does_not_clear_missing_evidence(tmp_path, monkeypatch):
    from trex.tasks import runtime
    (control, archive, action, target, pdb) = live_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(runtime.time, 'time', lambda : 10000)
    initial = projection(archive, target.target_id)['evaluation_queue']
    assert initial['generation_paused']
    assert 'per_structure_evaluation_pending' in initial['pause_reasons']
    assert 'evaluation_wait_limit' not in initial['pause_reasons']
    monkeypatch.setattr(runtime.time, 'time', lambda : 10901)
    queue = projection(Archive(archive.root), target.target_id)['evaluation_queue']
    assert queue['generation_paused'] and 'evaluation_wait_limit' in queue['pause_reasons']
    guarded_dispatch(action, archive, target, pdb, lambda : (SimpleNamespace(pid=1234), tmp_path))
    settle(archive, action.candidate_id, 0.04, 1)
    queue = projection(archive, target.target_id)['evaluation_queue']
    assert queue['unevaluated_candidates'] == 1 and queue['failed_evaluation_jobs'] == 1
    assert queue['exhausted_candidate_count'] == 1 and queue['completed_evaluation_jobs'] == 0


def test_stop_prevents_new_dispatch_but_running_work_can_settle(tmp_path, monkeypatch):
    from trex.tasks.runtime import stop_requested
    from trex.tests.fixtures.task_stop import record_stop
    (control, archive, action, target, pdb) = live_fixture(tmp_path, monkeypatch)
    guarded_dispatch(action, archive, target, pdb, lambda : (SimpleNamespace(pid=1234), tmp_path))
    (state, _) = snapshot(archive, control)
    record_stop(archive, state.snapshot_id, 'No further useful computation')
    assert stop_requested(Archive(archive.root))
    with pytest.raises(PermanentDispatchSkip, match='recorded campaign stop'):
        guarded_dispatch(action, archive, target, pdb, lambda : pytest.fail('stopped'))
    settle(archive, action.candidate_id, 0.04, 0)
    assert ledger(archive, control)['pending'] == 0


def test_automatic_af2_start_is_not_reported_as_execution_gap():
    from trex.live_tick import _execution_realization_summary
    from trex.schemas import DispatchRecord, LaunchDecision
    action = candidate('structure_refilter', candidate_id='task_eval_src_abc_0')
    launch = LaunchDecision(launch_id='automatic_af2', tick_id='task_eval_completion', candidate_id=action.candidate_id, status='selected', mode=None, system_reason='required canonical AF2')
    dispatch = DispatchRecord(dispatch_id='automatic_af2_started', tick_id='task_eval_completion', candidate_id=action.candidate_id, status='started', launch_id=launch.launch_id, method_family='structure_refilter')
    row = _execution_realization_summary([action], [launch], [dispatch], [])['by_family']['structure_refilter']
    assert row['selected'] == row['started'] == 1
    assert row['selected_not_started'] == 0
    assert row['started_fraction_of_proposals'] is None

def test_controller_rejects_task_portfolio_before_planning_or_native_dispatch(tmp_path, monkeypatch):
    from trex import controller
    from trex.schemas import TargetConstraint, to_jsonable
    (_, archive, _, _, target_pdb) = live_fixture(tmp_path, monkeypatch)
    constraint = tmp_path / 'constraint.json'
    constraint.write_text(json.dumps(to_jsonable(TargetConstraint(target_id='toy_a', target_class='test'))))
    monkeypatch.setenv('TREX_EVALUATION_POLICY', 'sequence_evaluation_batches')
    monkeypatch.setenv('TREX_TRANCHE_CONFIG', str(tmp_path / 'must-not-open.json'))
    before = {path.name: path.read_bytes() for path in archive.root.iterdir() if path.is_file()}
    calls = []

    def unexpected(*args, **kwargs):
        calls.append((args, kwargs))
        pytest.fail('Retired task execution reached planning, dispatch or preflight')
    for name in ('run_live_tick', '_dispatch_candidate_unchecked', '_dispatch_pending_to_free_slots', '_require_p2_runtime_available', '_require_foldseek_available', '_acquire_controller_lock'):
        monkeypatch.setattr(controller, name, unexpected)
    with pytest.raises(controller.ControllerStartupError, match='task_portfolio'):
        controller.main(['--archive-root', str(archive.root), '--target-constraint', str(constraint), '--target-pdb', str(target_pdb), '--enabled-families', 'pxdesign,structure_refilter', '--worker-gpus', '0', '--max-wall-h', '1', '--llm-model', 'claude-cli/claude-opus-5'])
    assert calls == []
    assert {path.name: path.read_bytes() for path in archive.root.iterdir() if path.is_file()} == before

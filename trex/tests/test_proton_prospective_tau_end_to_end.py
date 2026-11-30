"""Prospective tau end to end: blinded lambda>0 L, controller tau calibration, operator freeze.

Synthetic three-chain campaign on CPU: real TrancheController/ledger, real Proton
registry/plans and explicitly historical paired ledger reservation, real observation dispatch/ingest/settle for the
evaluator-seed repeats, real paired evidence and tau freeze. Only the raw
AF2 array recomputation (``verify_observation``) is replaced by a fixture reader; no GPU, model or LLM call.
"""
from trex.schemas import ActionCandidate
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import pytest
from trex.af2_observation import file_sha256
from trex.af2_protocol import refilter_protocol
from trex.archive import Archive
from trex.evaluation_policy import ResolvedEvaluationPolicy, legacy_baseline, record_binding
from trex.execution.tranche_controller import TrancheController
from trex.identity import RecordRef, digest
from trex.output_identity import chain_sequences
from trex.proton import blinding, tau_calibration, tau_operator
from trex.proton.contracts import arm_key, paired_arms
from trex.proton.profiles import FROZEN_SHA256
from trex.schemas import ActionCandidate, ResultRecord, TargetConstraint, to_jsonable
from trex.success_criteria import passes_strict_thresholds
from trex.tests.fixtures.proton_multichain import atom
from trex.tests.fixtures.proton_prospective_tau_end_to_end import (  # noqa: F401
    PROTOCOL,
    PROVENANCE,
    EVALUATOR,
    SCOPE,
    FROZEN_EVALUATION_POLICY,
    TARGET,
    AA3,
    PARENT_L,
    CHILD_L,
    PAD,
    PARENT_SEQ,
    ARM_SEQUENCES,
    FILLERS,
    TAU,
    write_pdb,
    fake_verify,
    write_report,
    BLINDED,
    Campaign,
    admit_parent,
    run_block,
    run_repeats,
)


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    c = Campaign(tmp_path, monkeypatch)
    parent = admit_parent(c)
    for (name, (binder, _)) in FILLERS.items():
        c.complete_L(c.generator(name, binder), {'pLDDT': 85.0, 'iPAE': 0.35, 'scRMSD': 2.2, 'ipTM': 0.9}, name)
    (group, arms) = run_block(c, parent)
    return (c, parent, group, arms)

def test_prospective_tau_end_to_end(campaign):
    from trex.execution.proton_evidence import paired_evidence
    (c, parent, group, arms) = campaign
    state = c.controller.ledger.read()
    current = blinding.view(state)
    assert current['active'] and current['status'] == 'blinded_pending_tau_freeze'
    assert current['totals'] == {'offered': 6, 'L_complete': 6, 'L_pending': 0, 'canonical_evaluation_incomplete': 0, 'not_evaluated': 0}
    assert len(current['obligations']) == 6
    [g] = paired_evidence(c.controller)
    by_arm = {(a['lambda'], a['solver_seed']): a for a in g['arms']}
    assert g['blinding']['status'] == 'blinded_pending_tau_freeze' and g['blinding']['arms_withheld'] == 6
    for ((lam, seed), arm) in by_arm.items():
        if lam > 0:
            assert arm['canonical_evaluation_blinded'] and arm['canonical_evaluation_metrics'] is None and (arm['canonical_evaluation_status'] == 'complete')
            assert 'canonical_evaluation_receipt_ref' not in arm and arm['child_geometry'] == 'blinded_pending_tau_freeze'
            assert arm['expansion_eligibility']['status'] == 'blinded_pending_tau_freeze'
            assert arm['matched_lambda0_contrast']['canonical_evaluation_delta'] is None
            assert arm['scores']['selective_energy'] == pytest.approx(-lam * 10 - seed * 0.05)
        else:
            assert arm['canonical_evaluation_metrics']['pLDDT'] == pytest.approx(86.0)
    assert by_arm[0.3, 1]['noncenter_acid_state_tokens']['count'] == 1
    assert by_arm[0.3, 1]['noncenter_acid_state_tokens']['positions'][0]['token'] == 'ASP-P'
    assert by_arm[0.3, 0]['noncenter_acid_state_tokens']['count'] == 0
    rows = list(c.archive.iter_records(ResultRecord))
    visible = blinding.visible_results(c.archive, rows)
    hidden = {r.result_id for r in rows} - {r.result_id for r in visible}
    assert hidden == {f'L_arm_{lam}_{seed}' for (lam, seed) in ARM_SEQUENCES if lam > 0}
    with pytest.raises(ValueError, match='No controller-written calibration receipt'):
        tau_operator.freeze(c.root, tau=TAU, reviewer='user', rationale='lambda0 Delta_redesign and floors reviewed')
    per_repeat = 2 * 60 / 3600
    assert tau_calibration.ph_calibration_pending(state) == pytest.approx(6 * per_repeat)
    assert c.controller.ledger.summary()['reserved_gpu_h'] >= 6 * per_repeat - 1e-09
    service = c.controller.maintain()['ph_tau']
    assert service['blinded']['blinded_complete_total'] == 6
    created = service['dispatch']['admitted']
    assert len(created) == 6 and service['receipt']['status'] == 'in_progress'
    records = tau_calibration.records(c.controller.ledger.read())
    assert {r['frozen_input']['evaluator_seed'] for r in records.values()} == {1, 2}
    assert {r['cost_lane'] for r in records.values()} == {'ph'}
    members = {r['calibration']['member_role'] for r in records.values()}
    assert members == {'original_parent', 'matched_lambda0'}
    by_id = {cand.candidate_id: cand for cand in c.controller.observation_candidates()}
    assert all((c.controller.dispatch_order(by_id)(cid) == 0 for cid in by_id))
    committed = c.controller.ledger.summary()['ph_spent_plus_committed']['gpu_h']
    assert committed >= len(created) * 2 / 60 - 1e-09
    assert tau_calibration.ph_calibration_pending(c.controller.ledger.read()) == 0
    assembled = c.tmp / 'operator_receipt.json'
    assembled.write_text(json.dumps({'schema': 'not-a-receipt'}))
    with pytest.raises(ValueError):
        tau_operator.freeze(c.root, tau=TAU, reviewer='user', rationale='operator assembled receipt attempt', receipt=assembled)
    assert len(run_repeats(c)) == 6
    receipt_status = c.controller.maintain()['ph_tau']['receipt']
    assert receipt_status['status'] == 'written' and receipt_status['complete_members'] == 3
    receipt = json.loads(Path(receipt_status['path']).read_text())
    assert receipt['panel_manifest']['lambda_positive_included'] is False and receipt['tau'] is None
    assert len(receipt['sigma_eval']) == 3 and len(receipt['Delta_redesign']) == 2
    assert receipt['seed_variability_informative'] is True
    sigma = next((e for e in receipt['sigma_eval'] if e['label'].startswith('parent:')))
    assert sigma['axes']['pLDDT']['values'] == pytest.approx([92.0, 91.5, 91.0])
    assert receipt['Delta_redesign'][0]['axes']['pLDDT']['parent_relative_seed0_delta'] == pytest.approx(-6.0)
    assert c.controller.maintain()['ph_tau']['receipt']['status'] == 'unchanged'
    status = tau_operator.status(c.root)
    assert status['blinding_status'] == 'blinded_pending_tau_freeze' and status['prospective_freeze_possible']
    assert status['lambda_positive_results']['values_withheld'] and status['calibration_receipts']
    result = tau_operator.freeze(c.root, tau=TAU, reviewer='user', rationale='lambda0 Delta_redesign and absolute floors reviewed; explicit allowance')
    assert result['temporal_status'] == 'prospective' and result['blinding_status'] == 'unblinded_by_tau_freeze'
    assert result['calibration_receipt_source'] == 'controller_written_recorded_in_ledger'
    state = c.controller.ledger.read()
    freeze_events = [e for e in c.controller.ledger.events() if e['event'] == 'ph_tau_freeze']
    assert len(freeze_events) == 1 and freeze_events[0]['payload']['manifest_sha256'] == state['ph_tau_blinding']['unblinded']['manifest_sha256']
    with pytest.raises(blinding.TauFreezeRefused, match='already frozen'):
        tau_operator.freeze(c.root, tau=TAU, reviewer='user', rationale='second attempt must be refused here')
    [g] = paired_evidence(c.controller)
    assert g['tau_status']['status'] == 'frozen' and g['tau_status']['temporal_status'] == 'prospective'
    assert g['blinding']['status'] == 'unblinded_by_tau_freeze'
    assert all((a['canonical_evaluation_metrics'] is not None for a in g['arms']))
    assert c.controller.maintain()['ph_tau']['calibration'] == 'tau_frozen'
    assert blinding.visible_results(c.archive, rows) == rows

def test_operator_assembled_receipt_is_refused_under_blinding(campaign):
    """A verified receipt that the controller did not record cannot freeze a blinded campaign."""
    import shutil
    (c, parent, group, arms) = campaign
    c.controller.maintain()
    run_repeats(c)
    path = Path(c.controller.maintain()['ph_tau']['receipt']['path'])
    copy = c.tmp / 'assembled.json'
    shutil.copy(path, copy)
    body = json.loads(copy.read_text())
    body['panel_manifest']['selection'] = 'operator assembled from report files'
    from trex.proton.calibration import calibration_receipt
    rebuilt = calibration_receipt(**{k: body[k] for k in ('observation_profile', 'evaluator_profile_sha256', 'target_profile_sha256', 'solver_profile_sha256', 'panel_manifest', 'cost')}, sigma_eval=body['sigma_eval'], delta_redesign=body['Delta_redesign'])
    copy.write_text(json.dumps(rebuilt))
    with pytest.raises(blinding.TauFreezeRefused, match='recorded in the ledger'):
        tau_operator.freeze(c.root, tau=TAU, reviewer='user', rationale='assembled receipt must be refused here', receipt=copy)
    assert blinding.status_of(c.controller.ledger.read()) == 'blinded_pending_tau_freeze'

def test_refused_member_never_stalls_the_receipt(campaign, monkeypatch):
    """A member whose repeats cannot be admitted is reported incomplete; the rest calibrate."""
    (c, parent, group, arms) = campaign
    real = tau_calibration._admit_member

    def refuse_parent(adapter, member, seeds):
        if member['role'] == 'original_parent':
            raise ValueError('fixture refusal')
        return real(adapter, member, seeds)
    monkeypatch.setattr(tau_calibration, '_admit_member', refuse_parent)
    service = c.controller.maintain()['ph_tau']
    assert service['dispatch']['refused'][0]['member_id'].startswith('parent:')
    run_repeats(c)
    receipt = c.controller.maintain()['ph_tau']['receipt']
    assert receipt['status'] == 'insufficient_panel'
    reasons = [m['reason'] for m in receipt['coverage']['incomplete']]
    assert any((r.startswith('repeat_dispatch_refused') for r in reasons))
    monkeypatch.setattr(tau_calibration, '_admit_member', real)
    c.controller.maintain()
    run_repeats(c)
    assert c.controller.maintain()['ph_tau']['receipt']['status'] == 'written'

def test_forfeit_unblinds_and_makes_any_freeze_retrospective(campaign):
    (c, parent, group, arms) = campaign
    c.controller.maintain()
    run_repeats(c)
    c.controller.maintain()
    result = tau_operator.forfeit(c.root, reason='deadline: export lambda>0 arms without a tau', operator='user')
    assert result['basis'] == 'operator_forfeit_prospective_tau'
    assert not blinding.view(c.controller.ledger.read())['active']
    with pytest.raises(blinding.TauFreezeRefused, match='no longer possible'):
        tau_operator.freeze(c.root, tau=TAU, reviewer='user', rationale='after forfeit this must be refused')
    status = tau_operator.status(c.root)
    assert status['blinding_status'] == 'unblinded_by_operator_forfeit' and (not status['prospective_freeze_possible'])

def test_repeats_are_not_queued_without_the_af2_observation_adapter(campaign, monkeypatch):
    import trex.observations.protocols
    (c, parent, group, arms) = campaign
    monkeypatch.setattr(trex.observations.protocols, '_adapter_registered', lambda family: False)
    service = c.controller.maintain()['ph_tau']
    assert service['dispatch'] == {'admitted': [], 'blocked': {'reason': 'execution_adapter_not_registered: TREX_BACKEND_PLUGINS lacks trex.observations.backends:af2_observation'}}
    assert not tau_calibration.records(c.controller.ledger.read())
    assert tau_calibration.status(c.controller)['dispatch_blocked'].startswith('execution_adapter_not_registered')

def test_policy_recorded_after_lambda_positive_results_cannot_be_prospective(tmp_path, monkeypatch):
    """With blinding disabled, visible lambda>0 L are exposures, and the frozen policy cannot be switched on later."""
    c = Campaign(tmp_path, monkeypatch, proton_extra={'prospective_tau_blinding': False})
    parent = admit_parent(c)
    run_block(c, parent)
    state = c.controller.ledger.read()
    assert blinding.status_of(state) == 'disabled_by_policy' and (not blinding.view(state)['obligations'])
    assert len(blinding.exposures(state)) == 6
    with pytest.raises(ValueError, match='Cannot change the frozen'):
        TrancheController(c.archive, target=c.target, target_pdb=c.target_pdb, config={**c.config, 'proton': {**c.config['proton'], 'prospective_tau_blinding': True}})

def test_later_geometry_diagnostic_does_not_retire_current_parent_or_hide_executed_group(campaign):
    """Geometry diagnostics never change current parent admission; frozen identity still binds."""
    from trex.decision_context import compact_group
    from trex.execution.proton_evidence import paired_evidence
    from trex.proton.registry import load_plan
    from trex.tests.fixtures.proton_auto_admission import review
    (c, parent, group, arms) = campaign
    [before] = paired_evidence(c.controller)
    assert before['parent_admission_current'] is True and 'parent_admission_change' not in before
    review(c.controller, c.tmp, parent['frozen_parent']['sha256'], 'blocked', name='later_human_review')
    [after] = paired_evidence(c.controller)
    assert after.get('status') != 'unavailable' and len(after['arms']) == 8
    assert after['parent_admission_current'] is True and 'parent_admission_change' not in after
    assert after['parent_admission'] == before['parent_admission']
    assert [a['canonical_evaluation_status'] for a in after['arms']] == [a['canonical_evaluation_status'] for a in before['arms']]
    assert compact_group(after, [])['parent_admission_current'] is True
    (loaded, current_parent) = load_plan(c.controller, group)
    assert loaded['comparison_group_id'] == group and current_parent['registration_id'] == parent['registration_id']
    registration = Path(parent['path'])
    registration.write_text(json.dumps({**json.loads(registration.read_text()), 'tampered': True}))
    from trex.proton import cache
    cache.clear()
    [broken] = paired_evidence(c.controller)
    assert broken['status'] == 'unavailable' and 'digest mismatch' in broken['reason']

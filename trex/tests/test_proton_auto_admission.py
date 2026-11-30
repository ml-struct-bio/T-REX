"""Controller-driven PH admission, pH parent supply and lane-level unavailability."""

from trex.tests.fixtures.tranche_controller import bridge
from trex.schemas import ActionCandidate
import json
import time
from dataclasses import replace
from types import SimpleNamespace
import pytest
from trex.archive import Archive
from trex.af2_observation import file_sha256
from trex.execution.tranche_controller import TrancheController
from trex.identity import RecordRef, digest
from trex.output_identity import chain_sequences
from trex.proton.profiles import FROZEN_SHA256, STRUCTURAL_OFF_PROFILE_ID
from trex.proton.registry import CampaignView, admit_campaign_parents, campaign_parent_entries, load_parent, registry_view, supply_summary
from trex.schemas import ActionCandidate, ResultRecord, TargetConstraint, to_jsonable
from trex.tests.fixtures.proton_multichain import write_complex
from trex.tests.fixtures.campaign_control import campaign
from trex.tests.fixtures.proton_auto_admission import (  # noqa: F401
    STRICT,
    PH_P1,
    Roots,
    build,
    add_design,
    complete_L,
    review,
    trimer,
    admitted,
    prepared,
)


def test_geometry_review_is_not_required_for_parent_admission(trimer, tmp_path):
    (controller, *_, obs) = trimer
    [entry] = campaign_parent_entries(CampaignView.from_adapter(controller))
    assert entry['lineage']['status'] == 'campaign_de_novo_root'
    assert entry['tier'] == 'PH-P0' and entry['status'] == 'admissible'
    assert entry['admission']['rmsd_axis'] == 'binder_cofold_self_aligned_CA_RMSD_A'
    assert entry['admission']['parent_criteria']['ipae_max_A'] == 7.0
    receipt = admit_campaign_parents(controller)
    assert list((controller.archive.root / 'proton_registry' / 'parents').glob('*.json'))
    assert receipt['entries'][0]['status'] == 'admissible'

def test_geometry_diagnostic_changes_do_not_invalidate_parent(trimer, tmp_path):
    (controller, target, binder, obs) = trimer
    review(controller, tmp_path, obs['frozen_input']['file_sha256'], 'clear')
    receipt = admit_campaign_parents(controller)
    [entry] = receipt['entries']
    assert entry['status'] == 'admissible' and entry['registration_id']
    parent = load_parent(controller, entry['registration_id'])
    assert parent['solver_profile_id'] == STRUCTURAL_OFF_PROFILE_ID and parent['chain_map']['target_chains'] == ['A', 'B', 'C']
    assert parent['root_ref'] == obs['source_ref'] and parent['origin_parent_key'] == digest(obs['source_ref'])
    view = registry_view(controller)
    assert len(view['parents']) == 1 and (not view['unavailable'])
    assert admit_campaign_parents(controller)['entries'][0]['registration_id'] == entry['registration_id']
    review(controller, tmp_path, obs['frozen_input']['file_sha256'], 'blocked', name='later')
    assert load_parent(controller, entry['registration_id'])
    view = registry_view(controller)
    assert view['parents'] and (not view['unavailable'])
    assert campaign_parent_entries(CampaignView.from_adapter(controller))[0]['status'] == 'admissible'

def test_iptm_does_not_change_parent_quality_admission(tmp_path, monkeypatch):
    (controller, target, binder) = build(tmp_path, monkeypatch)
    (_, _) = add_design(controller, target, binder, tmp_path, 'd0')
    (oid0, obs0) = complete_L(controller, tmp_path, {k: v for (k, v) in PH_P1.items() if k != 'iptm'}, 'd0')
    (_, _) = add_design(controller, target, binder, tmp_path, 'd1')
    (oid1, obs1) = complete_L(controller, tmp_path, PH_P1, 'd1')
    for obs in (obs0, obs1):
        review(controller, tmp_path, obs['frozen_input']['file_sha256'], 'clear', name=obs['obligation_id'])
    entries = {e['obligation_id']: e for e in campaign_parent_entries(CampaignView.from_adapter(controller))}
    assert entries[oid0]['status'] == entries[oid1]['status'] == 'ineligible'
    assert entries[oid0]['admission']['reasons'] == entries[oid1]['admission']['reasons']

def test_descendants_without_exact_lineage_are_not_parents(tmp_path, monkeypatch):
    (controller, target, binder) = build(tmp_path, monkeypatch)
    add_design(controller, target, binder, tmp_path, 'd0', family='proteinmpnn_redesign', parent='row_x')
    complete_L(controller, tmp_path, STRICT, 'd0')
    [entry] = campaign_parent_entries(CampaignView.from_adapter(controller))
    assert entry['lineage']['status'] == 'descendant_lineage_unsupported'
    assert entry['status'] == 'not_parent_lineage' and entry['admission'] is None and (entry['tier'] is None)
    summary = supply_summary(controller.archive, None)
    assert summary['PH_admissible_parents']['value'] == 0
    assert summary['PH_admissible_parents']['by_admission_status'] == {'not_parent_lineage': 1}

def test_supply_summary_measured_vs_unknown_roots(trimer, tmp_path):
    (controller, target, binder, obs) = trimer
    review(controller, tmp_path, obs['frozen_input']['file_sha256'], 'clear')
    unknown = supply_summary(controller.archive, None)
    assert unknown['PH_admissible_parents'] == {**unknown['PH_admissible_parents'], 'value': 1, 'status': 'measured'}
    assert unknown['PH_admissible_distinct_roots']['status'] == 'unknown'
    assert unknown['cost_gpu_h_per_new_eligible_root']['status'] == 'unknown'
    assert unknown['pilot_coverage_shortfall']['status'] == 'not_applicable'
    roots = Roots({obs['source_ref']['local_id']: 'cluster_1'})
    measured = supply_summary(controller.archive, roots)
    assert measured['PH_admissible_distinct_roots'] == {'value': 1, 'status': 'measured'}
    assert measured['pilot_coverage_shortfall']['status'] == 'not_applicable'
    cost = measured['cost_gpu_h_per_new_eligible_root']
    assert cost['status'] == 'measured' and cost['value'] == pytest.approx(controller.ledger.read()['spent_gpu_h'])
    partial = supply_summary(controller.archive, Roots({}))
    assert partial['PH_admissible_distinct_roots']['status'] == 'unknown'
    assert partial['PH_admissible_distinct_roots']['unknown_root_parents'] == 1

def test_target_frame_campaign_keeps_implicit_profile_and_single_chain(tmp_path, monkeypatch):
    (controller, target, binder) = build(tmp_path, monkeypatch, modern=False)
    (_, design) = add_design(controller, target, binder, tmp_path, 'd0')
    (_, obs) = complete_L(controller, tmp_path, STRICT, 'd0')
    review(controller, tmp_path, obs['frozen_input']['file_sha256'], 'reviewed')
    receipt = admit_campaign_parents(controller)
    assert receipt['solver_profile_id'] == 'proton_acidic_on_target_frame'
    assert receipt['entries'][0]['status'] == 'admissible'

def test_structural_controller_rejects_lane_without_its_frozen_profile(tmp_path, monkeypatch):
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'canonical_af2_binder_aligned')
    (controller, _, _) = build(tmp_path, monkeypatch)
    config = json.loads(json.dumps(controller.config))
    config['proton'].pop('solver_profile_sha256')
    with pytest.raises(ValueError, match='Explicit Proton solver profile required'):
        TrancheController(Archive(tmp_path / 'other'), target=controller.target, target_pdb=controller.target_pdb, config=config)
    config['proton']['solver_profile_sha256'] = FROZEN_SHA256['proton_acidic_on_target_frame']
    with pytest.raises(ValueError, match='does not bind the common evaluator'):
        TrancheController(Archive(tmp_path / 'third'), target=controller.target, target_pdb=controller.target_pdb, config=config)

def test_capability_drift_or_missing_plugin_is_lane_unavailable_not_an_exception(trimer, tmp_path):
    from trex.execution import campaign_runtime as runtime
    (controller, *_) = trimer
    registry = SimpleNamespace(get=lambda family: None)
    missing = runtime._proton_capability(controller, registry, {'qualification_receipt': str(tmp_path / 'absent.json'), 'qualification_sha256': digest('x')})
    assert not missing['executable'] and missing['availability'] == 'unavailable'
    assert missing['unavailable_reason'].startswith('qualification_or_runtime_drift')
    receipt = tmp_path / 'qualification.json'
    receipt.write_text(json.dumps({'schema': 'trex.method-qualification.v1', 'method_family': 'proton_pottsmpnn_redesign', 'target_profile_sha256': digest(controller.target_profile), 'evaluator_profile_sha256': digest(controller.evaluator), 'status': 'qualified', 'scope': 'fixture', 'native_parameters': {}, 'output_bound_semantics': {}, 'control_support': {}, 'solver_profile_sha256': FROZEN_SHA256[STRUCTURAL_OFF_PROFILE_ID]}))
    config = {'qualification_receipt': str(receipt), 'qualification_sha256': file_sha256(receipt)}
    absent = runtime._proton_capability(controller, registry, config)
    assert absent['unavailable_reason'].startswith('plugin_not_loaded') and absent['solver_profile_id'] == STRUCTURAL_OFF_PROFILE_ID
    data = json.loads(receipt.read_text())
    data['solver_profile_sha256'] = FROZEN_SHA256['proton_acidic_on_target_frame']
    receipt.write_text(json.dumps(data))
    config['qualification_sha256'] = file_sha256(receipt)
    wrong = runtime._proton_capability(controller, registry, config)
    assert 'another solver profile' in wrong['unavailable_reason']

def test_proton_lane_never_raises_on_corrupted_registry(trimer, tmp_path):
    from trex.execution.campaign_runtime import proton_lane
    (controller, *_) = trimer
    parents = controller.archive.root / 'proton_registry' / 'parents'
    parents.mkdir(parents=True, exist_ok=True)
    (parents / f"{digest('corrupt')}.json").write_text('{not json')
    lane = proton_lane(controller, controller.ledger.read())
    assert lane['unavailable_items'] and lane['unavailable_items'][0]['kind'] == 'parent_registration'
    assert lane['admission_snapshot_id'] and lane['supply']['PH_admissible_parents']['status'] == 'measured'
    assert lane['status'] == 'available' and lane['roots_status'] is not None

def test_plan_registration_preserves_profile_identity_without_stage_caps(trimer, tmp_path):
    import sys
    from trex.proton.contracts import execution_metadata
    from trex.proton.registry import bind_candidate, execution_contract, register_plan
    (controller, parent) = admitted(trimer, tmp_path)
    pid = parent['registration_id']
    with pytest.raises(ValueError, match='campaign profile'):
        register_plan(controller, parent_id=pid, family='H', prepared_root=prepared(controller, parent, tmp_path, 'H', profile_id='proton_acidic_on_target_frame'))
    plans = controller.archive.root / 'proton_registry' / 'plans'
    plans.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        (plans / f'{digest(i)}.json').write_text(json.dumps({'family': 'H', 'stage': 'A', 'origin_parent_key': digest(['other', i])}))
    root_h = prepared(controller, parent, tmp_path, 'H')
    assert register_plan(controller, parent_id=pid, family='H', prepared_root=root_h)
    for i in range(4):
        (plans / f'{digest(i)}.json').unlink()
    registered = register_plan(controller, parent_id=pid, family='H', prepared_root=root_h)
    assert registered['stage'] == 'A' and registered['solver_profile_id'] == STRUCTURAL_OFF_PROFILE_ID
    assert registered['normalization_diagnostics']['sha256']
    assert register_plan(controller, parent_id=pid, family='H+D', prepared_root=prepared(controller, parent, tmp_path, 'H+D'))
    python = sys.executable
    controller.config['proton'].update(python=python, python_sha256=file_sha256(__import__('pathlib').Path(python)))
    candidate = SimpleNamespace(config_delta={'center_plan_id': registered['center_plan_id'], 'max_outputs': 8}, parent_result_id=parent['local_ref']['local_id'], intent_contract={})
    contract = execution_contract(controller, candidate)
    request = contract['request']
    assert request['target_chains'] == ['A', 'B', 'C'] and request['solver_profile'] == STRUCTURAL_OFF_PROFILE_ID
    assert 'target_chain' not in request and execution_metadata(contract)['stage'] == 'A'
    bound = SimpleNamespace(**{**vars(candidate), 'intent_contract': {'proton_execution': contract}})
    assert execution_contract(controller, bound) == contract
    assert execution_metadata(contract)['stage'] == 'A' and contract['origin_parent_key'] == parent['origin_parent_key']
    view = registry_view(controller)
    assert {p['family'] for p in view['plans']} == {'H', 'H+D'} and all((p['reservation_status'] == 'available' for p in view['plans']))

def test_mixed_plan_registration_and_reload_need_no_stage_A_or_tau(trimer, tmp_path, monkeypatch):
    from trex.proton.registry import load_plan, register_plan
    (controller, parent) = admitted(trimer, tmp_path)
    registered = register_plan(controller, parent_id=parent['registration_id'], family='H+D', prepared_root=prepared(controller, parent, tmp_path, 'H+D'))
    assert registered['stage'] == 'B' and 'stage_b_gate' not in registered
    assert load_plan(controller, registered['center_plan_id'])[0]['stage'] == 'B'

def test_project_continues_planning_when_ph_lane_is_unavailable(campaign, monkeypatch):
    from trex.tests.fixtures.selected_goals import unavailable_proton
    unavailable_proton(monkeypatch, campaign[0])
    from trex.execution import campaign_runtime as runtime
    (adapter, evidence) = campaign
    adapter.config['proton'] = {'limits': {'gpu_h': 1.0}, 'L_cpu_threads': 4}
    parents = adapter.archive.root / 'proton_registry' / 'parents'
    parents.mkdir(parents=True, exist_ok=True)
    (parents / f"{digest('broken')}.json").write_text('{corrupt')
    context = runtime.project(adapter, evidence)
    supply = context['parent_supply']
    assert supply['unavailable_registry_items'][0]['kind'] == 'parent_registration'
    assert 'no_method_qualification_receipt_configured' in supply['lane_reasons']
    assert supply['pilot_budget']['status'] == 'unknown'
    assert supply['admission_detail_ref']['kind'] == 'receipt'
    assert any(('pH redesign lane' in b for b in context['decision_focus']['bottlenecks']))
    assert context['capabilities']['proteinmpnn_redesign']['executable']


def test_historical_ph_p1_qualification_does_not_gate_configured_parent_floor(tmp_path, monkeypatch):
    (controller, target, binder) = build(tmp_path, monkeypatch)
    add_design(controller, target, binder, tmp_path, 'd0')
    (_, obs) = complete_L(controller, tmp_path, PH_P1, 'd0')
    review(controller, tmp_path, obs['frozen_input']['file_sha256'], 'clear')
    evidence = tmp_path / 'panel.txt'
    evidence.write_text('PH-P1 scope/control panel review')

    def qualification(evaluator):
        from trex.proton.ph_p1_qualification import GENERATOR
        path = tmp_path / f'ph_p1_{evaluator[:8]}.json'
        body = {'schema': 'trex.ph-scope-qualification.v1', 'generator': GENERATOR, 'fixture_only': False, 'status': 'provisionally_qualified_for_bounded_pilot', 'evaluator_profile_sha256': evaluator, 'target_profile_sha256': digest(controller.target_profile), 'observation_profile': 'canonical_af2_binder_aligned', 'controls': [{'name': 'public_control', 'role': 'positive_control', 'sequence': 'ACDEFGHIKL', 'molecule_key': digest('public_control')}], 'receipt_files': {str(evidence): file_sha256(evidence)}}
        path.write_text(json.dumps({**body, 'receipt_id': digest(body)}))
        return {'path': str(path), 'sha256': file_sha256(path)}
    controller.config['proton']['ph_p1_qualification'] = qualification(digest('another_evaluator'))
    [entry] = campaign_parent_entries(CampaignView.from_adapter(controller))
    assert entry['status'] == 'ineligible'
    controller.config['proton']['ph_p1_qualification'] = qualification(digest(controller.evaluator))
    assert campaign_parent_entries(CampaignView.from_adapter(controller))[0]['status'] == 'ineligible'
    controller.config['proton']['parent_criteria'] = {'plddt_min': 80.0, 'ipae_max_A': 13.0, 'binder_ca_rmsd_max_A': 2.5}
    [entry] = admit_campaign_parents(controller)['entries']
    assert entry['status'] == 'admissible'
    evidence.write_text('edited after qualification')
    assert load_parent(controller, entry['registration_id'])

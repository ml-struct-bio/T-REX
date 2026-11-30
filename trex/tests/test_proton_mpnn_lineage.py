from trex.evaluation_policy import record_binding
"""Strict MPNN support preserves root provenance and the child's own evidence."""
from trex.schemas import ActionCandidate
from dataclasses import replace
from types import SimpleNamespace
import pytest
from trex.identity import RecordRef, digest
from trex.schemas import to_jsonable
from trex.proton import cache
from trex.proton.registry import CampaignView, _lineage, admit_campaign_parents, campaign_parent_entries, load_parent
from trex.tests.fixtures.proton_auto_admission import build, add_design, complete_L, review, STRICT, PH_P1, Roots

def child_case(tmp_path, monkeypatch, *, metrics=STRICT, canonical_parent=True):
    (controller, target, binder) = build(tmp_path, monkeypatch)
    (root, _) = add_design(controller, target, binder, tmp_path, 'd0')
    (_, root_obs) = complete_L(controller, tmp_path, PH_P1, 'd0')
    root_obs = controller.ledger.read()['obligations'][root_obs['obligation_id']]
    parent_ref = root_obs['receipt_ref'] if canonical_parent else root_obs['source_ref']
    (child, _) = add_design(controller, target, binder, tmp_path, 'd1', family='proteinmpnn_redesign', parent=parent_ref['local_id'], parent_ref=parent_ref)
    (_, obs) = complete_L(controller, tmp_path, metrics, 'd1')
    return (controller, root, child, root_obs, obs)

@pytest.mark.parametrize('canonical_parent', [False, True])
def test_strict_child_registration_preserves_own_identity_and_actual_root(tmp_path, monkeypatch, canonical_parent):
    (controller, root, child, root_obs, obs) = child_case(tmp_path, monkeypatch, canonical_parent=canonical_parent)
    view = CampaignView.from_adapter(controller)
    roots = Roots({root.result_id: 'cluster_of_root'})
    entry = next((e for e in campaign_parent_entries(view, roots) if e['local_ref']['local_id'] == child.result_id))
    assert entry['tier'] == 'PH-P0' and entry['status'] == 'admissible'
    assert entry['root_cluster'] == 'cluster_of_root'
    assert entry['lineage_root_ref'] == root_obs['source_ref']
    review(controller, tmp_path, obs['frozen_input']['file_sha256'], 'clear')
    entry = next((e for e in admit_campaign_parents(controller, roots)['entries'] if e['local_ref']['local_id'] == child.result_id))
    parent = load_parent(controller, entry['registration_id'])
    assert parent['root_ref'] == root_obs['source_ref']
    assert parent['origin_parent_key'] == digest(obs['source_ref'])
    assert parent['local_ref'] == obs['source_ref']
    assert parent['frozen_parent']['sha256'] == obs['frozen_input']['file_sha256']
    assert parent['frozen_parent']['sha256'] != root_obs['frozen_input']['file_sha256']
    original = cache.result_index(controller.archive)
    changed = {**original, root.result_id: [replace(root, metrics={'changed': 1})]}
    with pytest.raises(ValueError, match='ancestry'):
        load_parent(controller, entry['registration_id'], index=changed)

def test_non_strict_child_cannot_use_legacy_ph_p1_admission(tmp_path, monkeypatch):
    (controller, root, child, root_obs, obs) = child_case(tmp_path, monkeypatch, metrics=PH_P1)
    review(controller, tmp_path, obs['frozen_input']['file_sha256'], 'clear')
    entry = next((e for e in campaign_parent_entries(CampaignView.from_adapter(controller)) if e['local_ref']['local_id'] == child.result_id))
    assert entry['tier'] == 'PH-P3' and entry['status'] == 'ineligible'
    assert 'parent_plddt_below_min' in entry['admission']['reasons']

@pytest.mark.parametrize('damage', [None, 'missing_ref', 'wrong_hash', 'proton'])
def test_mixed_arcrefine_mpnn_ancestry_is_verified_not_inferred(tmp_path, monkeypatch, damage):
    (controller, root, child, root_obs, obs) = child_case(tmp_path, monkeypatch)
    view = CampaignView.from_adapter(controller)
    candidates = cache.candidate_index(controller.archive).copy()
    rows = cache.result_index(controller.archive).copy()
    previous = view.ledger_state['obligations'][obs['obligation_id']]['receipt_ref']
    child_launch = candidates[child.parent_ids[0]]
    arc_launch = replace(child_launch, candidate_id='cand_arc', method_family='arcrefine', parent_result_id=previous['local_id'], intent_contract={'execution_parent_ref': previous})
    arc = replace(child, result_id='row_arc', parent_ids=['cand_arc'], method_family='arcrefine')
    if damage == 'proton':
        arc = replace(arc, method_family='proton_pottsmpnn_redesign')
        arc_launch = replace(arc_launch, method_family=arc.method_family)
    arc_ref = RecordRef(view.origin, 'result', arc.result_id, digest(to_jsonable(arc))).to_dict()
    final = replace(child, result_id='row_final', parent_ids=['cand_final'])
    candidates['cand_final'] = replace(child_launch, candidate_id='cand_final', parent_result_id=arc.result_id, intent_contract={'execution_parent_ref': arc_ref})
    if damage in {'missing_ref', 'wrong_hash'}:
        contract = dict(arc_launch.intent_contract)
        if damage == 'missing_ref':
            contract.pop('execution_parent_ref')
        else:
            contract['execution_parent_ref'] = {**contract['execution_parent_ref'], 'row_sha256': '0' * 64}
        arc_launch = replace(arc_launch, intent_contract=contract)
    candidates['cand_arc'] = arc_launch
    (rows[arc.result_id], rows[final.result_id]) = ([arc], [final])
    lineage = _lineage(view, final, candidates, rows)
    if damage in {'missing_ref', 'wrong_hash'}:
        assert lineage['status'] == 'descendant_lineage_unsupported'
        return
    assert lineage['status'] == 'campaign_design_descendant'
    assert lineage['root_ref'] == root_obs['source_ref']
    assert arc.result_id in {r['local_id'] for r in lineage['ancestor_refs']}

@pytest.mark.parametrize('separate_reference', [False, True])
@pytest.mark.parametrize('full_atom', [False, True])
def test_threaded_child_uses_its_own_af2_pose_and_keeps_paired_contract(tmp_path, monkeypatch, separate_reference, full_atom):
    import time
    from trex.af2_observation import file_sha256
    from trex.schemas import ActionCandidate, ResultRecord
    from trex.tests.fixtures.proton_encoding_prediction_context import _parent_with_L, write, report_for, BINDER, TARGET
    from trex.proton import encoding
    from trex.proton.registry import stage_cap_check
    (controller, root_frozen, root_prediction) = _parent_with_L(tmp_path, monkeypatch, family='rfdiffusion3')
    state = controller.ledger.read()
    root_obs = next(iter(state['obligations'].values()))
    parent_ref = root_obs['receipt_ref']
    residues = [('D', 1, 'ARG', (0.0, 5.0, 0.0))] + BINDER[1:]
    design = write(tmp_path / 'mpnn.pdb', TARGET + residues, backbone_only_chain=None if full_atom else 'D')
    prediction = write(tmp_path / 'mpnn_prediction.pdb', TARGET + residues, shift=0.9)
    candidate = ActionCandidate(candidate_id='cand_mpnn', parent_result_id=parent_ref['local_id'], method_family='proteinmpnn_redesign', config_delta={'resource_lease': {'max_worker_gpu_h': 0.1, 'lease_expires_at': time.time() + 600}}, intent_contract={'execution_parent_ref': parent_ref}, hypothesis_refs=[])
    controller.archive.append(candidate)
    controller.reserve_candidates([candidate], request_id='mpnn_wave')
    child = ResultRecord('mpnn_child', [candidate.candidate_id], 'trimer_fixture', 'proteinmpnn_redesign',  {},   0.001, 'ok', {'final_emission_ordinal': '0'}, {'pdb_path': str(design), **({'metric_reference_pdb': str(root_prediction)} if separate_reference else {})})
    controller.archive.append(child)
    controller.observe_generation(candidate, cumulative_gpu_h=0.001, final=True)
    state = controller.ledger.read()
    (oid, obs) = next(((k, v) for (k, v) in state['obligations'].items() if v['status'] == 'queued'))
    frozen = obs['frozen_input']
    (report, report_sha) = report_for(tmp_path, frozen['file_sha256'], prediction, name='mpnn')
    if separate_reference:
        import json
        payload = json.loads(report.read_text())
        payload['execution_input']['metric_reference_sha256'] = frozen['reference_sha256']
        payload['metric_audit']['metric_reference_sha256'] = frozen['reference_sha256']
        report.write_text(json.dumps(payload))
        report_sha = file_sha256(report)
    controller.ledger.claim_evaluation(oid, token='mpnn_L')
    row = ResultRecord('mpnn_L', [f'tranche_L_{oid}_a1'], 'trimer_fixture', 'structure_refilter',  STRICT,   0.001, 'ok', {**record_binding(controller.evaluation_policy), 'evaluation_status': 'complete', 'observation_profile': controller.observation_profile, 'canonical_primary': 'true', 'molecule_key': obs['molecule_key'], 'scoring_protocol_status': 'verified'}, {'af2_report_path': str(report), 'af2_report_sha256': report_sha})
    controller.archive.append(row)
    controller.ledger.finish_evaluation(oid, token='mpnn_L', cumulative_gpu_h=0.001, receipt_ref=RecordRef(controller.origin, 'result', row.result_id, digest(to_jsonable(row))).to_dict(), evaluation_key=digest('mpnn_L'))
    review(controller, tmp_path, frozen['file_sha256'], 'clear', name='mpnn')
    if separate_reference:
        from pathlib import Path
        reference_path = Path(frozen['reference_path'])
        unchanged_reference = reference_path.read_bytes()
        reference_path.write_text('changed reference before admission')
        rejected = next((e for e in admit_campaign_parents(controller)['entries'] if e['local_ref']['local_id'] == child.result_id))
        assert rejected['status'] == 'incomplete'
        assert any(('metric reference changed' in detail for detail in rejected['details']))
        reference_path.write_bytes(unchanged_reference)
    entry = next((e for e in admit_campaign_parents(controller)['entries'] if e['local_ref']['local_id'] == child.result_id))
    assert entry['status'] == 'admissible', entry
    parent = load_parent(controller, entry['registration_id'])
    if full_atom:
        assert 'encoding_context' not in parent
        assert encoding.request_fields(parent.get('encoding_context')) == {}
    else:
        assert parent['encoding_context']['profile_id'] == encoding.AF2_PREDICTION
        assert parent['encoding_context']['pose']['sha256'] == file_sha256(prediction)
        assert parent['encoding_context']['pose']['sha256'] != file_sha256(root_prediction)
        assert parent['encoding_context']['metric_reference_sha256'] == frozen['file_sha256']
    assert parent['root_ref'] == root_obs['source_ref']
    if separate_reference:
        reference = parent['canonical_L_metric_reference'] if full_atom else parent['encoding_context']['canonical_L_metric_reference']
        assert reference['sha256'] == frozen['reference_sha256'] != frozen['file_sha256']
        from pathlib import Path
        Path(reference['path']).write_text('changed reference')
        with pytest.raises(ValueError, match='metric reference changed'):
            load_parent(controller, entry['registration_id'])
    cap = stage_cap_check([{'origin_parent_key': parent['origin_parent_key'], 'family': 'H', 'stage': 'A'}], parent_key=parent['origin_parent_key'], family='H')
    assert cap['allowed']

@pytest.mark.parametrize('damage', ['missing_ref', 'foreign', 'wrong_hash', 'duplicate_row', 'wrong_target', 'cycle', 'proton_ancestor', 'imported_root', 'missing_receipt', 'ambiguous_receipt'])
def test_unsupported_or_unverified_ancestry_never_inherits_root_authority(tmp_path, monkeypatch, damage):
    (controller, root, child, root_obs, obs) = child_case(tmp_path, monkeypatch)
    view = CampaignView.from_adapter(controller)
    rows = cache.result_index(controller.archive).copy()
    candidates = cache.candidate_index(controller.archive).copy()
    launch = candidates[child.parent_ids[0]]
    parent_ref = dict(launch.intent_contract['execution_parent_ref'])
    if damage == 'missing_ref':
        launch = replace(launch, intent_contract={})
    elif damage in {'foreign', 'wrong_hash', 'cycle'}:
        if damage == 'foreign':
            parent_ref['archive_id'] = 'another'
        if damage == 'wrong_hash':
            parent_ref['row_sha256'] = '0' * 64
        if damage == 'cycle':
            parent_ref = RecordRef(view.origin, 'result', child.result_id, digest(to_jsonable(child))).to_dict()
        launch = replace(launch, parent_result_id=parent_ref['local_id'], intent_contract={'execution_parent_ref': parent_ref})
    elif damage == 'duplicate_row':
        rows[root.result_id] = [root, root]
    elif damage == 'wrong_target':
        rows[root.result_id] = [replace(root, target_id='foreign_target')]
    elif damage == 'imported_root':
        rows[root.result_id] = [replace(root, bins={**root.bins, 'imported_native_root': True})]
    elif damage == 'proton_ancestor':
        proton = replace(root, method_family='proton_pottsmpnn_redesign')
        rows[root.result_id] = [proton]
        view.ledger_state['obligations'][root_obs['obligation_id']]['source_ref'] = RecordRef(view.origin, 'result', root.result_id, digest(to_jsonable(proton))).to_dict()
    elif damage == 'missing_receipt':
        view.ledger_state['obligations'].pop(root_obs['obligation_id'])
    elif damage == 'ambiguous_receipt':
        view.ledger_state['obligations']['duplicate'] = root_obs
    candidates[launch.candidate_id] = launch
    assert _lineage(view, child, candidates, rows)['status'] == 'descendant_lineage_unsupported'

"""Configurable parent quality and exact lineage after campaign restriction removal."""
from dataclasses import replace
import pytest
from trex.proton import cache
from trex.proton.registry import CampaignView, campaign_parent_entries, admit_campaign_parents, load_parent, _lineage
from trex.tests.fixtures.proton_auto_admission import build, add_design, complete_L, STRICT

def parent_entry(controller):
    return campaign_parent_entries(CampaignView.from_adapter(controller))[-1]


def test_strict_parent_needs_only_three_quality_axes(tmp_path, monkeypatch):
    controller, target, binder = build(tmp_path, monkeypatch)
    add_design(controller, target, binder, tmp_path, 'd0')
    complete_L(controller, tmp_path, {k:v for k,v in STRICT.items() if k != 'iptm'}, 'd0')
    entry = parent_entry(controller)
    assert entry['status'] == 'admissible', entry
    registered = admit_campaign_parents(controller)['entries'][0]
    assert load_parent(controller, registered['registration_id'])['admission']['status'] == 'admissible'


def test_parent_thresholds_are_independent_and_apply_on_reload(tmp_path, monkeypatch):
    controller, target, binder = build(tmp_path, monkeypatch)
    add_design(controller, target, binder, tmp_path, 'd0')
    metrics = {'pLDDT':79., 'iPAE':8/31, 'binder_scRMSD':2.1}
    complete_L(controller, tmp_path, metrics, 'd0')
    assert parent_entry(controller)['status'] == 'ineligible'
    controller.config['proton']['parent_criteria'] = {
        'plddt_min':75., 'ipae_max_A':9., 'binder_ca_rmsd_max_A':2.5}
    entry = admit_campaign_parents(controller)['entries'][0]
    assert entry['status'] == 'admissible', entry
    assert load_parent(controller, entry['registration_id'])['admission']['canonical_strict'] is False
    from trex.execution.campaign_runtime import proton_lane, ph_p1_qualification_view
    lane = proton_lane(controller, controller.ledger.read(), root_map=(None, 'fixture'))
    assert lane['admissions'][0]['tier'] == 'PH-configured'
    assert ph_p1_qualification_view(controller, controller.ledger.read(), lane)['status'] == 'not_required'
    from trex.success_criteria import is_strict_success
    assert not is_strict_success(metrics)
    controller.config['proton']['parent_criteria'] = {'plddt_min':90.}
    with pytest.raises(ValueError, match='criteria|admission'):
        load_parent(controller, entry['registration_id'])


@pytest.mark.parametrize('family', ['arcrefine', 'proton_pottsmpnn_redesign', 'future_redesigner'])
def test_lineage_has_no_redesigner_allowlist(tmp_path, monkeypatch, family):
    from trex.identity import RecordRef, digest
    from trex.schemas import to_jsonable
    controller, target, binder = build(tmp_path, monkeypatch)
    root, _ = add_design(controller, target, binder, tmp_path, 'd0')
    _, obs = complete_L(controller, tmp_path, STRICT, 'd0')
    root_ref = controller.ledger.read()['obligations'][obs['obligation_id']]['source_ref']
    candidates = cache.candidate_index(controller.archive).copy()
    launch = replace(candidates['cand_d0'], candidate_id='child_launch', method_family=family,
                     parent_result_id=root.result_id, intent_contract={'execution_parent_ref':root_ref})
    child = replace(root, result_id='child', method_family=family, parent_ids=[launch.candidate_id])
    rows = {**cache.result_index(controller.archive), child.result_id:[child]}
    candidates[launch.candidate_id] = launch
    view = CampaignView.from_adapter(controller)
    lineage = _lineage(view, child, candidates, rows)
    assert lineage['status'] == 'campaign_design_descendant', lineage
    assert lineage['root_ref'] == root_ref
    candidates[launch.candidate_id] = replace(launch, intent_contract={'execution_parent_ref':{
        **root_ref, 'row_sha256':'0'*64}})
    assert _lineage(view, child, candidates, rows)['status'] == 'descendant_lineage_unsupported'


@pytest.mark.parametrize('changes,eligible', [({},True), ({'pLDDT':89.99},False),
    ({'iPAE':7.01/31},False), ({'scRMSD':1.5},False), ({'iPAE':None},False)])
def test_parent_default_exact_boundaries(changes, eligible):
    from trex.proton.parent_policy import classify
    from trex.tests.fixtures.proton_admission import COMMON
    row = classify(metrics={'pLDDT':90., 'iPAE':7/31, 'scRMSD':1.499, **changes},
                   common=COMMON, config={}, observation_profile='canonical_af2_binder_aligned')
    assert (row['status'] == 'admissible') is eligible


def test_geometry_cannot_retire_current_parent_plan(tmp_path, monkeypatch):
    from trex.proton.registry import _parent_confirmed_blocked
    from trex.tests.fixtures.proton_auto_admission import review
    controller, target, binder = build(tmp_path, monkeypatch)
    add_design(controller, target, binder, tmp_path, 'd0')
    _, obs = complete_L(controller, tmp_path, STRICT, 'd0')
    [entry] = admit_campaign_parents(controller)['entries']
    review(controller, tmp_path, obs['frozen_input']['file_sha256'], 'blocked')
    controller.config['proton']['parent_criteria'] = {'plddt_min': 99.}
    with pytest.raises(ValueError, match='criteria or admission changed'):
        load_parent(controller, entry['registration_id'])
    assert not _parent_confirmed_blocked(controller, {'parent_id': entry['registration_id']})

"""Backbone-only RFD3/PXDesign parents are Potts-encoded on their canonical-L AF2 prediction.

Failure boundaries: the prediction context is a distinct, versioned context (plan, comparison group,
receipts, registration); the scRMSD/metric reference and the child backbone stay the frozen design
pose; any other pose (another molecule, a changed or unbound prediction, another chain map, a
backbone-only prediction) is rejected; full-atom families never fall back to a prediction.
Encoding the backbone-only design itself would fail admission with "Incomplete heavy atoms".
"""
from __future__ import annotations
from trex.schemas import ActionCandidate
import json
import time
import numpy as np
import pytest
from trex.af2_observation import file_sha256
from trex.identity import digest
from trex.evaluation_policy import record_binding
from trex.proton import encoding
from trex.proton.registry import CampaignView, admit_campaign_parents, campaign_parent_entries, load_parent, register_plan
from trex.proton.structures import read_parent, child_input
from trex.tests.fixtures.proton_auto_admission import STRICT, build, review
from trex.tests.fixtures.proton_multichain import SIDE, atom
from trex.tests.fixtures.proton_encoding_prediction_context import (  # noqa: F401
    SIDE,
    CHAIN_MAP,
    BINDER,
    write,
    report_for,
    poses,
    TARGET,
    _parent_with_L,
    _prepared,
    _d40_outputs,
)


def test_backbone_only_parent_gets_the_versioned_prediction_context(tmp_path):
    (design, prediction) = poses(tmp_path, TARGET)
    sha = file_sha256(design)
    with pytest.raises(ValueError, match='Incomplete heavy atoms'):
        read_parent(design, 'D', ('A', 'B', 'C'))
    (report, report_sha) = report_for(tmp_path, sha, prediction)
    for family in ('rfdiffusion3', 'pxdesign', 'proteinmpnn_redesign'):
        context = encoding.resolve(design, sha, CHAIN_MAP, family=family, L_report_path=report, L_report_sha256=report_sha)
        assert context['profile_id'] == encoding.AF2_PREDICTION and context['decision'] == 'canonical_L_prediction_encoding'
        assert context['pose']['sha256'] == file_sha256(prediction) and context['pose']['kind'] == 'canonical_L_af2_prediction'
        assert context['metric_reference_sha256'] == sha and context['design_pose']['sha256'] == sha
        assert context['child_input_basis'] == 'frozen_design_pose_backbone'
    fields = encoding.request_fields(context)
    assert fields == {'encoding_context_profile': encoding.AF2_PREDICTION, 'encoding_pose_pdb': str(prediction), 'encoding_pose_sha256': file_sha256(prediction)}
    assert encoding.from_request(fields)['pose_sha256'] == file_sha256(prediction)
    full = write(tmp_path / 'design_full.pdb', TARGET + BINDER)
    assert encoding.resolve(full, file_sha256(full), CHAIN_MAP, family='rfdiffusion3', L_report_path=None, L_report_sha256=None)['profile_id'] == encoding.DESIGN_POSE
    assert encoding.request_fields(encoding.design_pose_context(full, file_sha256(full))) == {}

def test_backbone_encoding_is_based_on_input_not_generator_name(tmp_path):
    (design, prediction) = poses(tmp_path, TARGET)
    (report, report_sha) = report_for(tmp_path, file_sha256(design), prediction)
    for family in ('complexa_beam', 'complexa_mcts', 'esmfold2_design', 'proton_pottsmpnn_redesign'):
        assert encoding.resolve(design, file_sha256(design), CHAIN_MAP, family=family, L_report_path=report, L_report_sha256=report_sha)['profile_id'] == encoding.AF2_PREDICTION

@pytest.mark.parametrize('case,match', [('other_molecule', 'sequences differ'), ('prediction_changed', 'differs from its canonical L report'), ('other_design', 'not the canonical L of this frozen design'), ('other_chain_map', 'chain map differs'), ('backbone_prediction', 'not a complete full-atom pose'), ('no_report', 'needs its canonical L report')])
def test_wrong_encoding_pose_is_rejected(tmp_path, case, match):
    (design, prediction) = poses(tmp_path, TARGET)
    sha = file_sha256(design)
    kwargs = {}
    if case == 'other_molecule':
        prediction = write(tmp_path / 'other.pdb', TARGET + [('D', 1, 'ARG', (0.0, 5.0, 0.0))] + BINDER[1:], shift=0.7)
    if case == 'backbone_prediction':
        prediction = write(tmp_path / 'bb_pred.pdb', TARGET + BINDER, backbone_only_chain='D', shift=0.7)
    if case == 'other_chain_map':
        kwargs['chain_map'] = {'binder_chain': 'E', 'target_chains': ['A', 'B', 'C']}
    (report, report_sha) = report_for(tmp_path, digest('another design') if case == 'other_design' else sha, prediction, **kwargs)
    if case == 'prediction_changed':
        write(prediction, TARGET + BINDER, shift=2.0)
    if case == 'no_report':
        (report, report_sha) = (None, None)
    with pytest.raises(encoding.WrongEncodingPose, match=match):
        encoding.resolve(design, sha, CHAIN_MAP, family='rfdiffusion3', L_report_path=report, L_report_sha256=report_sha)

def test_child_backbone_and_reference_stay_the_design_pose(tmp_path):
    (design, prediction) = poses(tmp_path, TARGET)
    design_parent = read_parent(design, 'D', ('A', 'B', 'C'), require_sidechains=False)
    receipt = child_input(design_parent, 'D', 'RDG', tmp_path / 'child.pdb')
    assert receipt['metric_reference_sha256'] == file_sha256(design)
    child = read_parent(tmp_path / 'child.pdb', 'D', ('A', 'B', 'C'), require_sidechains=False)
    for (before, after) in zip(design_parent['chains']['D'], child['chains']['D']):
        assert all((np.array_equal(before['atoms'][a], after['atoms'][a]) for a in ('N', 'CA', 'C', 'O')))
    predicted = read_parent(prediction, 'D', ('A', 'B', 'C'))
    assert not np.array_equal(predicted['chains']['D'][0]['atoms']['CA'], child['chains']['D'][0]['atoms']['CA'])

def test_rfd3_backbone_parent_is_admitted_with_the_prediction_context(tmp_path, monkeypatch):
    (controller, frozen, prediction) = _parent_with_L(tmp_path, monkeypatch, family='rfdiffusion3')
    receipt = admit_campaign_parents(controller)
    [entry] = receipt['entries']
    assert entry['status'] == 'admissible', entry['details']
    assert entry['encoding_context'] == {'profile_id': encoding.AF2_PREDICTION, 'pose_sha256': file_sha256(prediction)}
    parent = load_parent(controller, entry['registration_id'])
    context = parent['encoding_context']
    assert context['profile_id'] == encoding.AF2_PREDICTION and context['pose']['sha256'] == file_sha256(prediction)
    assert parent['frozen_parent']['sha256'] == frozen['file_sha256'] == context['metric_reference_sha256']
    assert encoding.matches_registration(encoding.from_request(encoding.request_fields(context)), parent)
    assert not encoding.matches_registration(None, parent)
    write(prediction, [(c, n, name, (60.0 * i + 3.8 * (n - 1), 0.0, 0.0)) for (i, c) in enumerate('ABC') for (n, name) in ((1, 'ALA'), (2, 'GLY'))] + BINDER, shift=3.0)
    with pytest.raises(ValueError, match='encoding pose changed'):
        load_parent(controller, entry['registration_id'])
    [after] = campaign_parent_entries(CampaignView.from_adapter(controller))
    assert after['status'] != 'admissible' and any(('encoding pose changed' in d or 'canonical L report' in d for d in after['details']))

def test_full_atom_parent_registration_keeps_its_historical_identity(tmp_path, monkeypatch):
    (controller, frozen, _) = _parent_with_L(tmp_path, monkeypatch, family='complexa_beam', backbone_only=False)
    [entry] = admit_campaign_parents(controller)['entries']
    assert entry['status'] == 'admissible'
    assert entry['encoding_context']['profile_id'] == encoding.DESIGN_POSE
    parent = load_parent(controller, entry['registration_id'])
    assert 'encoding_context' not in parent
    assert encoding.request_fields(parent.get('encoding_context')) == {}
    (controller2, _, _) = _parent_with_L(tmp_path / 'bb', monkeypatch, family='complexa_beam')
    [accepted] = campaign_parent_entries(CampaignView.from_adapter(controller2))
    assert accepted['status'] == 'admissible'
    assert accepted['encoding_context']['profile_id'] == encoding.AF2_PREDICTION

def test_prediction_context_never_shares_a_comparison_group_and_plans_bind_the_pose(tmp_path, monkeypatch):
    (controller, frozen, prediction) = _parent_with_L(tmp_path, monkeypatch, family='rfdiffusion3')
    [entry] = admit_campaign_parents(controller)['entries']
    parent = load_parent(controller, entry['registration_id'])
    good = {'profile_id': encoding.AF2_PREDICTION, 'decision': encoding.DECISION, 'encoding_pose_sha256': file_sha256(prediction), 'design_pose_sha256': frozen['file_sha256'], 'metric_reference_sha256': frozen['file_sha256'], 'child_input_basis': 'frozen_design_pose_backbone'}
    (root, design_plan) = _prepared(controller, parent, tmp_path, 'H', None)
    with pytest.raises(ValueError, match='encoding context differs'):
        register_plan(controller, parent_id=entry['registration_id'], prepared_root=root, family='H')
    (root, _) = _prepared(controller, parent, tmp_path / 'wrong', 'H', {**good, 'encoding_pose_sha256': digest('x')})
    with pytest.raises(ValueError, match='another pose'):
        register_plan(controller, parent_id=entry['registration_id'], prepared_root=root, family='H')
    (root, plan) = _prepared(controller, parent, tmp_path / 'ok', 'H', good)
    registered = register_plan(controller, parent_id=entry['registration_id'], prepared_root=root, family='H')
    assert plan['encoding_context']['profile_id'] == encoding.AF2_PREDICTION
    assert plan['encoding_context']['metric_reference_sha256'] == frozen['file_sha256']
    assert registered['comparison_group_id'] == plan['comparison_group_id'] != design_plan['comparison_group_id']
    assert 'encoding_context' not in design_plan

def test_output_reader_accepts_children_on_the_design_backbone_and_rejects_inconsistent_contexts(tmp_path):
    from trex.proton.outputs import read_outputs
    (root, design) = _d40_outputs(tmp_path / 'ok')
    result = read_outputs(root)
    assert result['native_terminal_complete'] == 8
    assert all((row['metric_reference_pdb'] == str(design) for row in result['endpoints']))
    for (kwargs, match) in (({'drop_context': True}, 'differs from the request'), ({'drop_request_fields': True}, 'without its request fields'), ({'drop_plan_context': True}, 'Paired plan encoding context differs')):
        (root, _) = _d40_outputs(tmp_path / next(iter(kwargs)), **kwargs)
        with pytest.raises(ValueError, match=match):
            read_outputs(root)

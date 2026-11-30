"""A new target selects the existing native direction, not another target's assay."""
import pytest

from trex.identity import digest
from trex.proton import profiles


@pytest.mark.parametrize('on', [True, False])
def test_common_profile_reuses_native_solver_and_binds_common_evaluator(on):
    pid = profiles.STRUCTURAL_ON_PROFILE_ID if on else profiles.STRUCTURAL_OFF_PROFILE_ID
    value = profiles.profile(pid)
    original = profiles.profile(profiles.ACIDIC_ON_PROFILE_ID if on else profiles.STRUCTURAL_OFF_PROFILE_ID)
    for key in ('criteria', 'lambdas', 'solver_seeds', 'family_tokens', 'upstream'):
        assert value[key] == original[key]
    assert value['observation_profiles'] == ['canonical_af2_binder_aligned']
    assert 'assay_states' not in value
    assert profiles.campaign_profile('canonical_af2_binder_aligned', {'solver_profile_sha256': digest(value)}) == value
    request = profiles.request_fields(value, ['X', 'Y'])
    assert profiles.request_profile(request) == (value, ('X', 'Y'))


def test_common_profile_does_not_guess_direction_or_relabel_another_profile():
    with pytest.raises(ValueError):
        profiles.campaign_profile('canonical_af2_binder_aligned', {})
    with pytest.raises(ValueError):
        profiles.campaign_profile('canonical_af2_binder_aligned', {
            'solver_profile_sha256': profiles.FROZEN_SHA256[profiles.ACIDIC_ON_PROFILE_ID]})


def test_common_parent_registry_reopens_same_profile_without_geometry_gate(tmp_path, monkeypatch):
    import copy
    from trex.archive import Archive
    from trex.execution.tranche_controller import TrancheController
    from trex.proton.geometry_admission import COMMON_POLICY
    from trex.proton.registry import admit_campaign_parents, load_parent
    from trex.tests.fixtures.proton_auto_admission import build, add_design, complete_L, review, STRICT
    setup = tmp_path / 'setup'
    setup.mkdir()
    old, target, binder = build(setup, monkeypatch, modern=False)
    config = copy.deepcopy(old.config)
    config['observation_profile'] = 'canonical_af2_binder_aligned'
    from trex.evaluation_policy import resolve
    config['resolved_evaluation_policy'] = resolve(config['observation_profile']).document()
    config['proton'].update(geometry_admission_policy=COMMON_POLICY,
        solver_profile_sha256=profiles.FROZEN_SHA256[profiles.STRUCTURAL_OFF_PROFILE_ID])
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE', 'canonical_af2_binder_aligned')
    controller = TrancheController(Archive(tmp_path / 'common'), target=old.target,
                                  target_pdb=old.target_pdb, config=config)
    controller.ledger.qualify_evaluator(receipt_sha256=digest('fixture'), healthy=True)
    add_design(controller, target, binder, tmp_path, 'd0')
    _, observation = complete_L(controller, tmp_path, STRICT, 'd0')
    [entry] = admit_campaign_parents(controller)['entries']
    assert entry['status'] == 'admissible'
    review(controller, tmp_path, observation['frozen_input']['file_sha256'], 'clear')
    [entry] = admit_campaign_parents(controller)['entries']
    assert entry['status'] == 'admissible'
    reopened = TrancheController(controller.archive, target=old.target, target_pdb=old.target_pdb, config=config)
    parent = load_parent(reopened, entry['registration_id'])
    assert parent['solver_profile_id'] == profiles.STRUCTURAL_OFF_PROFILE_ID
    assert parent['admission']['parent_criteria']['plddt_min'] == 90.
    assert parent['chain_map']['target_chains'] == ['A']

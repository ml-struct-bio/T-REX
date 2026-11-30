"""Close interface contacts alone must not prevent pH parent admission."""
import copy

import pytest

from trex.observations import geometry, protocols
from trex.proton.geometry_admission import apply_policy
from trex.tests.fixtures.proton_exploratory_geometry import admission


@pytest.mark.parametrize('profile', ['c3_homotrimer_geometry_rules_v1', 'structural_geometry_rules_v1'])
def test_close_contacts_do_not_require_a_review_or_exploratory_waiver(profile):
    # Close heavy-atom contacts alone do not hold a strict parent. The input keeps
    # overlap counts to exercise data that carries them.
    flags = {'configured_cleft_engaged': True, 'trimer_overlap_totals': {
        'heavy_atom_pairs_below_2.0A': 0, 'heavy_atom_pairs_below_3.0A': 12},
        'missing_region_min_distance_A': 25., 'full_context': {'status': 'complete'}}
    status, reason = geometry._rule_status({key: copy.deepcopy(flags) for key in
        ('frozen_design_input', 'canonical_L_prediction')}, protocols.geometry_rule_profile(profile))
    assert status == 'clear', reason
    parent = admission(common={'geometry_status': status})
    out = apply_policy(parent, {'status': status}, config={
        'observation_profile': 'canonical_af2_binder_aligned', 'proton': {'geometry_admission_policy': 'strict_geometry_v1'}})
    assert out['status'] == 'admissible'
    assert not out['exploratory_geometry_admission']


@pytest.mark.parametrize('profile', [None, 'structural_geometry_rules_v1'])
def test_new_structure_flags_do_not_compute_an_overlap_alert(tmp_path, profile):
    from trex.observations.structure import read_chains, sequence
    from trex.tests.fixtures.configured_mouse_input import _inputs
    target, _, design, _ = _inputs(tmp_path)
    reference = read_chains(target)
    definition = protocols.geometry_definition(profile)
    assert 'overlap_alert_A' not in definition
    assert 'overlap_alert_basis' not in definition
    flags = geometry.structure_flags(design, chain_map={'A': 'T'}, binder_chain='B', campaign_chains=['A'],
        target_sequences={'A': sequence(reference['A'])}, hotspots=[('A', 1)], definition=definition)
    for values in [flags['trimer_overlap_totals'], *flags['per_protomer'].values()]:
        assert 'heavy_atom_pairs_below_3.0A' not in values
        assert 'heavy_atom_pairs_below_2.0A' in values

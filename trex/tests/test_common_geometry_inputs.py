"""Reuse geometric proxies without symmetry or missing-tail assumptions."""
from trex.tests.fixtures.geometry_binding import bind_target_geometry
import copy
import json

import pytest

from trex.observations import geometry as geom, protocols
from trex.observations.structure import read_chains, sequence
from trex.tests.fixtures.configured_mouse_input import _inputs
from trex.tests.fixtures import observation_structures as fx


def test_common_geometry_without_full_context_is_unresolved(tmp_path):
    hp, _, design, _ = _inputs(tmp_path)
    reference = read_chains(hp)
    definition = protocols.geometry_definition('structural_geometry_rules_v1')
    flags = geom.structure_flags(design, chain_map={'A': 'T'}, binder_chain='B', campaign_chains=['A'],
        target_sequences={'A': sequence(reference['A'])}, hotspots=[('A', 1)], definition=definition)
    assert len(flags['clefts']) == 1
    assert flags['missing_region_min_distance_A'] is None
    assert flags['missing_N_terminal_region'] == {}
    # Known local contact/clash values do not establish an unobserved crop boundary.
    flags['configured_cleft_engaged'] = True
    flags['trimer_overlap_totals'] = {'heavy_atom_pairs_below_2.0A': 0}
    rules = protocols.geometry_rule_profile('structural_geometry_rules_v1')
    assert geom._rule_status({k: copy.deepcopy(flags) for k in
        ('frozen_design_input', 'canonical_L_prediction')}, rules)[0] == 'clear'


def test_crop_context_uses_explicit_residues_and_existing_clash_cutoffs(tmp_path):
    hp, _, design, _ = _inputs(tmp_path)
    full = tmp_path / 'full.pdb'
    # X represents the crop, Z is omitted target context that overlaps the binder.
    full.write_text(design.read_text().replace(' T ', ' X ').replace(' B ', ' Z '))
    pairs = tmp_path / 'full_pairs.json'
    pairs.write_text(json.dumps([[f'A{189+i}', f'X{189+i}'] for i in range(len(fx.TARGET_SEQUENCE))]))
    binding = bind_target_geometry(hp, ['A'], {
        'full_pdb': str(full), 'correspondence': str(pairs), 'unresolved_regions': []})
    value = geom.context_flags(design, chain_map={'A': 'T'}, binder_chain='B', binding=binding,
        definition=protocols.geometry_definition('structural_geometry_rules_v1'))
    assert value['status'] == 'complete'
    assert value['overlap_totals']['heavy_atom_pairs_below_2.0A'] > 0
    assert 'heavy_atom_pairs_below_3.0A' not in value['overlap_totals']
    binding['unresolved_regions'] = ['Unmodelled loop in supplied full structure']
    assert geom.context_flags(design, chain_map={'A': 'T'}, binder_chain='B', binding=binding,
        definition=protocols.geometry_definition('structural_geometry_rules_v1'))['status'] == 'unknown'


def test_modern_geometry_definition_unchanged():
    assert protocols.geometry_definition()['missing_region']['reach_A'] == 19.
    assert protocols.geometry_rule_profile('c3_homotrimer_geometry_rules_v1')['clear_if_all'] == []


def _review_case(tmp_path):
    from trex.tests.fixtures.observations_keys_and_chain_labels import _geometry_case
    adapter, obligation, report = _geometry_case(tmp_path, rules='structural_geometry_rules_v1')
    adapter.observation_profile = 'canonical_af2_binder_aligned'
    pairs = tmp_path / 'full_pairs.json'
    target = read_chains(adapter.target_pdb)
    pairs.write_text(json.dumps([[f'{c}{r.number}{r.icode}'] * 2 for c in target for r in target[c]]))
    binding = bind_target_geometry(adapter.target_pdb, adapter.target.chain_ids, {
        'full_pdb': str(adapter.target_pdb), 'correspondence': str(pairs), 'unresolved_regions': []})
    adapter.config['campaign']['geometry_review'].update(enabled=True, target_binding=binding)
    return adapter, obligation, report


def test_common_review_receipt_binds_full_context_and_invalidates_changed_input(tmp_path):
    adapter, obligation, report = _review_case(tmp_path)
    assert geom.enabled(adapter)
    body = geom.review(adapter, obligation, report)
    assert body['definition_sha256'] == geom.definition_sha256(
        geom.rule_profile(adapter), body['target_geometry'])
    assert geom.receipt_definition_current(body)
    for value in body['flags'].values():
        assert len(value['clefts']) == 1
        assert value['full_context']['status'] == 'complete'
        assert value['full_context']['omitted_observed_residues'] == 0
    receipt = geom.write(adapter, body, geom.receipt_path(adapter, obligation, geom.rule_profile(adapter)))
    assert receipt['published']
    adapter.target_pdb.write_text(adapter.target_pdb.read_text() + 'REMARK changed\n')
    assert not geom.receipt_definition_current(body)


def test_unresolved_context_fit_is_not_a_design_failure(tmp_path, monkeypatch):
    from trex.observations.structure import StructureMappingError
    adapter, obligation, report = _review_case(tmp_path)
    def unresolved(*args, **kwargs):
        raise StructureMappingError('full-context fit unresolved')
    monkeypatch.setattr(geom, 'context_flags', unresolved)
    body = geom.review(adapter, obligation, report)
    assert body['status'] == 'clear'
    assert body['flags']['frozen_design_input']['full_context']['status'] == 'unknown'
    assert 'design_mapping_error' not in body['status_basis']

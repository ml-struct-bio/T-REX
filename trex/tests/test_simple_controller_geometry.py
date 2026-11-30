"""Without geometry review, the evidence and input contracts still hold."""
from dataclasses import replace
from pathlib import Path

import pytest

from trex.identity import digest
from trex.observations import geometry
from trex.proton import registry
from trex.tests.fixtures.proton_auto_admission import trimer  # noqa: F401
from trex.tests.fixtures.campaign_control import campaign  # noqa: F401
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401


def disable_review(adapter):
    adapter.config.setdefault('campaign', {})['geometry_review'] = {'enabled': False}


def no_review(*args, **kwargs):
    pytest.fail('Disabled geometry review must not generate or scan receipts')


@pytest.mark.parametrize('strict_policy', [False, True])
def test_parent_registration_readback_without_geometry_keeps_exact_binding(trimer, monkeypatch, strict_policy):
    adapter, _, _, obligation = trimer
    disable_review(adapter)
    if strict_policy:
        from trex.proton.geometry_admission import EXPLORATORY_POLICY
        adapter.config['proton']['geometry_admission_policy'] = EXPLORATORY_POLICY
    monkeypatch.setattr(registry, 'geometry_status', no_review)
    [entry] = registry.admit_campaign_parents(adapter)['entries']
    assert entry['status'] == 'admissible' and entry['tier'] == 'PH-P0'
    assert entry['geometry'] is None
    assert 'geometry_status' not in entry['admission']['common']
    parent = registry.load_parent(adapter, entry['registration_id'])
    assert parent['local_ref'] == obligation['source_ref']
    assert parent['canonical_evaluation_ref'] == adapter.ledger.read()['obligations'][obligation['obligation_id']]['receipt_ref']
    assert parent['frozen_parent']['sha256'] == obligation['frozen_input']['file_sha256']
    assert registry.admit_campaign_parents(adapter)['entries'][0]['registration_id'] == entry['registration_id']
    assert not registry._parent_confirmed_blocked(adapter, {'parent_id': entry['registration_id']})
    Path(parent['frozen_parent']['path']).write_text('changed input')
    with pytest.raises(ValueError):
        registry.load_parent(adapter, entry['registration_id'])
    [changed] = registry.campaign_parent_entries(registry.CampaignView.from_adapter(adapter))
    assert changed['status'] != 'admissible'


def test_parent_floor_reload_is_independent_of_geometry_diagnostics(trimer):
    adapter, *_ = trimer
    disable_review(adapter)
    [entry] = registry.admit_campaign_parents(adapter)['entries']
    adapter.config['campaign']['geometry_review']['enabled'] = True
    assert registry._admission_change(adapter, registry.load_parent(adapter, entry['registration_id'])) is None
    adapter.config['proton']['parent_criteria'] = {'plddt_min': 99.}
    with pytest.raises(ValueError, match='criteria or admission changed'):
        registry.load_parent(adapter, entry['registration_id'])
    historical = registry.load_parent(adapter, entry['registration_id'], require_current_admission=False)
    assert historical['parent_admission_current'] is False
    assert 'geometry_status' not in historical['admission']['common']


def test_disabled_review_does_not_weaken_strict_parent_or_input_policy():
    from trex.proton.admission import classify_parent
    from trex.proton.geometry_admission import EXPLORATORY_POLICY, apply_policy
    from trex.tests.fixtures.proton_admission import COMMON, QUAL, METRICS
    common = {k: v for k, v in COMMON.items() if k != 'geometry_status'}
    value = classify_parent(metrics=METRICS, common=common, qualification=QUAL, require_geometry=False)
    value = apply_policy(value, None, config={'proton': {'geometry_admission_policy': EXPLORATORY_POLICY}})
    assert value['tier'] == 'PH-P1' and value['status'] == 'ineligible'
    assert 'geometry_evidence' not in value
    for key in ('sequence_mapping_valid', 'target_unchanged', 'files_verified'):
        bad = classify_parent(metrics=METRICS, common={**common, key: False}, qualification=QUAL,
                              require_geometry=False)
        assert bad['status'] != 'admissible'
    # Omitting a field alone never disables a contract.
    with pytest.raises(ValueError, match='schema'):
        classify_parent(metrics=METRICS, common=common, qualification=QUAL)


def test_projection_does_not_generate_or_expose_removed_reviews(campaign, monkeypatch):
    from trex.execution import campaign_runtime
    from trex.decision_context import prompt_view
    adapter, evidence = campaign
    before = evidence.task_context
    disable_review(adapter)
    monkeypatch.setattr(geometry, 'ensure_reviews', no_review)
    monkeypatch.setattr(geometry, 'load_receipts', no_review)
    monkeypatch.setattr(registry, 'geometry_status', no_review)
    after = campaign_runtime.project(adapter, replace(evidence, task_context=None), slots=2)
    assert 'geometry_reviews' not in after
    assert [(r['ref'], r['metrics']) for r in before['input_rows']] == [
        (r['ref'], r['metrics']) for r in after['input_rows']]
    shown = prompt_view(after)
    assert 'geometry_bins' not in shown['input_row_coverage']['row_legend']


def test_child_expansion_keeps_measurements_and_pairing_without_review(trimer, monkeypatch):
    from trex.execution.proton_evidence import _child_geometry
    from trex.proton.retention import expansion_eligibility, matched_contrast
    from trex.tests.fixtures.proton_retention import entry, metrics
    adapter, *_ = trimer
    disable_review(adapter)
    monkeypatch.setattr('trex.execution.proton_evidence.geometry_status', no_review)
    assert _child_geometry(adapter, None, None) is None
    arm, control = entry(1), {**entry(0), 'lambda': 0}
    args = dict(arm=arm, parent_L=metrics(), parent_molecule_key=digest('parent'),
                tau_status={'status': 'frozen', 'expansion_enabled': True,
                            'tau': {'pLDDT': 0, 'ipTM': 0, 'scRMSD': 0}},
                child_geometry=None, contrast=matched_contrast(arm, control), pareto_nondominated=True)
    result = expansion_eligibility(**args)
    assert result['eligible'] and not result['lease_granted']
    assert '2_child_geometry' not in result['conditions']
    assert not expansion_eligibility(**{**args, 'contrast': None})['eligible']
    assert not expansion_eligibility(**{**args, 'parent_L': None})['eligible']
    assert not expansion_eligibility(**{**args, 'child_geometry': 'unresolved'})['eligible']

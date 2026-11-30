"""Three-axis campaign parent selection, separate from native settings and SU credit."""
from __future__ import annotations

import math

from ..identity import digest
from ..campaign_profiles import rmsd_definition

DEFAULTS = {'plddt_min': 90., 'ipae_max_A': 7., 'binder_ca_rmsd_max_A': 1.5}


def criteria(value=None):
    """Explicit units at authoring; partial overrides retain the other defaults."""
    if value is not None and (not isinstance(value, dict) or set(value) - set(DEFAULTS)):
        raise ValueError('Proton parent_criteria supports only ' + ', '.join(DEFAULTS))
    out = {**DEFAULTS, **(value or {})}
    for name, number in out.items():
        if (isinstance(number, bool) or not isinstance(number, (int, float))
                or not math.isfinite(number) or number < 0):
            raise ValueError(f'Proton parent_criteria.{name} must be finite and nonnegative')
    if out['plddt_min'] > 100 or out['ipae_max_A'] > 31.75 or out['binder_ca_rmsd_max_A'] <= 0:
        raise ValueError('Proton parent_criteria outside metric units/ranges')
    return out


def configured(config):
    return criteria((config.get('proton') or {}).get('parent_criteria'))


def classify(*, metrics, common, config, observation_profile, policy=None, unresolved=()):
    """Only measured quality and verified inputs authorize a campaign parent.

    ipTM, geometry, pH control-panel qualification and PH-P1/P2 are not gates.
    The original normalized iPAE is compared to the authored Angstrom cutoff / 31.
    Canonical strict is independently reported, never redefined by these cutoffs.
    """
    from ..success_criteria import is_strict_success, valid_metric
    limits = configured(config)
    values = metrics or {}
    canonical = {'pLDDT': values.get('pLDDT'), 'iPAE': values.get('iPAE'),
                 'binder_scRMSD': values.get('scRMSD')}
    strict = is_strict_success(canonical, policy=policy)
    required = ('campaign_denovo', 'sequence_mapping_valid', 'target_unchanged',
                'complete_L', 'same_L_profile', 'files_verified')
    reasons = [name for name in required if common.get(name) is not True]
    blocked = (common.get('known_control') is True or common.get('campaign_denovo') is False
               or common.get('sequence_mapping_valid') is False or common.get('target_unchanged') is False)
    if common.get('known_control') is True:
        reasons.append('known_control_not_a_campaign_design')
    valid = (valid_metric(canonical['pLDDT'], upper=100.)
             and valid_metric(canonical['iPAE'], upper=31.75/31)
             and valid_metric(canonical['binder_scRMSD']))
    if not valid:
        reasons.append('missing_or_invalid_parent_quality_metrics')
    failures = []
    if valid:
        if canonical['pLDDT'] < limits['plddt_min']:
            failures.append('parent_plddt_below_min')
        if canonical['iPAE'] > limits['ipae_max_A'] / 31:
            failures.append('parent_ipae_above_max')
        if canonical['binder_scRMSD'] >= limits['binder_ca_rmsd_max_A']:
            failures.append('parent_binder_ca_rmsd_not_below_max')
    status = ('blocked' if blocked else 'incomplete' if reasons else
              'ineligible' if failures else 'review_required' if unresolved else 'admissible')
    reasons.extend(failures)
    reasons.extend(unresolved)
    out = {'schema':'trex.ph-admission.v1', 'status':status, 'reasons':reasons,
           'tier':('PH-P0' if strict else 'PH-configured' if valid and not failures else 'PH-P3') if valid else None,
           'parent_criteria':limits, 'canonical_strict':strict, 'raw_L':metrics, 'common':common,
           'unresolved':list(unresolved), 'observation_profile':observation_profile,
           'rmsd_axis':rmsd_definition(observation_profile), 'qualification':{},
           'PH_P2_enabled':False, 'full_ecd_observation':None,
           'experimental_pH_selectivity':'unmeasured'}
    out['admission_id'] = digest(out)
    return out

"""Strict parent selection; geometric proxies do not authorize or veto optimization."""
from __future__ import annotations
from ..identity import digest

# Both accepted policy names select strict parent quality only.
COMMON_POLICY = 'strict_geometry_v1'
EXPLORATORY_POLICY = 'strict_exploratory_geometry_v1'

def selected_policy(config):
    value=(config.get('proton') or {}).get('geometry_admission_policy')
    if value is not None and value not in {COMMON_POLICY, EXPLORATORY_POLICY}:
        raise ValueError('Unknown proton.geometry_admission_policy')
    return value

def apply_policy(admission, geometry, *, config):
    policy=selected_policy(config)
    if policy is None:
        return admission
    out={**admission, 'reasons':list(admission['reasons']), 'geometry_admission_policy':policy,
         **({'geometry_evidence':geometry, 'exploratory_geometry_admission':False}
            if geometry is not None else {})}
    if out['tier'] != 'PH-P0' and out['status'] in {'admissible','review_required','ineligible'}:
        from .admission import STRICT_PARENT_POLICY
        out['status']='ineligible'
        out['reasons'].append(STRICT_PARENT_POLICY)
    out.pop('admission_id',None)
    out['admission_id']=digest(out)
    return out

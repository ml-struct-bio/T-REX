"""Fixtures and helpers that ``test_proton_exploratory_geometry.py`` shares with other test modules."""

from trex.identity import digest
from trex.proton.admission import classify_parent


REF = {'archive_id':digest('a'),'kind':'result','local_id':'L','row_sha256':digest('L')}


EVAL = digest('evaluator')


def admission(**changes):
    common = dict(campaign_denovo=True,sequence_mapping_valid=True,target_unchanged=True,
        complete_L=True,same_L_profile=True,files_verified=True,known_control=False,
        geometry_status='review_required')
    common.update(changes.pop('common', {}))
    args = dict(metrics={'pLDDT':92.,'ipTM':.55,'scRMSD':1.2,'iPAE':.2},common=common,
        qualification={'status':'unqualified'},observation_profile='canonical_af2_binder_aligned')
    args.update(changes)
    return classify_parent(**args)

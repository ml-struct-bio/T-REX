"""Shared method signatures and one-owner native family credit."""
from __future__ import annotations
from trex.schemas import ActionCandidate
import pytest
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401
from trex.evidence_reducer import ReducerConfig, _recipe_signature
from trex.schemas import ActionCandidate, ResultRecord


# The campaign pair (structural_campaign <-> canonical_af2_binder_aligned): family strict/SU credit
# comes only from complete, primary canonical structure_refilter L rows, credited to the family that
# generated the scored design (attribution.is_canonical_su_record / resolve_generating_family).
pytestmark = pytest.mark.usefixtures("structural_campaign_profile", "fake_generator")

STRICT = {'pLDDT': 95.0, 'iPAE': 0.15, 'binder_scRMSD': 0.5}
CANONICAL_L = {'observation_profile': 'canonical_af2_binder_aligned', 'evaluation_status': 'complete',
               'canonical_evaluation_class': 'strict', 'canonical_primary': 'true',
               'refilter_role': 'canonical_score_conversion'}


def _scored(rid, family, *, su_bin=None, exit_status='ok', gpu_h=0.2):
    """A generated design (no canonical metrics) and its complete canonical L row."""
    generator = ResultRecord(result_id=rid, parent_ids=[], target_id='t', method_family=family, metrics={},
                             gpu_h=gpu_h, exit_status='ok', bins={})
    bins = {**CANONICAL_L, 'refilter_source': rid, **({'foldseek': su_bin, 'foldseek_su': su_bin} if su_bin else {})}
    L = ResultRecord(result_id=f'L_{rid}', parent_ids=[f'chain_{rid}', rid], target_id='t',
                     method_family='structure_refilter', metrics=dict(STRICT), gpu_h=0.05,
                     exit_status=exit_status, bins=bins)
    return [generator, L]



from trex.tests.fixtures.recipe_extraction import _ac  # noqa: F401


def test_signature_stable_across_dict_order():
    s1 = _recipe_signature({'a': 1, 'b': 2}, family='complexa_beam')
    s2 = _recipe_signature({'b': 2, 'a': 1}, family='complexa_beam')
    assert s1 == s2

def test_signature_differs_on_value_change():
    s1 = _recipe_signature({'beam_width': 4}, family='complexa_beam')
    s2 = _recipe_signature({'beam_width': 8}, family='complexa_beam')
    assert s1 != s2







def test_family_signals_strict_yield_su_dedup():
    """Distinguish repeated qualified records from structural diversity."""
    from trex.evidence_reducer import _family_signals
    rs = []
    for i in range(5):
        rs.extend(_scored(f'rA{i}', 'fake_generator', su_bin='foldseek:repA'))
    for i in range(3):
        rs.extend(_scored(f'rB{i}', 'complexa_beam', su_bin=f'foldseek:repB_{i}'))
    mh = _family_signals(rs)
    assert mh['fake_generator'].strict_yield == 5
    assert mh['fake_generator'].strict_yield_su == 1, f"expected SU=1, got {mh['fake_generator'].strict_yield_su}"
    assert mh['complexa_beam'].strict_yield == 3
    assert mh['complexa_beam'].strict_yield_su == 3

def _strict_rec(rid, family, su_bin, exit_status='ok'):
    return _scored(rid, family, su_bin=su_bin, exit_status=exit_status, gpu_h=0.5)

def test_family_signals_per_family_su_no_cross_family_double_count():
    """Assign a shared strict cluster one family owner."""
    from trex.evidence_reducer import _family_signals
    rs = [*_strict_rec('a', 'complexa_beam', 'shared'), *_strict_rec('b', 'complexa_fk_steering', 'shared'), *_strict_rec('c', 'complexa_beam', 'other')]
    mh = _family_signals(rs)
    total = sum((m.strict_yield_su for m in mh.values()))
    assert total == 2, f'shared cluster counts once across families; got sum={total}'

def test_strict_yield_requires_exit_ok():
    """Strict and structure-unique counts share the successful-exit condition."""
    from trex.evidence_reducer import _family_signals
    mh = _family_signals(_strict_rec('x', 'complexa_beam', 'c', exit_status='timeout'))
    assert mh['complexa_beam'].strict_yield == 0
    assert mh['complexa_beam'].strict_yield_su == 0
    ok = _family_signals(_strict_rec('x', 'complexa_beam', 'c'))  # the same L row with exit ok counts
    assert (ok['complexa_beam'].strict_yield, ok['complexa_beam'].strict_yield_su) == (1, 1)

def test_family_signals_strict_yield_su_requires_official_foldseek_bin():
    """When foldseek_su is missing, strict records remain strict_yield evidence
    but must not mint official SU credit."""
    from trex.evidence_reducer import _family_signals
    rs = []
    for i in range(3):
        rs.extend(_scored(f'r{i}', 'fake_generator'))
    mh = _family_signals(rs)
    assert mh['fake_generator'].strict_yield == 3
    assert mh['fake_generator'].strict_yield_su == 0

def test_chained_refilter_success_credits_upstream_generator():
    """Credit evaluated designs to their generating family."""
    from trex.evidence_reducer import _family_signals
    parent = ResultRecord(result_id='bc_parent', parent_ids=['bc_cand'], target_id='t', method_family='fake_generator',  metrics={},   gpu_h=2.0, exit_status='ok')
    child = ResultRecord(result_id='refilter_child', parent_ids=['chain_cand', 'bc_parent'], target_id='t', method_family='structure_refilter',  metrics={'pLDDT': 95.0, 'iPAE': 0.15, 'binder_scRMSD': 0.8},   gpu_h=0.05, exit_status='ok',  bins={**CANONICAL_L, 'refilter_source': 'bc_parent', 'foldseek_su': 'FS_new'})
    spawning = {'bc_parent': _ac('bc_cand', family='fake_generator', op='fake_generator_default', config={'max_trajectories': 16}), 'refilter_child': _ac('chain_cand', family='structure_refilter', op='af2_multimer', parent_result_id='bc_parent')}
    mh = _family_signals([parent, child], spawning)
    assert mh['structure_refilter'].strict_yield_su == 0
    assert mh['structure_refilter'].su_per_gpu_h is None
    assert mh['fake_generator'].strict_yield_su == 1
    assert mh['fake_generator'].chained_strict_yield_su == 1
    assert mh['fake_generator'].chained_su_per_gpu_h == 1.0 / 2.05

"""Immutable predicate boundary and compatibility with authored campaign overrides."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import math

import pytest

from trex.evaluation_policy import baseline, resolve, validate_binding
from trex.success_criteria import (STRICT_SUCCESS, NEAR_PASS_MARGINS,
    is_strict_success, is_near_miss, is_joint_fail)


def altered():
    values = {'pLDDT': 92., 'iPAE': .2, 'binder_scRMSD': 1.}
    return replace(baseline(), axes=tuple(replace(a, threshold=values[a.name]) for a in baseline().axes))


@pytest.mark.parametrize('metrics', [
    {}, {'pLDDT': 95., 'iPAE': .1},
    {'pLDDT': True, 'iPAE': .1, 'binder_scRMSD': .5},
    {'pLDDT': 95., 'iPAE': math.nan, 'binder_scRMSD': .5},
    {'pLDDT': 101., 'iPAE': .1, 'binder_scRMSD': .5},
    {'pLDDT': 90., 'iPAE': 7/31, 'binder_scRMSD': math.nextafter(1.5, 0)},
    {'pLDDT': 90., 'iPAE': 7/31, 'binder_scRMSD': 1.5},
    {'pLDDT': 84., 'iPAE': .28, 'binder_scRMSD': 2.},
])
def test_explicit_default_is_identical_to_legacy(metrics):
    for fn in (is_strict_success, is_near_miss, is_joint_fail):
        assert fn(metrics, policy=baseline()) == fn(metrics)


def test_different_policies_in_one_process_do_not_leak():
    before = dict(STRICT_SUCCESS), dict(NEAR_PASS_MARGINS)
    metrics = {'pLDDT': 91., 'iPAE': .21, 'binder_scRMSD': 1.1}
    policies = [baseline(), altered()] * 16
    with ThreadPoolExecutor(max_workers=4) as executor:
        outcomes = list(executor.map(lambda p: is_strict_success(metrics, policy=p), policies))
    assert outcomes == [True, False] * 16
    assert (STRICT_SUCCESS, NEAR_PASS_MARGINS) == before
    assert is_strict_success(metrics)


def test_all_predicates_use_explicit_thresholds_and_margins():
    policy = altered()
    equality = {'pLDDT': 92., 'iPAE': .2, 'binder_scRMSD': 1.}
    assert not is_strict_success(equality, policy=policy)
    assert is_near_miss(equality, policy=policy)
    equality['binder_scRMSD'] = math.nextafter(1., 0.)
    assert is_strict_success(equality, policy=policy)
    joint = {'pLDDT': 86., 'iPAE': .26, 'binder_scRMSD': .5}
    assert is_joint_fail(joint, policy=policy) and not is_joint_fail(joint)
    narrow = replace(policy, axes=tuple(replace(a, near_pass_margin=.01) for a in policy.axes),
                     near_miss_max_hard_fail_margin_multiplier=2.)
    assert is_near_miss({'pLDDT': 91., 'iPAE': .2, 'binder_scRMSD': .5}, policy=policy)
    assert not is_near_miss({'pLDDT': 91., 'iPAE': .2, 'binder_scRMSD': .5}, policy=narrow)


def test_campaign_can_bind_an_explicit_validated_numeric_override():
    frozen = replace(resolve('canonical_af2_binder_aligned'), values=altered()).document()
    assert validate_binding({'observation_profile': 'canonical_af2_binder_aligned',
                             'resolved_evaluation_policy': frozen}, 'canonical_af2_binder_aligned').values == altered()
    assert resolve('canonical_af2_binder_aligned').values == baseline()

"""Cumulative per-family outcome counts follow the generating family.

Under a canonical observation profile (canonical_af2_binder_aligned) the canonical L metrics exist only on
the evaluator (structure_refilter) rows. The cumulative ``near_miss_yield`` and
``strict_yield`` must then be credited to the family that generated the design, through
the same lineage the recent near-miss count and the strict-SU owner already use, so a
generator with L near misses is never read as a dead lane. Native-AF2/legacy archives,
whose generator rows carry the metrics themselves, keep row-family counts.
"""
from __future__ import annotations

import pytest

from trex.evidence_reducer import _family_signals, reduce_evidence
from trex.refilter_roles import CANONICAL_SCORE_CONVERSION
from trex.schemas import ResultRecord
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401

from trex.tests.fixtures.near_miss_generator_attribution import (  # noqa: F401
    NEAR,
    STRICT,
    _rec,
    _L,
    _live_like,
    _evidence,
)


@pytest.fixture
def canonical_profile(structural_campaign_profile):
    """The structural campaign pair (structural_campaign <-> canonical_af2_binder_aligned)."""


def test_generator_family_gets_cumulative_near_miss_matching_recent(canonical_profile):
    ev = _evidence(_live_like())
    mh = ev.family_signals
    assert mh["pxdesign"].near_miss_yield == 2
    assert mh["pxdesign"].near_miss_yield_recent == 2   # cumulative == recent (everything is in the window)
    assert mh["complexa_beam"].near_miss_yield == mh["complexa_beam"].near_miss_yield_recent == 1
    # The evaluator never keeps a generator's near-miss credit.
    assert mh["structure_refilter"].near_miss_yield == 0
    assert mh["structure_refilter"].near_miss_yield_recent == 0


def test_raw_strict_yield_follows_the_same_owner_as_strict_su(canonical_profile):
    mh = _evidence(_live_like()).family_signals
    assert mh["proteinmpnn_redesign"].strict_yield == 1
    assert mh["proteinmpnn_redesign"].strict_yield_su == 1
    assert mh["structure_refilter"].strict_yield == 0
    assert sum(h.strict_yield for h in mh.values()) == 1        # the campaign total is unchanged


def test_execution_counts_stay_on_the_executing_family(canonical_profile):
    mh = _evidence(_live_like()).family_signals
    assert mh["pxdesign"].cumulative_gpu_h == pytest.approx(4.0)


@pytest.mark.native_library  # the native_af2 row-family branch (legacy archives), which no campaign selects
def test_native_af2_archive_keeps_row_family_counts(monkeypatch, fake_generator):
    """Native-AF2/legacy archives whose generator rows carry canonical metrics keep row-family counts."""
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "native_af2")
    rows = [
        _rec("cx_near", "complexa_beam", NEAR, bins={"foldseek_near_miss": "nm_1"}),
        _rec("cx_strict", "complexa_beam", STRICT, bins={"foldseek_su": "su_1"}),
        _rec("bc0", "fake_generator", {}, gpu_h=1.0),
        _rec("rf_bc0", "structure_refilter", NEAR, parent_ids=["chain_rf", "bc0"],
             bins={"refilter_role": CANONICAL_SCORE_CONVERSION, "refilter_source": "bc0",
                   "foldseek_near_miss": "nm_2"}),
    ]
    mh = _family_signals(rows)
    assert mh["complexa_beam"].near_miss_yield == 1 and mh["complexa_beam"].strict_yield == 1
    # Row-family counting: the canonical refilter row keeps its own cumulative counts.
    assert mh["structure_refilter"].near_miss_yield == 1
    assert mh["fake_generator"].near_miss_yield == 0


def test_a_shared_near_miss_cluster_is_credited_once_like_su_and_the_recent_count(canonical_profile):
    """One owner per near-miss cluster: the first generating family in archive order."""
    rows = [_rec("px0", "pxdesign", gpu_h=1.0), _rec("cx0", "complexa_beam", gpu_h=0.2),
            _L("L_px0", "px0", NEAR, cluster="nm_shared"), _L("L_cx0", "cx0", NEAR, cluster="nm_shared"),
            _L("L_cx0b", "cx0", NEAR, cluster="nm_own")]
    mh = _evidence(rows).family_signals
    assert mh["pxdesign"].near_miss_yield == mh["pxdesign"].near_miss_yield_recent == 1
    assert mh["complexa_beam"].near_miss_yield == mh["complexa_beam"].near_miss_yield_recent == 1   # nm_own only
    assert sum(h.near_miss_yield for h in mh.values()) == 2    # two clusters, two credits

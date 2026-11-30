"""Test-only ``l_reservation_quota`` view of a ``ResolvedMethod``."""
from __future__ import annotations

from collections.abc import Mapping

from trex.methods.resolve import initial_l_quota
from trex.methods.spec import thaw


def l_reservation_quota(method, config_delta: Mapping, *, tranche_size=None) -> int:
    """Initial primary-L reservation: configured tranche, capped by a verified exact output bound."""
    return initial_l_quota(thaw(method.qualification.output_bound) if method.qualification else {}, config_delta,
                           tranche_size=tranche_size, family=method.family)

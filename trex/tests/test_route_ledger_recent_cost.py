"""Recent route cost and SU per recent route GPU-h; CPU fixtures only."""
from dataclasses import replace

import pytest

from trex.evidence import route_ledger as routes
from trex.evidence.recent_window import RECENT_ROUTE_KEYS
from trex.tests.fixtures.exact_recent_routes import NOW, built, pair


def recent(data):
    ledger = data["route_ledger"]
    return routes.ledger_row(ledger, next(iter(ledger["routes"])))["recent"]


def test_cost_sums_rows_collected_in_the_window_and_divides_new_su():
    # Generation rows (0.1 GPU-h) were collected outside the window; three L rows (0.02 each) inside.
    data, _, _ = built(pair("old", NOW - 4000, cluster="same"), pair("duplicate", NOW - 50, cluster="same"),
                       pair("nonstrict", NOW - 40, strict=False), pair("new", NOW - 20, cluster="new"))
    value = recent(data)
    assert (value["evaluated"], value["strict"], value["new_su"]) == (3, 2, 1)
    assert value["route_gpu_h"] == pytest.approx(.06)
    assert value["new_su_per_route_gpu_h"] == pytest.approx(round(1 / .06, 3))


def test_generation_rows_collected_in_the_window_count_too():
    action, root, measured = pair("g", NOW - 10, cluster="c")
    root = replace(root, bins={**root.bins, "worker_observed_at": str(NOW - 100)})
    value = recent(built((action, root, measured))[0])
    assert value["route_gpu_h"] == pytest.approx(.12)
    assert value["new_su_per_route_gpu_h"] == pytest.approx(round(1 / .12, 3))


def test_zero_new_su_with_cost_is_a_measured_zero():
    value = recent(built(pair("miss", NOW - 10, strict=False))[0])
    assert value["route_gpu_h"] == pytest.approx(.02) and value["new_su_per_route_gpu_h"] == 0.0


def test_unknown_collection_time_makes_cost_and_ratio_unknown():
    value = recent(built(pair("nostamp", None))[0])
    assert value["route_gpu_h"] is None and value["new_su_per_route_gpu_h"] is None


def test_without_a_window_every_recent_value_is_unknown():
    value = recent(built(pair("a", NOW - 10), window=None)[0])
    assert set(value) == set(RECENT_ROUTE_KEYS) and all(v is None for v in value.values())

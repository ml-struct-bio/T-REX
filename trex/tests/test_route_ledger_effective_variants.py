"""Launches of one setup are one observed variant; per-launch run name and seed do not split it."""
import json

from trex.backends.complexa import progress_protocol_id
from trex.evidence import route_ledger as routes
from trex.tests.fixtures.decision_context_self_describing_view import _cand, _rec

STABLE = ["++generation.task_name=05_CD45", "++gen_njobs=1", "++job_id=0",
          "++generation.search.beam_search.beam_width=4"]


def _launch(i, noise=0.1, extra=()):
    overrides = [*STABLE, f"++run_name=tick{i:03d}_candidate_x", f"++seed={1000 + i}", *extra]
    view = {"effective_config": {"beam_width": 4, "latent_noise_scale": noise}, "native_overrides": overrides,
            "progress_protocol_id": progress_protocol_id(overrides)}
    return _rec(f"r{i}", "complexa_beam", .1, bins={"effective_launch_config": json.dumps(view, sort_keys=True)})


def _variants(rows):
    cand = _cand("A", "complexa_beam", {"beam_width": 4})
    ledger = routes.build(rows, {r.result_id: cand for r in rows}, {"A": cand}, {})["route_ledger"]
    return routes.ledger_row(ledger, routes.candidate_route_id(cand))["effective_configurations"]


def test_fifty_launches_of_one_setup_are_one_variant_without_run_name_or_seed():
    variants = _variants([_launch(i) for i in range(50)])
    assert len(variants) == 1 and variants[0]["records"] == 50
    assert variants[0]["value"]["native_overrides"] == STABLE


def test_a_different_native_setting_is_still_a_separate_variant():
    noise = "++generation.model.local_latents.simulation_step_params.sc_scale_noise=0.5"
    variants = _variants([_launch(1), _launch(2), _launch(3, noise=0.5, extra=(noise,))])
    assert sorted(v["records"] for v in variants) == [1, 2]
    assert any(noise in v["value"]["native_overrides"] for v in variants)

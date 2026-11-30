"""A completed three-axis structural gate outranks a tempting single-axis iPAE."""

import yaml

from trex.tasks.contracts import CandidateEvidenceCard, Observation
from trex.tasks.metrics import metric_for
from trex.tasks.portfolio import build_portfolio
from trex.tasks.profiles import digest, load_bundle
from trex.tests.fixtures.task_portfolio import write_bundle


def test_review_profile_orders_strict_then_near_then_interface_then_missing(tmp_path):
    bundle = write_bundle(tmp_path, size=4, paired=False)
    task_path = bundle.path.parent / "task.yaml"
    task = yaml.safe_load(task_path.read_text())
    task["objectives"] = [
        {"id": name, "metric": metric, "states": ["state_a"], "required": True}
        for name, metric in (
            ("strict", "af2.strict_success"),
            ("near", "af2.near_miss"),
            ("ipae", "af2.ipae"),
        )
    ]
    task_path.write_text(yaml.safe_dump(task))
    bundle = load_bundle(bundle.path)

    def candidate(name, seq, values):
        observations = tuple(Observation(
            "result:" + name, digest(seq), "state_a", bundle.states["state_a"].sha256,
            metric, bundle.protocol_id, bundle.protocol_sha256, "computed", value,
            metric_for(metric).unit,
        ) for metric, value in values.items())
        return CandidateEvidenceCard(name, seq, digest(seq), observations)

    cards = [
        candidate("strict", "KG", {"af2.strict_success": 1, "af2.near_miss": 0, "af2.ipae": .2}),
        candidate("near", "KA", {"af2.strict_success": 0, "af2.near_miss": 1, "af2.ipae": .08}),
        candidate("poor", "KT", {"af2.strict_success": 0, "af2.near_miss": 0, "af2.ipae": .02}),
        candidate("unscored", "KQ", {}),
    ]
    state = build_portfolio(bundle, cards)
    assert [entry.candidate_id for entry in state.ranked] == ["strict", "near", "poor", "unscored"]
    assert not state.ranked[-1].required_computations_complete

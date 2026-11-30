"""Fixtures and helpers that ``test_acceptance_scope.py`` shares with other test modules."""

from trex.execution import acceptance_scope as contract, production
from trex.identity import digest
from trex.tests.fixtures.production_activation import activation


def scoped(activation):
    config, receipt, root, write, freeze = activation
    config.update(acceptance_scope_version=contract.VERSION, observation_profile="canonical_af2_target_aligned",
                  target_profile={"target": "fixture"}, evaluator_profile={"evaluator": "fixture"},
                  evaluation_tranche_size=8)
    config["campaign"]["llm_profile_sha256"] = digest("fixture model")
    for name in contract.RESTART_FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture only\n")
    receipt["source_files"] = production.source_files(root)
    tested = write("tested.json", config)
    body = {"status": "passed", **contract.evidence(tested["path"], root, contract.KINDS)}
    receipt["acceptance"] = {k: write(k + ".json", body) for k in contract.KINDS}
    freeze()
    return config, receipt, root, write, freeze

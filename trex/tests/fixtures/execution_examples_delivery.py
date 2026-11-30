"""Fixtures and helpers that ``test_execution_examples_delivery.py`` shares with other test modules."""

from dataclasses import replace
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.tests.fixtures.campaign_control import campaign
from trex.tests.fixtures.target_neutral_campaign import target_campaign


FAMILY = "proteinmpnn_redesign"


def _ref(origin, kind, local_id, value):
    return dict(archive_id=origin, kind=kind, local_id=local_id, row_sha256=digest(value))


def _example(origin, family, index, category):
    config = {"requested_config": {"num_samples": index + 1, "nsteps": 60},
              "effective_config": {"num_samples": index + 1, "nsteps": 60},
              "effective_config_scope": "synthetic recorded overrides"}
    execution = {"method_family": family, "worker_launch_key": f"worker-{family}-{index}",
                 "identity_status": "recorded"}
    item = {
        "execution": execution, "selected_for": [category],
        "configuration": {"status": "recorded", "value": config},
        "outcomes": {"output_records": 0 if category == "failure" else 2,
                     "strict_records": 2 if category == "su" else 0,
                     "owned_su": 1 if category == "su" else 0,
                     "strict_without_su_key": 0,
                     "classification_unavailable_records": 0, "su_status": "ok"},
        "costs": {"recorded_native_gpu_h": .2 + index / 100,
                  "recorded_canonical_eval_gpu_h": .05, "missing_cost_records": 0},
        "failure": None,
    }
    if category == "failure":
        item["failure"] = {
            "result_id": f"failure-{family}-{index}", "category": "oom",
            "certainty": "observed", "phase": "native_execution",
            "excerpt": f"Fixture CUDA out of memory in recorded setup {index}",
            "execution": {"launch_key": execution["worker_launch_key"],
                          "configuration_status": "recorded", "configuration": config},
            "detail_ref": _ref(origin, "result", f"failed-{family}-{index}", execution),
        }
    item["detail_ref"] = _ref(origin, "receipt", f"execution-{family}-{index}", item)
    return item


def _view(origin, family, *, maximum=False):
    examples = ([_example(origin, family, i, category)
                 for category, start in (("su", 0), ("failure", 4), ("recent", 8))
                 for i in range(start, start + 4)] if maximum else
                [_example(origin, family, 0, "su"), _example(origin, family, 1, "failure")])
    return {
        "counts": {"recent": 4, "failure": 4, "su": 4},
        "available": {"recent": len(examples), "failure": 4 if maximum else 1,
                      "su": 4 if maximum else 1},
        "shown": len(examples), "omitted": 0, "examples": examples,
        "semantics": "Synthetic execution records; settings and outcomes share exact source refs.",
    }


def _evidence(campaign, target_campaign, *, families=(FAMILY,), maximum=False):
    adapter, original = campaign
    target_campaign(adapter.target.target_id)
    prepared = runtime.project_evidence(adapter, original, slots=2)
    views = {family: _view(adapter.origin, family, maximum=maximum) for family in families}
    records = {"entries": [{"family": family, "state": "recorded_execution", **example}
                for family, view in views.items() for example in view["examples"]],
               "selection_by_family": {family: {k: v for k, v in view.items() if k != "examples"}
                                       for family, view in views.items()}, "parents": {}}
    return replace(prepared, execution_realization={"work_records": records,
        "by_family": {family: {"started": 8, "failure_categories": {"oom": 2}} for family in families}})

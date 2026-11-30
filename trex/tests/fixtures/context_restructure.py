"""Fixtures and helpers that ``test_context_restructure.py`` shares with other test modules."""

import json
from trex import campaign_contract, planner, supervisor
from trex.identity import digest
from trex.structural_progress import progress
from trex.tests.fixtures import prompt_growth as growth


PRODUCTION = dict(n_rows=3000, n_decisions=50, n_failing=15, n_open=30, n_cards=50, n_groups=12, n_plans=40,
                  n_admitted=4)


SMALL = dict(n_rows=300, n_decisions=10, n_failing=2, n_open=3, n_cards=8, n_groups=2, n_plans=4, n_admitted=1)


def role_body(role, scale, mutate=None):
    context = growth.build_context(**scale)
    if mutate:
        mutate(context)
        context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    evidence = growth.evidence(context)
    if role == "planner":
        body = json.loads(planner.build_user_prompt(evidence, growth.active_cards(scale["n_cards"]), []))
    else:
        hypotheses, candidates = growth.supervisor_inputs(context, families_per_card=2)
        body = json.loads(supervisor.build_user_prompt(evidence, hypotheses, candidates))
    return body, campaign_contract.system_prompt(role)


def static_block(system, base):
    assert system.startswith(base)
    return json.loads(system[len(base):].rsplit("\n", 1)[-1])


def _row(local, plddt, ipae, rmsd, family="pxdesign", cluster=None):
    metrics = {"pLDDT": plddt, "iPAE": ipae, "binder_scRMSD": rmsd}
    from trex.success_criteria import is_strict_success
    bins = {"observation_profile": "canonical_af2_binder_aligned", "evaluation_status": "complete", "canonical_primary": "true",
            "canonical_evaluation_class": "strict" if is_strict_success(metrics) else "valid_nonstrict",
            "refilter_source_family": family}
    row = {"ref": {"archive_id": "a", "kind": "result", "local_id": local, "row_sha256": digest(local)},
           "metrics": metrics, "bins": bins, "family": "structure_refilter"}
    row["structural_progress"] = progress(row)
    if cluster:
        row["near_miss_cluster"] = cluster
    return row


def _native(local):
    return {"ref": {"archive_id": "a", "kind": "result", "local_id": local, "row_sha256": digest(local)},
            "metrics": {"pLDDT": 70.0}, "bins": {}, "family": "rfdiffusion3",
            "structural_progress": {"status": "unavailable"}}

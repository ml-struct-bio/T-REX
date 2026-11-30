"""Fixtures and helpers that ``test_evidence_methods.py`` shares with other test modules."""

from trex.methods.catalog import definition_for
from trex.schemas import ActionCandidate
import hashlib
import json
from dataclasses import replace
import pytest
from trex_esmfold2.constants import FOLD_PROTOCOL
from trex.methods.contracts import digest, sha256, target_identity, write_json
from trex.methods.worker import publish
from trex.output_parsers import ParserContext
from trex.schemas import ActionCandidate, ResultRecord, TargetConstraint
from trex.tests.fixtures.planner_reply import planner_reply


def pdb_file(path, binder=True, shifted=0):
    rows = []
    for (serial, (aa, chain, number, xyz)) in enumerate([('ALA', 'A', 25, (0, 0, 0)), ('HIS', 'A', 370, (4, 0, 0)), ('HIS', 'A', 433, (0, 4, 0)), *([('LYS', 'B', 1, (2, 2, 4 + shifted)), ('GLY', 'B', 2, (25, 0, 4 + shifted))] if binder else [])], 1):
        rows.append(f'ATOM  {serial:5d}  CA  {aa} {chain}{number:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 90.00           C')
    path.write_text('\n'.join(rows) + '\nTER\nEND\n')
    return path


def record(i, **kwargs):
    args = dict(result_id=str(i), parent_ids=[f'launch{i}'], target_id='toy', method_family='complexa_beam', metrics={'ipTM': 0.2}, gpu_h=0.1, exit_status='ok', bins={'output_chain_identity': 'verified', 'scoring_protocol_status': 'verified', 'scoring_protocol_sha256': 'p1', 'generation_launch_id': f'launch{i}'}, artifacts={'output_chain_map': json.dumps({'binder_chain': 'B', 'sequence_sha256': {'B': str(i)}})})
    args.update(kwargs)
    return ResultRecord(**args)


def candidate(family='esmfold2_full', **kwargs):
    args = dict(candidate_id='candidate1', hypothesis_refs=[], parent_result_id=None,
                method_family=family, config_delta={})
    args.update(kwargs)
    return ActionCandidate(**args)


@pytest.fixture
def completed(tmp_path):
    target = pdb_file(tmp_path / 'target.pdb', False)
    parent = pdb_file(tmp_path / 'parent.pdb')
    protocol = {'family': 'esmfold2_full', 'fold_settings': FOLD_PROTOCOL}
    launch = {'family': 'esmfold2_full', 'candidate_id': 'candidate1', 'target_id': 'toy', 'target': {**target_identity(target, 'A'), 'file': target.name}, 'parent': {'file': parent.name, 'sha256': sha256(parent), 'binder_sequence': 'KG', 'result_id': 'parent1'}, 'seed': 1, 'protocol': protocol, 'protocol_sha256': digest(protocol)}
    definition = definition_for(launch['family'])
    launch.update(method_provider=definition.provider, method_definition=definition.spec)
    write_json(tmp_path / 'launch.json', launch)
    publish(tmp_path, launch, 0, 'KG', parent, {'iptm': 0.8, 'binder_pose_ca_rmsd_angstrom': 1.2}, {}, [])
    context = ParserContext('toy', 'rb', 'candidate1', ['candidate1', 'parent1'], 'esmfold2_full')
    return (tmp_path, launch, context)


def assert_current_feedback_lookup(root, rows, evidence, monkeypatch):
    """Exercise both role calls through the current snapshot-bound summary lookup."""
    from functools import partial
    from unittest.mock import MagicMock
    from trex import campaign_contract, planner, supervisor
    from trex.archive import Archive
    from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE, STRUCTURAL_GOAL_PROFILE
    from trex.context_profiles import SHARED_EVIDENCE
    from trex.execution import campaign_runtime as runtime
    from trex.execution.tranche_controller import TrancheController
    from trex.llm.base import LLMResponse
    from trex.output_identity import chain_sequences

    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", STRUCTURAL_GOAL_PROFILE)
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", STRUCTURAL_BINDER_PROFILE)
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)
    monkeypatch.setenv("TREX_LLM_AUDIT_DIR", str(root / "role_inputs"))
    target = root / "target.pdb"
    context_path = root / "target_context.json"
    context_path.write_text(json.dumps({
        "schema": "trex.target-context",
        "target": {"sequence": "AHH", "sequence_sha256": hashlib.sha256(b"AHH").hexdigest(), "residue_start": 1},
        "objectives": {"allocation": {"profile": "su_per_worker_gpu_hour"}, "secondary_goals": []},
        "diagnostics": {"enabled_groups": []}, "sources": {}, "claims": [],
    }))
    monkeypatch.setenv("TREX_TARGET_CONTEXT", str(context_path))
    monkeypatch.setenv("TREX_TARGET_CONTEXT_SHA256", sha256(context_path))
    monkeypatch.setenv("TREX_TARGET_CONTEXT_TARGET_ID", "toy")
    mapping = [{"pdb": ["A", number, "", aa], "canonical": index}
               for index, (number, aa) in enumerate(((25, "ALA"), (370, "HIS"), (433, "HIS")), 1)]
    config = {
        "schema": "trex.tranche-controller", "mode": "fixed_qualification", "total_gpu_h": 10.,
        "canonical_evaluation_attempt_cap_s": 60, "observation_profile": STRUCTURAL_BINDER_PROFILE,
        "target_profile": {"target_id": "toy", "target_chains": ["A"], "scope": "CPU feedback fixture",
            "structure_sha256": sha256(target), "sequence_sha256": digest({"A": list(chain_sequences(target)["A"])}),
            "residue_mapping": mapping, "mapping_sha256": digest(mapping)},
        "evaluator_profile": {key + "_sha256": digest(key) for key in ("revision", "weights", "settings")},
        "campaign": {"context_profile": SHARED_EVIDENCE},
    }
    archive = Archive(root / "feedback_archive", target_id="toy")
    adapter = TrancheController(archive, target=TargetConstraint("toy", "protein", chain_ids=["A"]),
                               target_pdb=target, config=config)
    for row in rows:
        archive.append(row)
    archive.append(evidence)
    context = runtime.project(adapter, evidence, method_capabilities={})
    from trex.methods.evidence import bind_failure_refs
    from trex.identity import RecordRef
    from trex.schemas import to_jsonable
    entries = [(RecordRef(adapter.origin, "result", row.result_id, digest(to_jsonable(row))), to_jsonable(row))
               for row in rows]
    evidence = replace(evidence, task_context=context,
                       independent_evaluations=bind_failure_refs(evidence.independent_evaluations, entries))
    shared = evidence.task_context
    summary_ref = shared["summary_ref"]
    resolver = partial(runtime.resolve_context_refs, adapter, shared)
    for role in (planner, supervisor):
        request = {"snapshot_id": shared["snapshot_id"], "needs_context_refs": [summary_ref],
                   "rationale": "Inspect independent measurements, failures and measured cost"}
        final = {"abstain": True, "confidence": .7, "rationale": "Offline feedback verification"}
        if role is planner:
            final = planner_reply(**final)
        else:
            final.update(mode_mixture={"exploit": 0, "rescue": 0, "explore": 1},
                         candidate_decisions=[], actions=[])
        client = MagicMock()
        client.chat.side_effect = [
            LLMResponse(text=json.dumps(value), usage={"resolved_model_status": "verified",
                "resolved_models": ["fixture_model"], "input_tokens": 10, "output_tokens": 4,
                "cost_usd": None, "attempt_count": 1})
            for value in (request, final)
        ]
        monkeypatch.setattr(role, "create_client", lambda *args, _client=client, **kwargs: _client)
        if role is planner:
            output = planner.call_planner(evidence, [], [], tick_id_int=1, context_resolver=resolver)
        else:
            output = supervisor.call_supervisor(evidence, [], [], context_resolver=resolver)
        assert output.valid and (len(output.cards) == 1 if role is planner else output.abstain), output.fail_reason
        assert client.chat.call_count == 2
        first = json.loads(client.chat.call_args_list[0].args[0][0]["content"])
        assert first["evidence"]["presentation"]["full_summary_ref"] == summary_ref
        from trex.llm.decision_sharing import expand
        second = expand(json.loads(client.chat.call_args_list[1].args[0][0]["content"]))
        [expansion] = second["context_expansions"]
        assert expansion["ref"] == summary_ref
        assert digest(expansion["row"]) == summary_ref["row_sha256"]
        assert expansion["row"]["independent_evaluations"] == evidence.independent_evaluations
        for group in expansion["row"]["independent_evaluations"].get("protocols", []):
            assert "verified_sequence_count" in group and "unique_sequences" not in group
            assert "paired_evaluation_count" in group and "paired_canonical_evaluations" not in group
            assert "recorded_gpu_h" in group and "worker_gpu_h" not in group
            for stats in group["metrics"].values():
                assert "contributing_sequence_count" in stats and "unique_sequences" not in stats
    return evidence

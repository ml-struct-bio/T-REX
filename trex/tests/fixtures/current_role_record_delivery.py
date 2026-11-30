"""Fixtures and helpers that ``test_current_role_record_delivery.py`` shares with other test modules."""

import json
import hashlib
import socket
import pytest
from trex import planner, supervisor
from trex.archive import Archive
from trex.candidate_hypotheses import hypothesis_ref
from trex.context_profiles import SHARED_EVIDENCE
from trex.campaign_profiles import STRUCTURAL_GOAL_PROFILE, STRUCTURAL_BINDER_PROFILE
from trex.execution import campaign_runtime as runtime
from trex.execution.tranche_controller import TrancheController
from trex.identity import digest
from trex.output_identity import chain_sequences
from trex.schemas import ActionCandidate, EvidenceSummary, HypothesisCard, TargetConstraint, to_jsonable
from trex.af2_observation import file_sha256


DESCRIPTION = (
    "The completed comparison motivates testing whether a broader backbone sample preserves "
    "the intended interface while supplying additional distinct strict structures at useful "
    "total GPU cost. This is a computational hypothesis, not an affinity measurement. "
) * 4


@pytest.fixture
def ready_current_campaign(tmp_path, monkeypatch):
    """Author a current local campaign; no converted records or native/provider calls."""
    def deny(*args, **kwargs):
        raise AssertionError("Current record delivery must not access the network")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", STRUCTURAL_GOAL_PROFILE)
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", STRUCTURAL_BINDER_PROFILE)
    monkeypatch.delenv("TREX_TARGET_CONTEXT", raising=False)
    monkeypatch.delenv("TREX_CROSS_CAMPAIGN_MEMORY", raising=False)
    target_id = "current_role_target"
    target_context = tmp_path / "target_context.json"
    target_context.write_text(json.dumps({"schema": "trex.target-context",
        "target": {"sequence": "AGC", "sequence_sha256": hashlib.sha256(b"AGC").hexdigest(),
                   "residue_start": 1},
        "objectives": {"allocation": {"profile": "su_per_worker_gpu_hour"},
                       "secondary_goals": []},
        "diagnostics": {"enabled_groups": []}, "sources": {}, "claims": []}))
    monkeypatch.setenv("TREX_TARGET_CONTEXT", str(target_context))
    monkeypatch.setenv("TREX_TARGET_CONTEXT_SHA256", file_sha256(target_context))
    monkeypatch.setenv("TREX_TARGET_CONTEXT_TARGET_ID", target_id)
    target_pdb = tmp_path / "target.pdb"
    residues = ["ALA", "GLY", "CYS"]
    target_pdb.write_text("".join(
        f"ATOM  {i:5d}  CA  {aa:3s} A{i:4d}    {float(i):8.3f}{0.:8.3f}{0.:8.3f}  1.00 90.00           C  \n"
        for i, aa in enumerate(residues, 1)) + "END\n")
    target = TargetConstraint(target_id, "receptor", chain_ids=["A"])
    mapping = [{"pdb": ["A", i, "", aa], "canonical": i}
               for i, aa in enumerate(residues, 1)]
    config = {
        "schema": "trex.tranche-controller", "mode": "fixed_qualification",
        "total_gpu_h": 10., "canonical_evaluation_attempt_cap_s": 60,
        "observation_profile": STRUCTURAL_BINDER_PROFILE,
        "target_profile": {"target_id": target_id, "target_chains": ["A"],
            "scope": "current_role_fixture", "structure_sha256": file_sha256(target_pdb),
            "sequence_sha256": digest({"A": list(chain_sequences(target_pdb)["A"])}),
            "residue_mapping": mapping, "mapping_sha256": digest(mapping)},
        "evaluator_profile": {f"{key}_sha256": digest(key)
                              for key in ("revision", "weights", "settings")},
        "campaign": {"context_profile": SHARED_EVIDENCE,
            "observation_protocols": {STRUCTURAL_BINDER_PROFILE: {"kind": "af2_refold", "qualified": True}}},
    }
    archive = Archive(tmp_path / "archive", target_id=target_id)
    adapter = TrancheController(archive, target=target, target_pdb=target_pdb, config=config)
    adapter.ledger.qualify_evaluator(receipt_sha256=digest("offline fixture"), healthy=True)
    capability = {"executable": True, "requires_parent_pdb": False,
        "runtime_bucket_id": "current_role_fixture", "native_parameters": {
            "beam_width": {"type": "integer", "minimum": 2, "maximum": 16},
            "nsteps": {"type": "integer", "minimum": 100, "maximum": 500}},
        "output_bound_semantics": {"kind": "bounded_initial_tranche", "initial_unique_limit": 8}}
    monkeypatch.setattr(runtime, "capabilities", lambda adapter: {"complexa_beam": capability})
    hypothesis = HypothesisCard("H-current-role", 1, DESCRIPTION, [],
        proposals=[{"method_family": "complexa_beam", "config_delta": {"beam_width": 4, "nsteps": 200}}])
    archive.append(hypothesis)
    ref = hypothesis_ref(hypothesis, archive_id=adapter.origin)
    candidate = ActionCandidate("C-current-role", [ref], None, "complexa_beam",
        {"beam_width": 4, "nsteps": 200})
    archive.append(candidate)
    evidence = EvidenceSummary(tick_id="tick_000001", target_id=target_id,
        target_class="receptor", elapsed_wall_h=0, remaining_wall_h=10,
        completed_children=0, pending_children=0, recorded_gpu_h_total=0,
        recent_allocated_worker_gpu_h=0, strict_count=0,
        run_su_count=0, run_su_count_delta=0, su_per_gpu_h_recent=None,
        duplicate_fraction=None, top_bin_share=None, axis_stats={}, joint_patterns=[],
        near_miss_count=0,

         state_label="low_evidence",
        design_examples=[])
    return adapter, evidence, hypothesis, candidate


def _body(ready, role, reopen):
    adapter, evidence, hypothesis, candidate = ready
    if reopen:
        config_path = adapter.archive.root / "tranche_controller_config.json"
        frozen = config_path.read_bytes()
        adapter = TrancheController(Archive(adapter.archive.root), target=adapter.target,
            target_pdb=adapter.target_pdb, config=json.loads(frozen))
        assert config_path.read_bytes() == frozen
        hypothesis, = adapter.archive.iter_records(HypothesisCard)
        candidate, = adapter.archive.iter_records(ActionCandidate)
    before = {name: (adapter.archive.root / name).read_bytes()
              for name in ("hypothesis_cards.jsonl", "action_candidates.jsonl")}
    from trex.work_records import captured_from_evidence
    evidence = runtime.project_evidence(adapter, evidence, actions=[candidate],
        classified_results=[], spawning_actions={}, slots=1,
        current_work=captured_from_evidence(evidence))
    if role == "planner":
        body = json.loads(planner.build_user_prompt(evidence, [to_jsonable(hypothesis)], []))
    else:
        body = json.loads(supervisor.build_user_prompt(evidence, [hypothesis], [candidate]))
    expected_ref = hypothesis_ref(hypothesis, archive_id=adapter.origin)
    assert candidate.hypothesis_refs == [expected_ref]
    source, = runtime.resolve_context_refs(adapter, evidence.task_context, [expected_ref.to_dict()])
    assert source["row"] == to_jsonable(hypothesis)
    assert digest(source["row"]) == expected_ref.row_sha256
    assert {name: (adapter.archive.root / name).read_bytes() for name in before} == before
    return adapter, body, hypothesis, candidate, expected_ref

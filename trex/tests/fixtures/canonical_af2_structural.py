"""Shared builders for the ``canonical_af2_structural`` tests."""
import time

from trex.campaign_profiles import STRUCTURAL_DEFAULT_PROFILE as NEW

STRICT = {"pLDDT": 93.0, "iPAE": 0.1, "binder_scRMSD": 1.0, "ipTM": 0.85}
NATIVE = {"complexa_native_pLDDT": 93.0, "complexa_native_iPAE": 0.1, "complexa_native_binder_scRMSD": 1.0}


def controller(tmp_path, monkeypatch, profile=NEW, *, seed_entry=True, family="fake_generator",
               config_delta=None, candidate_id="g", archive_name="archive", intent_contract=None):
    """A fixed-qualification tranche controller with one reserved launch of ``family``."""
    from trex.af2_observation import file_sha256
    from trex.archive import Archive
    from trex.backends.af2 import canonical_evaluation_seed
    from trex.execution.tranche_controller import TrancheController
    from trex.identity import digest
    from trex.output_identity import chain_sequences
    from trex.schemas import ActionCandidate, TargetConstraint
    from trex.tests.fixtures.tranche_controller import write_pdb
    from trex.tests.fixtures.fake_generator_plugin import register as register_fake_generator
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", profile)
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    pdb = tmp_path / "parent.pdb"
    write_pdb(pdb)
    target_pdb = tmp_path / "target.pdb"
    target_pdb.write_text("".join(line for line in pdb.read_text().splitlines(True)
                                  if line.startswith("ATOM") and line[21] == "A") + "END\n")
    target = TargetConstraint("structural_test", "receptor", chain_ids=["A"])
    mapping = [{"pdb": ["A", n, "", aa], "canonical": n} for n, aa in enumerate(["ALA", "GLY", "CYS"], 1)]
    config = {"schema": "trex.tranche-controller", "mode": "fixed_qualification", "total_gpu_h": 10.0,
              "canonical_evaluation_attempt_cap_s": 60, "observation_profile": profile,
              "target_profile": {"target_id": target.target_id, "target_chains": ["A"], "scope": "fixture",
                                 "structure_sha256": file_sha256(target_pdb),
                                 "sequence_sha256": digest({"A": list(chain_sequences(target_pdb)["A"])}),
                                 "residue_mapping": mapping, "mapping_sha256": digest(mapping)},
              "evaluator_profile": {f"{k}_sha256": digest(k) for k in ["revision", "weights", "settings"]},
              **(canonical_evaluation_seed(profile, 7) if seed_entry else {})}
    archive = Archive(tmp_path / archive_name)
    built = TrancheController(archive, target=target, target_pdb=target_pdb, config=config)
    built.ledger.qualify_evaluator(receipt_sha256=digest("fixture_only"), healthy=True)
    register_fake_generator(monkeypatch)
    candidate = ActionCandidate(candidate_id=candidate_id, parent_result_id=None, method_family=family,
                                config_delta={"resource_lease": {"max_worker_gpu_h": 0.1,
                                                                 "lease_expires_at": time.time() + 600},
                                              **(config_delta or {})},
                                hypothesis_refs=[], **({"intent_contract": intent_contract}
                                                       if intent_contract is not None else {}))
    archive.append(candidate)
    built.reserve_candidates([candidate], request_id="wave:" + candidate_id)
    return built, candidate, pdb, config


def complexa_record(candidate, rid, pdb, *, metrics=None, bins=None, target_id="structural_test"):
    """A parsed Complexa final judged by Complexa's own AF2 check (settings pinned at launch)."""
    from trex.af2_protocol import complexa_inline_scope, protocol_hash
    from trex.schemas import ResultRecord
    sha = protocol_hash(complexa_inline_scope())
    return ResultRecord(rid, [candidate.candidate_id], target_id, candidate.method_family,
                        {**NATIVE, **(STRICT if metrics is None else metrics)}, 0.001, "ok",
                        {"sample_index": "0", "final_emission_ordinal": "0",
                         "strict_score_source": "complexa_af2folding_canonical",
                         "scoring_protocol_status": "complexa_inline_launch_pinned",
                         "scoring_protocol_id": "complexa_af2folding_inline", "scoring_protocol_sha256": sha,
                         "inline_binder_chain": "B",
                         **(bins or {})},
                        {"pdb_path": str(pdb)})

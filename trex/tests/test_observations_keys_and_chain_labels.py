"""Failure boundaries of evaluation keys, R support, pair ipTM, geometry labels and canonical L annotation.

CPU only. Synthetic trimers, no predictor, no GPU.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from trex.af2_chain_identity import resolve_prediction_chains
from trex.af2_observation import file_sha256
from trex.identity import af2_evaluation_key, digest, evaluation_key, evaluation_target
from trex.observations import geometry, ingest, protocols, r_pose
from trex.observations import identity as obs_identity
from trex.tests.fixtures import observation_structures as fx

from trex.tests.fixtures.observations_keys_and_chain_labels import (  # noqa: F401
    CHAINS,
    TARGET_PROFILE,
    EVALUATOR,
    _asymmetric_trimer,
    _geometry_case,
)


POLICY_ID = "r_pose_heuristic_cr050_dockq023_v1"
PROFILE = protocols.r_pose_profile(POLICY_ID)
# ------------------------------------------------------------------ one evaluation-key definition

def _audit():
    return {"prepared_features_sha256": digest("f"), "prepared_msa_sha256": digest("m"),
            "prepared_template_sha256": digest("t"), "reference_atom_map_sha256": digest("a")}


def test_one_evaluation_key_definition_for_canonical_L_and_observations():
    audit = _audit()
    canonical = af2_evaluation_key(molecule=digest("mol"), target_profile=TARGET_PROFILE, input_pose_sha256=digest("p"),
                                   audit=audit, reference_pose_sha256=digest("r"), evaluator=EVALUATOR, seed=0)
    # The stored canonical L keys (whole frozen profile) are unchanged by the shared helper.
    stored = evaluation_key(molecule=digest("mol"), target=TARGET_PROFILE,
                            prepared_input={"pose_sha256": digest("p"), "features_sha256": audit["prepared_features_sha256"],
                                            "msa_sha256": audit["prepared_msa_sha256"],
                                            "template_sha256": audit["prepared_template_sha256"]},
                            metric_reference={"pose_sha256": digest("r"), "atom_map_sha256": audit["reference_atom_map_sha256"]},
                            evaluator=EVALUATOR, seed=0)
    assert canonical == stored
    # An AF2 observation of the same evaluation has the same key.
    observed = obs_identity.af2_evaluation_key(molecule_key=digest("mol"), target=TARGET_PROFILE,
                                               input_pose_sha256=digest("p"), audit=audit,
                                               reference_pose_sha256=digest("r"), evaluator=EVALUATOR)
    assert observed == canonical
    assert obs_identity.target_identity(TARGET_PROFILE) == evaluation_target(TARGET_PROFILE) == TARGET_PROFILE
    # A field outside a 4-field subset (chain set) changes every key kind.
    other = {**TARGET_PROFILE, "target_chains": ["A", "C", "B"]}
    assert obs_identity.af2_evaluation_key(molecule_key=digest("mol"), target=other, input_pose_sha256=digest("p"),
                                           audit=audit, reference_pose_sha256=digest("r"), evaluator=EVALUATOR) != canonical
    spec = obs_identity.sequence_input({"A": "AAA", "B": "AAA", "C": "AAA", "D": "WW"}, ["A", "B", "C", "D"])
    reference = {"pose_sha256": digest("r"), "atom_map_sha256": digest("a")}
    r_keys = {obs_identity.r_evaluation_key(molecule_key=digest("mol"), target=t, sequence_spec=spec, reference=reference,
                                            evaluator=EVALUATOR, seed=0) for t in (TARGET_PROFILE, other)}
    assert len(r_keys) == 2
    with pytest.raises(ValueError, match="Incomplete evaluation identity"):
        evaluation_target({k: v for k, v in TARGET_PROFILE.items() if k != "scope"})


def test_completed_binding_and_tranche_settlement_share_the_key_rule():
    """observation_binding and the tranche controller both call trex.identity.af2_evaluation_key."""
    import inspect
    from trex import observation_binding
    from trex.execution import tranche_controller
    assert "af2_evaluation_key(" in inspect.getsource(observation_binding.verify_completed_binding)
    assert "af2_evaluation_key(" in inspect.getsource(tranche_controller.TrancheController._verified_evaluation)


# ------------------------------------------------------------------ one R_support rule

def _write_json(path, value):
    path.write_text(json.dumps(value))
    return {"path": str(path), "sha256": file_sha256(path)}


def _r_state(tmp_path, aggregate):
    design_sha, mk = digest("design"), digest("molecule")
    receipt = _write_json(tmp_path / "r_receipt.json", {"aggregate": aggregate, "r_pose_policy_id": POLICY_ID})
    state = {"obligations": {"o1": {"status": "complete", "canonical_primary": True, "molecule_key": mk,
                                    "frozen_input": {"file_sha256": design_sha}}},
             "advisory_observations": {"r1": {"observation_id": "r1", "kind": "complex_prediction", "protocol_id": "esmfold2_complex_prediction",
                                              "molecule_key": mk, "status": "complete",
                                              "frozen_input": {"file_sha256": design_sha}, "receipt": receipt}}}
    return state, mk


# ------------------------------------------------------------------ invalid sample / pair ipTM

def _complex(path, *, binder_angle=300., binder_sequence=fx.BINDER_SEQUENCE):
    return fx.write_pdb(path, {**fx.trimer(), "D": fx.binder(binder_sequence, angle=binder_angle)})


def _r_case(tmp_path, *, published, broken=(), qualified=True):
    out = tmp_path / "r_out"
    out.mkdir(parents=True)
    reference = _complex(tmp_path / "reference.pdb")
    n = 3 * len(fx.TARGET_SEQUENCE) + len(fx.BINDER_SEQUENCE)
    meta = []
    for seed in published:
        pdb = _complex(out / f"sample_{seed}.pdb", binder_sequence="G" * 8 if seed in broken else fx.BINDER_SEQUENCE)
        np.savez_compressed(out / f"confidence_{seed}.npz", plddt_fraction=np.full(n, .8), pae=np.full((n, n), 5.))
        (out / f"assessment_{seed}.json").write_text(json.dumps({"metrics": {"esmfold2_r_multichain_iptm": .5}}))
        meta.append({"seed": seed, "pdb": pdb.name, "confidence": f"confidence_{seed}.npz",
                     "assessment": f"assessment_{seed}.json", "files": {}})
    launch = out / "launch.json"
    launch.write_text("{}")
    qualification = None
    if qualified:
        qualification = _write_json(tmp_path / "policy_q.json", {
            "schema": "trex.r-pose-policy-qualification.v1", "r_pose_policy_id": POLICY_ID,
            "profile_sha256": digest(PROFILE), "status": "qualified"})
    sequences = [[c, fx.TARGET_SEQUENCE] for c in CHAINS] + [["D", fx.BINDER_SEQUENCE]]
    record = {"observation_id": "r1", "request_key": digest("rk"), "request_identity_sha256": digest("ri"),
              "kind": "complex_prediction", "protocol_id": "esmfold2_complex_prediction",
              "protocol_spec_sha256": protocols.spec_sha256("esmfold2_complex_prediction"), "molecule_key": digest("mol"),
              "input_ref": {"local_id": "x"},
              "frozen_input": {"sample_seeds": [0, 1, 2], "reference_path": str(reference),
                               "reference_sha256": file_sha256(reference),
                               "sequence_input": {"chains": sequences, "msa": "query_only", "templates": "none"},
                               "target_chains": CHAINS, "binder_chain": "D",
                               "design_chain_map": {"target_chains": CHAINS, "binder_chain": "D"},
                               "r_pose_policy": {"profile_id": POLICY_ID, "qualification": qualification},
                               "target_profile": TARGET_PROFILE,
                               "reference_identity": {"pose_sha256": digest("rp"), "atom_map_sha256": digest("ra")},
                               "r_evaluator": EVALUATOR}}
    row = SimpleNamespace(artifacts={"output_dir": str(out), "samples": json.dumps(meta), "method_launch": str(launch)})
    return record, row


def test_one_invalid_published_sample_completes_inconclusive(tmp_path):
    record, row = _r_case(tmp_path, published=[0, 1, 2], broken={2})
    body, metrics = ingest._r(None, record, 1, row)
    assert body["status"] == "complete" and "incomplete_reason" not in body
    assert [s["mapping_status"] for s in body["samples"]] == ["complete", "complete", "invalid"]
    assert body["aggregate"]["inconclusive_reason"] == "missing_or_invalid_samples"
    assert body["pose_support"] == "inconclusive_or_unavailable" and body["aggregate"]["label_category"] == "inconclusive"
    assert len(body["evaluation_keys"]) == 3 and metrics["complete_samples"] == 2.0
    # The same three valid samples: support under the qualified policy.
    record, row = _r_case(tmp_path / "clean", published=[0, 1, 2])
    clean, _ = ingest._r(None, record, 1, row)
    assert clean["status"] == "complete" and clean["pose_support"] == "design_consistent"


def test_unpublished_sample_is_an_execution_failure_classified_from_the_worker(tmp_path, monkeypatch):
    record, row = _r_case(tmp_path, published=[0, 1])
    body, _ = ingest._r(None, record, 1, row)
    assert body["status"] == "incomplete" and body["incomplete_reason"].startswith("missing_samples")
    # Settlement: unpublished samples are classified from the worker process (transient
    # classes retry once); any other incomplete parsed row keeps the terminal receipt class.
    from trex.observations import evaluation  # the observation settle path classifies here
    monkeypatch.setattr(evaluation, "classify_evaluation_failure",
                        lambda slot, exc: f"classified:{exc.failure_class}")
    finished = []
    monkeypatch.setattr(ingest.observation_ledger, "finish", lambda *a, **k: finished.append(k))

    def settle(bins):
        rows = [SimpleNamespace(parent_ids=["cand"], bins={"observation_id": "r1", "evaluation_status": "incomplete",
                                                           "observation_native_output": "present", **bins},
                                artifacts={})]
        state = {"advisory_observations": {"r1": {"attempts": [{"token": "t"}]}}}
        adapter = SimpleNamespace(ledger=SimpleNamespace(read=lambda: state), origin="o",
                                  archive=SimpleNamespace(iter_records=lambda cls: rows))
        slot = SimpleNamespace(cand=SimpleNamespace(candidate_id="cand", config_delta={"observation_id": "r1", "attempt": 1}))
        ingest.settle(adapter, slot, cumulative_gpu_h=.1, final=True)
        return finished[-1]

    unpublished = settle({"observation_failure_stage": "missing_samples",
                          "observation_incomplete_reason": body["incomplete_reason"]})
    assert unpublished["failure_class"] == "classified:missing_receipt"
    assert unpublished["failure_reason"].endswith(body["incomplete_reason"])
    assert settle({"observation_error": "ValueError: Frozen R pose reference changed"})["failure_class"] == "classified:receipt"


# ------------------------------------------------------------------ geometry labels and status

def test_design_labels_are_assigned_by_permutation_fit_not_file_position(tmp_path):
    reference = geometry.review(*_geometry_case(tmp_path / "ref"))
    # Same coordinates and file order A,B,C, but file chain A carries campaign B's protomer, B carries C, C carries A.
    adapter, obligation, report = _geometry_case(tmp_path / "rot", carries=("B", "C", "A"))
    rotated = geometry.review(adapter, obligation, report)
    assignment = rotated["chain_assignment"]["frozen_design_input"]
    assert assignment["selected"] == {"A": "C", "B": "A", "C": "B"} and not assignment["file_order_identity"]
    assert assignment["target_ca_rmsd_A"] < 1e-3 and assignment["margin_to_next_A"] > .5
    assert rotated["chain_assignment"]["canonical_L_prediction"]["campaign_to_prediction"] == {"A": "C", "B": "A", "C": "B"}
    for structure in ("frozen_design_input", "canonical_L_prediction"):
        assert rotated["flags"][structure] == reference["flags"][structure]
    assert reference["flags"]["frozen_design_input"]["configured_cleft_engaged"]
    assert reference["flags"]["frozen_design_input"]["protomers_contacted"] == ["A", "C"]
    # File-position labels would name another protomer pair as the configured cleft.
    from trex.observations.structure import read_chains, sequence
    target = read_chains(adapter.target_pdb)
    naive = geometry.structure_flags(Path(obligation["frozen_input"]["path"]), chain_map={c: c for c in CHAINS},
                                     binder_chain="D", campaign_chains=CHAINS,
                                     target_sequences={c: sequence(target[c]) for c in CHAINS},
                                     hotspots=geometry.hotspot_ordinals(adapter.target_pdb, ["A3", "C3"], CHAINS),
                                     definition=protocols.geometry_definition())
    assert naive["protomers_contacted"] == ["B", "C"] and not naive["configured_cleft_engaged"]


def test_prediction_uses_af2_chain_map_when_design_labels_differ(tmp_path):
    """Binder A + targets B,C,D in the design; prediction A,B,C + D."""
    adapter, obligation, report = _geometry_case(tmp_path, design_labels=("B", "C", "D"), design_binder="A",
                                                 binder_first=True)
    body = geometry.review(adapter, obligation, report)
    assert body["status"] == "review_required" and "prediction_mapping_error" not in body
    assert body["chain_assignment"]["canonical_L_prediction"]["campaign_to_prediction"] == {"A": "A", "B": "B", "C": "C"}
    assert body["flags"]["canonical_L_prediction"] == body["flags"]["frozen_design_input"]
    assert body["definition_sha256"] == geometry.definition_sha256(None) and body["algorithm"] == geometry.ALGORITHM


def test_only_design_mapping_errors_block(tmp_path):
    # Prediction labels unresolved -> review_required with design flags kept (never blocked).
    adapter, obligation, report = _geometry_case(tmp_path / "pred")
    value = json.loads(report.read_text())
    value.pop("prediction_chains")
    value["prediction_chain_error"] = "Input binder has no unique prediction sequence match"
    report.write_text(json.dumps(value))
    body = geometry.review(adapter, obligation, report)
    assert body["status"] == "review_required" and body["prediction_mapping_error"].startswith("prediction_mapping_unresolved")
    assert set(body["flags"]) == {"frozen_design_input"}
    # Segment order not proven by the runner -> review_required.
    adapter, obligation, report = _geometry_case(tmp_path / "proof")
    value = json.loads(report.read_text())
    value["metric_scope"] = {}
    report.write_text(json.dumps(value))
    assert geometry.review(adapter, obligation, report)["status"] == "review_required"
    # Configuration (hotspot) error -> review_required.
    adapter, obligation, report = _geometry_case(tmp_path / "config", hotspots=("A99", "C3"))
    body = geometry.review(adapter, obligation, report)
    assert body["status"] == "review_required" and body["status_basis"].startswith("configuration_error")
    # The frozen design itself is mis-mapped -> blocked.
    adapter, obligation, report = _geometry_case(tmp_path / "design")
    obligation["frozen_input"]["chain_map"]["binder_chain"] = "E"
    body = geometry.review(adapter, obligation, report)
    assert body["status"] == "blocked" and body["status_basis"].startswith("design_mapping_error")


def test_rule_profile_never_clears_with_an_unresolved_prediction(tmp_path):
    adapter, obligation, report = _geometry_case(tmp_path / "clean", rules="c3_homotrimer_geometry_rules_v1")
    value = json.loads(report.read_text())
    value["prediction_chain_error"] = "unresolved"
    report.write_text(json.dumps(value))
    assert geometry.review(adapter, obligation, report)["status"] == "review_required"
    # Close contacts do not override unknown prediction identity with a clash veto.
    adapter, obligation, report = _geometry_case(tmp_path / "clash", rules="c3_homotrimer_geometry_rules_v1",
                                                 binder_kwargs={"radius": 5.6, "angle": 2.})
    value = json.loads(report.read_text())
    value["prediction_chain_error"] = "unresolved"
    report.write_text(json.dumps(value))
    body = geometry.review(adapter, obligation, report)
    assert body["status"] == "review_required"
    assert body["status_basis"].startswith("prediction_mapping_unresolved")


def test_receipts_carry_a_definition_hash_and_stale_automated_receipts_never_count(tmp_path, monkeypatch):
    from trex.proton.registry import geometry_status
    adapter, obligation, report = _geometry_case(tmp_path)
    path = geometry.receipt_path(adapter, obligation, None)
    assert path.name.endswith(f"__flags_only__{geometry.definition_sha256(None)[:16]}.json")
    evidence = tmp_path / "flags.txt"
    evidence.write_text("x")
    subject = obligation["frozen_input"]["file_sha256"]
    target = digest(TARGET_PROFILE)
    stale = {"schema": geometry.SCHEMA, "subject_sha256": subject, "target_profile_sha256": target, "status": "blocked",
             "automated": True, "rule_profile": None,
             "review": {"reviewer": "automated:c3_homotrimer_geometry_flags_v1", "rationale": "mapping_error: old labels",
                        "files": {str(evidence): file_sha256(evidence)}}}
    registry = adapter.archive.root / "proton_registry" / "geometry_reviews"
    registry.mkdir(parents=True)
    (registry / "old.json").write_text(json.dumps(stale))  # receipt without a definition hash
    status = geometry_status(adapter.archive.root, subject_sha256s=[subject], target_profile_sha256=target)
    assert status["status"] == "review_required" and status["reason"] == "automated_geometry_review_outdated_definition"
    assert status["reviews"][0]["stale_definition"] is True
    written = geometry.write(adapter, geometry.review(adapter, obligation, report), path)
    assert written["published"] and written["status"] == "review_required"
    status = geometry_status(adapter.archive.root, subject_sha256s=[subject], target_profile_sha256=target)
    assert status["status"] == "review_required" and status["reason"] == "bound_review_requires_review"
    # A later definition change makes this receipt stale too and moves the receipt path.
    monkeypatch.setattr(geometry, "ALGORITHM", geometry.ALGORITHM + "_next")
    geometry._current_definition.cache_clear()
    try:
        assert geometry.receipt_path(adapter, obligation, None) != path
        assert not geometry.receipt_definition_current(json.loads(path.read_text()))
    finally:
        monkeypatch.undo()
        geometry._current_definition.cache_clear()
    assert geometry.receipt_definition_current(json.loads(path.read_text()))


# ------------------------------------------------------------------ canonical L needs tranche annotation

def test_canonical_observation_profile_requires_sequence_tranches():
    from trex.campaign.execution_policy import ExecutionConfig
    for profile in ("canonical_af2_target_aligned", "canonical_af2_binder_aligned"):
        goal = "target_frame_campaign" if profile == "canonical_af2_target_aligned" else "structural_campaign"
        information = "target_frame_task_context" if goal == "target_frame_campaign" else "structural_task_aware"
        with pytest.raises(ValueError, match="requires sequence tranches"):
            ExecutionConfig.parse({"canonical_observation_profile": profile, "af2_protocol": "af2_refold",
                                   "campaign_goal_profile": goal, "information_profile": information,
                                   "planner_card_profile": "hypothesis_cards", "controller_policy": "llm_adaptive",
                                   "evaluation_policy": "legacy"})
    assert ExecutionConfig.parse({"tranche_config_path": "fixture-prepared.json"}).canonical_observation_profile == "canonical_af2_structural_target_aligned"

"""Prepared-chain R diagnostics and automatic policy; no predictor execution."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from trex.observations import automatic, ingest, protocols, r_pose, requests
from trex.tests.fixtures import observation_structures as fx

PID = "esmfold2_complex_prediction"


@pytest.mark.parametrize("targets", [("A",), ("A", "B"), ("A", "B", "C")])
@pytest.mark.parametrize("with_pair", [True, False])
def test_prepared_correspondence_preserves_chain_identity(tmp_path, targets, with_pair):
    sequences = {c: fx.TARGET_SEQUENCE if i == 0 else fx.MOUSE_SEQUENCE
                 for i, c in enumerate(targets)}
    binder = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[len(targets)]
    chains = {c: fx.protomer(sequences[c], angle=120 * i) for i, c in enumerate(targets)}
    # The shared trimer fixture puts each protomer's CAs on a line. Bend it for
    # a uniquely defined monomer fit; do not weaken the degenerate-fit check.
    chains = {c: [(n, aa, {a: xyz + np.array([.4 * (i % 3), .3 * (i % 2), 0.])
                           for a, xyz in atoms.items()}) for i, (n, aa, atoms) in enumerate(rows)]
              for c, rows in chains.items()}
    pose = fx.write_pdb(tmp_path / "pose.pdb", {**chains, binder: fx.binder(angle=0.)})
    n = sum(map(len, sequences.values())) + len(fx.BINDER_SEQUENCE)
    confidence = {"plddt_fraction": np.full(n, .8), "pae": np.ones((n, n))}
    if with_pair:
        confidence["pair_chains_iptm"] = np.full((len(targets)+1, len(targets)+1), .6)
    value = r_pose.sample_diagnostics(
        prediction=pose, reference=pose, campaign=list(targets), prediction_binder=binder,
        reference_map={c: c for c in targets}, reference_binder=binder,
        sequences={**sequences, "binder": fx.BINDER_SEQUENCE}, confidence=confidence,
        chain_policy="prepared_chain_identity_v1")
    assert value["mapping_status"] == "complete"
    assert len(value["chain_permutation"]["fits"]) == 1
    assert value["chain_permutation"]["selected"] == {c: c for c in targets}
    assert value["binder_ca_rmsd_after_target_fit_A"] == pytest.approx(0., abs=1e-6)
    assert value["binder_plddt"] == pytest.approx(80)
    assert value["contact_recovery"] == 1
    assert r_pose.label(value, None) is None
    if with_pair:
        assert set(value["binder_target_pair_iptm"]) == set(targets)
        assert "A,B,C" not in value["binder_target_pair_iptm_definition"]


def test_common_automatic_binding_and_spec():
    policy = dict(profile="new_su_fast_check", protocol_id=PID, model="esmfold2_fast",
                  seed=0, max_gpu_fraction=.05)
    automatic.validate_binding(policy, {PID: {"sample_seeds": [0], "sample_models": ["esmfold2_fast"]}})
    assert automatic.summary({"total_gpu_h": 48}, policy)["max_gpu_h"] == pytest.approx(2.4)
    assert PID in protocols.registered()
    assert protocols.spec(PID)["strict_or_SU"] is False
    assert protocols.spec(PID)["campaign_observation_profile"] == "canonical_af2_binder_aligned"
    assert protocols.spec(PID)["chain_policy"] == "prepared_chain_identity_v1"
    root = Path(__file__).resolve().parents[2]
    assert json.loads((root / protocols.BUNDLE_RESOURCE.replace("data/", "")).read_text()) == protocols.bundle()


def test_target_specific_support_policy_not_silently_transferred():
    with pytest.raises(requests.ObservationRejected, match="target-specific"):
        requests._full_ecd(None, None, None, {}, {"protocol_id": PID},
                           {"config": {"r_pose_policy": {"profile_id": "design_pose_support_v1"}}})


def test_canonical_pose_diagnostic_uses_explicit_policy(tmp_path, monkeypatch):
    from trex.af2_observation import file_sha256
    pose = tmp_path / "pose.pdb"
    pose.write_text("fixture")
    calls = []
    def diagnose(**kw):
        calls.append(kw)
        return {"mapping_status": "complete"}
    monkeypatch.setattr(r_pose, "sample_diagnostics", diagnose)
    out = ingest._l_pose_diagnostics(
        {"canonical_L_pose": {"path": str(pose), "sha256": file_sha256(pose),
                              "target_chains": ["A"], "binder_chain": "B"}},
        pose, ["A"], "B", {}, {"heavy_atom_contact_A": 5, "interface_residue_A": 10},
        chain_policy="prepared_chain_identity_v1")
    assert out["mapping_status"] == "complete"
    assert calls[0]["chain_policy"] == "prepared_chain_identity_v1"


def test_native_monomer_chain_plan_rejects_sequence_drift():
    from trex.methods.catalog import import_plugin
    native = import_plugin("trex_esmfold2_r.native")
    launch = {"target": {"chain": "A", "sequence": "AAG"}, "parent": {"binder_sequence": "WY"},
              "protocol": {"observation": {"sequence_input": {"chains": [["A", "AAG"], ["B", "WY"]]}}}}
    assert native.chain_plan(launch) == (["A", "B"], ["AAG", "WY"])
    launch["target"]["sequence"] = "AAA"
    with pytest.raises(ValueError, match="frozen observation"):
        native.chain_plan(launch)


def test_generic_ingestion_has_raw_diagnostics_without_modern_endpoints(tmp_path):
    from trex.tests.fixtures.r_pose_support_and_evidence import _r_case
    record, row = _r_case(tmp_path, models=("esmfold2_fast",))
    record.update(protocol_id=PID, protocol_spec_sha256=protocols.spec_sha256(PID))
    record["frozen_input"]["r_pose_policy"] = None
    body, metrics = ingest._r(None, record, 1, row)
    assert body["status"] == "complete"
    assert metrics["complete_samples"] == 3
    assert body["experimental_endpoints"] == {}
    assert body["strict_or_SU"] is False and body["canonical_primary"] is False
    assert body["pose_support"] == "inconclusive_or_unavailable"
    assert all(len(s["chain_permutation"]["fits"]) == 1 for s in body["samples"])
    assert all(s["vs_canonical_pose"]["mapping_status"] == "complete" for s in body["samples"])


def test_visibility_and_admission_agree_on_unqualified_pose_policy(monkeypatch):
    monkeypatch.setattr(protocols, "_adapter_registered", lambda family: True)
    adapter = SimpleNamespace(observation_profile="canonical_af2_binder_aligned")
    assert protocols.runtime_problems(adapter, PID, {"attempt_cap_s": 600}) == []
    assert protocols.runtime_problems(adapter, PID, {"attempt_cap_s": 600, "r_pose_policy": {"profile_id": "design_pose_support_v1"}}) == ["target_specific_pose_support_policy_not_transferred"]

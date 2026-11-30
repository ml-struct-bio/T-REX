"""R for redesign children, the design-pose support rule, and R evidence that accumulates.

CPU only. Synthetic trimers (trex.tests.fixtures.observation_structures), no predictor, no GPU.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from trex.af2_observation import file_sha256
from trex.identity import RecordRef, digest, pose_identity
from trex.observations import ingest, memory, protocols, r_pose
from trex.observations.identity import r_evaluation_key
from trex.observations.requests import ObservationRejected, _full_ecd, _r_sample_plan
from trex.observations.structure import StructureMappingError
from trex.tests.fixtures import observation_structures as fx

from trex.tests.fixtures.r_pose_support_and_evidence import (  # noqa: F401
    CHAINS,
    TARGET_PROFILE,
    EVALUATOR,
    CHILD,
    PARENT,
    _complex,
    _r_case,
)


SUPPORT = protocols.r_pose_profile(r_pose.SUPPORT_RULE)
ARCH = "00000000-0000-4000-8000-000000000001"
def _diagnostics(prediction, reference, **kw):
    return r_pose.sample_diagnostics(prediction=prediction, reference=reference, campaign=CHAINS,
                                     prediction_binder="D", reference_map={c: c for c in CHAINS},
                                     reference_binder="D",
                                     sequences={**{c: fx.TARGET_SEQUENCE for c in CHAINS}, "binder": CHILD}, **kw)


# ------------------------------------------------------------------ redesign child vs design pose

def test_redesign_child_is_compared_with_the_pose_it_was_designed_on(tmp_path):
    parent_pose = _complex(tmp_path / "parent.pdb", binder_sequence=PARENT)
    prediction = _complex(tmp_path / "pred.pdb")
    value = _diagnostics(prediction, parent_pose)
    assert value["mapping_status"] == "complete"
    assert value["reference_binder_sequence_differs"] is True and value["reference_binder_sequence"] == PARENT
    assert value["binder_ca_rmsd_after_target_fit_A"] == pytest.approx(0., abs=1e-6)
    assert value["ca8_jaccard"] == pytest.approx(1.0)
    own = _diagnostics(prediction, _complex(tmp_path / "own.pdb"))
    assert own["reference_binder_sequence_differs"] is False and "reference_binder_sequence" not in own


def test_unequal_reference_binder_length_and_changed_prediction_stay_invalid(tmp_path):
    prediction = _complex(tmp_path / "pred.pdb")
    with pytest.raises(StructureMappingError, match="residue-index correspondence is impossible"):
        _diagnostics(prediction, _complex(tmp_path / "longer.pdb", binder_sequence=PARENT + "G"))
    with pytest.raises(StructureMappingError, match="Binder chain missing or changed"):
        _diagnostics(_complex(tmp_path / "other.pdb", binder_sequence=PARENT), _complex(tmp_path / "ref.pdb"))


def _reference_ca_jaccard(qT, qB, rT, rB, cutoff=8.0):
    """Independent reference CA-8 A site Jaccard on {key: (CA, heavy)} dicts."""
    common = [k for k in qT if k in rT]

    def site(T, B):
        t = np.array([T[k][0] for k in common])
        b = np.array([v[0] for v in B.values()])
        d = np.linalg.norm(t[:, None] - b[None], axis=-1)
        return {common[i] for i in np.flatnonzero((d <= cutoff).any(1))}
    a, b = site(qT, qB), site(rT, rB)
    return len(a & b) / len(a | b) if (a | b) else 0.0


@pytest.mark.parametrize("angle", [300., 320., 60.])
def test_ca8_jaccard_matches_the_reference_definition(tmp_path, angle):
    reference = _complex(tmp_path / "ref.pdb")
    prediction = _complex(tmp_path / f"pred_{angle}.pdb", binder_angle=angle)
    value = _diagnostics(prediction, reference)
    perm = value["chain_permutation"]["selected"]          # predicted chain -> reference chain
    chains = {c: fx.trimer()[c] for c in CHAINS}

    def keyed(targets, label):
        return {(label[c], n): (atoms["CA"], None) for c in CHAINS for n, _, atoms in targets[c]}
    pred_binder = {i: (atoms["CA"], None) for i, (_, _, atoms) in enumerate(fx.binder(CHILD, angle=angle))}
    ref_binder = {i: (atoms["CA"], None) for i, (_, _, atoms) in enumerate(fx.binder(CHILD))}
    expected = _reference_ca_jaccard(keyed(chains, perm), pred_binder, keyed(chains, {c: c for c in CHAINS}),
                                   ref_binder)
    assert value["ca8_jaccard"] == pytest.approx(expected)


# ------------------------------------------------------------------ design-pose support rule

def test_support_verdict_is_the_esmfold2_support_rule():
    t = SUPPORT["models"]["esmfold2_full"]
    assert t == {"iptm_min": 0.5, "binder_plddt_min": 70, "ca8_jaccard_min": 0.4}
    ok = {"mapping_status": "complete", "native_iptm_all_chains": 0.5, "binder_plddt": 70.0, "ca8_jaccard": 0.4}
    assert r_pose.support_verdict(ok, t)[0] == "support"                    # inclusive boundaries
    assert r_pose.support_verdict({**ok, "ca8_jaccard": 0.39}, t)[0] == "no_support"
    assert r_pose.support_verdict({**ok, "native_iptm_all_chains": None}, t)[0] == "no_support"  # missing fails
    assert r_pose.support_verdict({"mapping_status": "invalid"}, t) == ("invalid", {})
    assert SUPPORT["min_supporting_models"] == 2
    assert SUPPORT["not_available_in_trex"]["boltz2"] == {"iptm_min": 0.6, "recall_min": 0.5,
                                                          "reason": "no T-REX Boltz-2 observation backend"}


@pytest.mark.parametrize("verdicts,expected", [
    (["support", "support", "no_support"], "support"),
    (["support", "no_support", "no_support"], "no_support"),
    (["support", "no_support", "invalid"], "inconclusive"),        # 1:1 split: no majority
    (["invalid", "invalid", "invalid"], "inconclusive"),           # no valid seed
])
def test_per_model_majority_of_valid_seeds(verdicts, expected):
    samples = [{"seed": i, "model": "esmfold2_full", "support_verdict": v} for i, v in enumerate(verdicts)]
    out = r_pose.support_summary(samples, SUPPORT, {"per_model_aggregate": "majority_of_valid_seeds"})
    model = out["models"]["esmfold2_full"]
    assert model["aggregate"] == expected
    assert model["n_valid"] == sum(v != "invalid" for v in verdicts)
    if expected == "inconclusive":
        assert model["inconclusive_reason"] in {"valid_seeds_split_without_majority", "no_valid_seed"}
    assert out["per_model_aggregate_status"] == "configured_profile_rule"
    assert r_pose.support_summary(samples, SUPPORT, {})["models"]["esmfold2_full"]["aggregate"] is None


def test_sample_plan_comes_from_configuration():
    spec = protocols.spec("esmfold2_complex_prediction")
    assert _r_sample_plan(spec, {}) == (spec["sample_budget"]["seeds"], ["esmfold2_full"])   # original contract
    assert _r_sample_plan(spec, {"sample_seeds": [0, 1, 2], "sample_models": ["esmfold2_full", "esmfold2_fast"]}) == (
        [0, 1, 2], ["esmfold2_full", "esmfold2_fast"])
    for bad in ({"sample_seeds": [0, 2]}, {"sample_models": ["boltz2"]}, {"sample_models": []}):
        with pytest.raises(ObservationRejected):
            _r_sample_plan(spec, bad)


def test_redesign_child_R_completes_with_per_model_verdicts_and_L_pose_agreement(tmp_path):
    record, row = _r_case(tmp_path, angles={("esmfold2_fast", 2): 60.})
    body, metrics = ingest._r(None, record, 1, row)
    assert body["status"] == "complete" and "invalid_samples" not in body
    assert [s["mapping_status"] for s in body["samples"]] == ["complete"] * 6
    assert all(s["reference_binder_sequence_differs"] for s in body["samples"])
    full, fast = body["support"]["models"]["esmfold2_full"], body["support"]["models"]["esmfold2_fast"]
    assert (full["n_support"], full["n_valid"], full["aggregate"]) == (3, 3, "support")
    assert fast["n_valid"] == 3 and fast["aggregate"] in {"support", "no_support"}
    assert body["samples"][0]["vs_canonical_pose"]["binder_ca_rmsd_after_target_fit_A"] == pytest.approx(0., abs=1e-6)
    # R_support keeps its own (label) semantics: the support policy defines no pose labels.
    assert body["pose_support"] == "inconclusive_or_unavailable"
    assert body["aggregate"]["inconclusive_reason"] == r_pose.SUPPORT_POLICY_NO_LABELS
    assert len(body["evaluation_keys"]) == 6 and len(set(body["evaluation_keys"])) == 6
    assert metrics == {"complete_samples": 6.0, "planned_samples": 6.0}


def test_invalid_published_sample_keeps_R1_8_status_and_its_reason_is_visible(tmp_path):
    record, row = _r_case(tmp_path, broken={("esmfold2_full", 1)}, l_pose=False)
    body, _ = ingest._r(None, record, 1, row)
    assert body["status"] == "complete" and "incomplete_reason" not in body
    assert body["invalid_samples"] == [{"model": "esmfold2_full", "seed": 1,
                                        "reason": "StructureMappingError: Binder chain missing or changed"}]
    full = body["support"]["models"]["esmfold2_full"]
    assert (full["n_valid"], full["n_invalid"], full["aggregate"]) == (2, 1, "support")
    assert "vs_canonical_pose" not in body["samples"][0]
    assert body["canonical_L_pose"]["status"] == "unavailable"


# ------------------------------------------------------------------ accumulation in the EvidenceSummary

def _receipt(tmp_path, name, body):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(body))
    return {"path": str(path), "sha256": file_sha256(path)}


def _result(rid, family, artifacts=None, **bins):
    from trex.schemas import ResultRecord
    metrics = ({"pLDDT": 91.0, "iPAE": 0.2, "binder_scRMSD": 1.0, "iptm": 0.85}
               if family == "structure_refilter" else {})
    return ResultRecord(result_id=rid, parent_ids=[], target_id="t", method_family=family, 
                        metrics=metrics,   gpu_h=0.1, exit_status="ok",
                        bins=bins, artifacts=dict(artifacts or {}))


def _L_confidence(tmp_path, pae_value=0.5, target_length=10, binder_length=5):
    n = target_length + binder_length
    path = tmp_path / "af2_confidence.npz"
    np.savez_compressed(path, pae_A=np.full((n, n), pae_value), target_length=np.asarray(target_length))
    return {"af2_confidence_file": str(path), "af2_confidence_sha256": file_sha256(path)}


def _ref(local):
    return {"archive_id": ARCH, "kind": "result", "local_id": local, "row_sha256": digest(local)}


def _state(tmp_path, *, n_mouse=20):
    record, row = _r_case(tmp_path / "r")
    body, _ = ingest._r(None, record, 1, row)
    observations = {"r1": {**record, "status": "complete", "queued_at": 1000.0, "barrier_contract": "advisory_non_blocking",
                           "evaluation_keys": body["evaluation_keys"], "failure_reason": None, "failure_class": None,
                           "receipt": _receipt(tmp_path, "r1", body),
                           "requests": [{"decision_id": "tick:tick005", "request_id": "R_1", "hypothesis_id": "h5"}],
                           "frozen_input": {**record["frozen_input"], "source_ref": _ref("mpnn_child")}}}
    for i in range(n_mouse):
        oid = f"m{i:02d}"
        observations[oid] = {"observation_id": oid, "kind": 'mouse_refold', "protocol_id": "mouse_af2_refold",
                             "molecule_key": digest(oid), "status": "complete", "queued_at": 2000.0 + i,
                             "barrier_contract": "advisory_non_blocking", "request_key": digest(oid + "k"),
                             "input_ref": _ref(f"px{i}"), "evaluation_keys": [digest(oid + "e")],
                             "failure_reason": None, "failure_class": None,
                             "receipt": _receipt(tmp_path, oid, {"metrics": {"mouse_pLDDT": 80.0 + i}}),
                             "requests": [{"decision_id": "tick:tick006", "request_id": f"M_{i}"}],
                             "frozen_input": {"source_ref": _ref(f"px{i}")}}
    state = {"archive_id": ARCH, "batches": {}, "advisory_observations": observations,
             "obligations": {"o1": {"obligation_id": "o1", "source_ref": _ref("mpnn_child"), "status": "complete",
                                    "receipt_ref": _ref("L1"), "evaluation_key": digest("L1key")}}}
    results = {"mpnn_child": _result("mpnn_child", "proteinmpnn_redesign"),
               "L1": _result("L1", "structure_refilter", _L_confidence(tmp_path), canonical_evaluation_class="strict",
                             af2_self_aligned_binder_rmsd_A="0.9"),
               **{f"px{i}": _result(f"px{i}", "pxdesign") for i in range(n_mouse)}}
    return state, results


def test_R_evidence_accumulates_with_exact_refs_and_separate_windows(tmp_path):
    state, results = _state(tmp_path)
    out = memory.build(state, results)
    r = out["advisory_prediction_designs"]
    assert r["shown"] == r["total"] == 1                   # 20 newer mouse rows never push R out
    mouse = out["advisory_mouse_designs"]
    assert (mouse["shown"], mouse["total"], mouse["omitted"]) == (16, 20, 4)
    assert mouse["items"][-1]["observation_id"] == "m19"   # newest last
    entry = r["items"][0]
    assert entry["design_ref"] == _ref("mpnn_child") and entry["generating_family"] == "proteinmpnn_redesign"
    assert entry["af2_refold"]["result_ref"] == _ref("L1") and entry["af2_refold"]["canonical_evaluation_class"] == "strict"
    assert entry["af2_refold"]["evaluation_key"] == digest("L1key")
    assert entry["complex_prediction"]["seeds"] == [0, 1, 2] and entry["complex_prediction"]["models"] == ["esmfold2_full", "esmfold2_fast"]
    consistency = entry["complex_prediction"]["consistency"]
    af2 = consistency["canonical_af2"]
    assert (af2["rule"], af2["verdict"], af2["canonical_evaluation_class"]) == (r_pose.AF2_GATE_RULE, "support", "strict")
    assert af2["inputs"]["scRMSD_frame"] == "target_c3_min" and af2["inputs"]["iptm"] == 0.85
    assert af2["inputs"]["ipsae_min"] == pytest.approx(1 / (1 + (0.5 / r_pose._ipsae_d0(10)) ** 2))
    assert consistency["n_supporting_models"] == 1 + sum(
        v == "support" for v in (consistency["models"]["esmfold2_full"], consistency["models"]["esmfold2_fast"]))
    assert consistency["min_supporting_models"] == 2
    # The detail ref is the exact snapshot ref of ingest.context_entries.
    record = state["advisory_observations"]["r1"]
    assert entry["detail_ref"] == RecordRef(ARCH, "receipt", "observation:r1",
                                            digest(memory.snapshot_row(record, memory.receipt_body(record)))).to_dict()
    family = out["advisory_observation_summary"]["kinds"]["complex_prediction"]["by_generating_family"]["proteinmpnn_redesign"]
    assert family["observations"] == 1 and family["per_model_aggregate"]["canonical_af2"] == {"support": 1}
    assert out["advisory_observation_summary"]["kinds"]["mouse_refold"]["by_generating_family"]["pxdesign"]["designs"] == 20


def test_advisory_results_are_keyed_by_design_and_canonical_L_rows(tmp_path):
    """Every design's latest result per protocol, not windowed, in the compact row form."""
    state, results = _state(tmp_path)
    assert "advisory_by_ref" not in memory.build(state, results)  # EvidenceSummary fields only by default
    built = memory.build(state, results, rows=True)
    by_ref = built.pop("advisory_by_ref")
    assert built == memory.build(state, results)
    assert set(by_ref) == {"mpnn_child", "L1", *(f"px{i}" for i in range(20))}  # all 20 mouse, not 16
    entry = built["advisory_prediction_designs"]["items"][0]
    (row,) = by_ref["L1"]
    assert by_ref["mpnn_child"] == [row]  # the design and its canonical L row show the same result
    consistency = entry["complex_prediction"]["consistency"]
    assert row == {"kind": "complex_prediction", "protocol_id": entry["protocol_id"], "status": "complete",
                   "pose_support": entry["complex_prediction"]["pose_support"], "invalid_samples": entry["complex_prediction"]["invalid_samples"],
                   "model_verdicts": consistency["models"], "n_supporting_models": consistency["n_supporting_models"],
                   "n_models_with_verdict": consistency["n_models_with_verdict"],
                   "detail_ref": entry["detail_ref"]}
    (mouse,) = by_ref["px3"]
    assert mouse["kind"] == 'mouse_refold' and mouse["metrics"] == {"mouse_pLDDT": 83.0}
    from trex.decision_context import compact_row
    shown = compact_row({"ref": {"local_id": "L1"}, "advisory": [row]}, "fixture")
    assert shown["advisory"] == [row]
    assert "advisory" not in compact_row({"ref": {"local_id": "x"}}, "fixture")


def test_evidence_view_and_retention_classify_the_new_members(tmp_path, monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    from dataclasses import fields
    from trex.decision_context import evidence_view
    from trex.llm import retention_policy
    from trex.schemas import EvidenceSummary
    state, results = _state(tmp_path, n_mouse=3)
    built = memory.build(state, results)
    names = {f.name for f in fields(EvidenceSummary)}
    assert set(built) <= names
    from dataclasses import replace
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    stub = replace(_empty_evidence(), task_context={}, target_id="TRIMER_FIXTURE", **built)
    view = evidence_view(stub)
    # The family x model summary is in the view; per-design lists are report-only
    # (design rows carry their own advisory results).
    assert "advisory_observation_summary" in view
    assert {"advisory_prediction_designs", "advisory_mouse_designs"} <= set(view["presentation"]["report_only_collections"])
    assert not {"advisory_prediction_designs", "advisory_mouse_designs"} & set(view)
    body = {"evidence": {k: built[k] for k in built}}
    assert retention_policy.unclassified(body) == []
    assert retention_policy.classify("evidence.advisory_observation_summary").disposition == retention_policy.KEEP
    for key in ("advisory_prediction_designs", "advisory_mouse_designs"):
        assert retention_policy.classify("evidence." + key).disposition == retention_policy.COMPACT


def test_decision_episode_links_requested_observations_to_their_outcome(tmp_path):
    from trex.decision_memory import _requested_observations
    state, _ = _state(tmp_path, n_mouse=1)
    refs = {"observation:r1": {"local_id": "observation:r1"}}
    items = _requested_observations(state, "tick:tick005", refs)
    assert len(items) == 1 and items[0]["request_id"] == "R_1" and items[0]["detail_ref"] == refs["observation:r1"]
    assert items[0]["outcome"]["per_model_aggregate"]["esmfold2_full"] == "support"
    assert _requested_observations(state, "tick:tick006", {})[0]["outcome"] == {"metrics": {"mouse_pLDDT": 80.0}}
    assert _requested_observations(state, "tick:tick999", {}) == []


# ------------------------------------------------------------------ the L pose is a metric reference

def test_canonical_L_pose_enters_the_R_evaluation_keys(tmp_path):
    record, row = _r_case(tmp_path / "a")
    keys_a = ingest._r(None, record, 1, row)[0]["evaluation_keys"]
    record, row = _r_case(tmp_path / "b", l_angle=320.)
    keys_b = ingest._r(None, record, 1, row)[0]["evaluation_keys"]
    record, row = _r_case(tmp_path / "c", l_pose=False)
    keys_none = ingest._r(None, record, 1, row)[0]["evaluation_keys"]
    assert not set(keys_a) & set(keys_b) and not set(keys_a) & set(keys_none)
    reference = record["frozen_input"]["reference_identity"]
    sequence_spec = record["frozen_input"]["sequence_input"]
    original = r_evaluation_key(molecule_key=record["molecule_key"], target=TARGET_PROFILE, sequence_spec=sequence_spec,
                                reference=reference, evaluator=EVALUATOR, seed=0)
    assert keys_none[0] == original      # without an L pose the key is the original definition


def _admission(tmp_path, *, l_angle):
    tmp_path.mkdir(parents=True)
    design = _complex(tmp_path / "child.pdb")
    parent = _complex(tmp_path / "parent.pdb", binder_sequence=PARENT)
    L_pred = _complex(tmp_path / "L_pred.pdb", binder_angle=l_angle)
    identity = pose_identity(design, target_chains=tuple(CHAINS), binder_chain="D")
    reference_identity = pose_identity(parent, target_chains=tuple(CHAINS), binder_chain="D")
    runtime = {k: digest(k) for k in ("asset_digest", "environment_sha256", "plugin_source_sha256",
                                      "integration_sha256", "worker_sha256")}
    receipt = tmp_path / "qualification.json"
    receipt.write_text(json.dumps({"runtime_identity": runtime}))
    source = _ref("mpnn_child")
    row = {"molecule_key": identity["molecule_key"], "source_ref": source,
           "frozen_input": {"path": str(design), "file_sha256": file_sha256(design), "reference_path": str(parent),
                            "reference_sha256": file_sha256(parent), "pose_sha256": identity["pose_sha256"],
                            "identity": identity, "reference_identity": reference_identity,
                            "chain_map": {"target_chains": CHAINS, "binder_chain": "D"}}}
    state = {"obligations": {"o1": {"source_ref": source, "status": "complete", "receipt_ref": _ref("L1"),
                                    "evaluation_key": digest("L1key")}}}
    snapshot = SimpleNamespace(resolve=lambda ref: {"artifacts": {
        "af2_prediction_chains": json.dumps({"target_chains": CHAINS, "binder_chain": "D"}),
        "pdb_path": str(L_pred), "pdb_sha256": file_sha256(L_pred)}})
    adapter = SimpleNamespace(target=SimpleNamespace(chain_ids=CHAINS), target_profile=TARGET_PROFILE,
                              _freeze=lambda path: path)
    entry = {"protocol_spec_sha256": protocols.spec_sha256("esmfold2_complex_prediction"),
             "config": {"qualification_receipt": str(receipt), "attempt_cap_s": 1020, "sample_seeds": [0, 1, 2],
                        "sample_models": ["esmfold2_full", "esmfold2_fast"]}}
    item = {"protocol_id": "esmfold2_complex_prediction"}
    return _full_ecd(adapter, state, {}, row, item, entry, snapshot)


def test_a_different_canonical_L_pose_gives_a_different_R_request_key(tmp_path):
    a = _admission(tmp_path / "a", l_angle=300.)
    b = _admission(tmp_path / "b", l_angle=320.)
    assert a["frozen"]["canonical_L_pose"]["status"] == "frozen"
    assert a["identity"]["extra"]["canonical_L_pose"]["pose_sha256"] == a["frozen"]["canonical_L_pose"]["pose_sha256"]
    assert a["key"] != b["key"]
    assert a["frozen"]["sample_seeds"] == [0, 1, 2]
    assert a["frozen"]["sample_models"] == ["esmfold2_full", "esmfold2_fast"]


def test_inconclusive_model_is_not_counted_and_shows_all_models_side_by_side(tmp_path):
    """A 1:1 split of valid seeds is inconclusive; the entry then lists AF2 L, full and Fast per seed."""
    record, row = _r_case(tmp_path / "split", broken={("esmfold2_fast", 0)}, iptms={("esmfold2_fast", 2): .3})
    body, _ = ingest._r(None, record, 1, row)
    fast = body["support"]["models"]["esmfold2_fast"]
    assert [v["verdict"] for v in fast["samples"]] == ["invalid", "support", "no_support"]
    assert (fast["aggregate"], fast["inconclusive_reason"]) == ("inconclusive", "valid_seeds_split_without_majority")
    state, results = _state(tmp_path)
    receipt = _receipt(tmp_path, "r1_split", body)
    state["advisory_observations"]["r1"]["receipt"] = receipt
    entry = memory.build(state, results)["advisory_prediction_designs"]["items"][0]
    consistency = entry["complex_prediction"]["consistency"]
    assert consistency["models"]["esmfold2_fast"] == "inconclusive"
    assert consistency["n_supporting_models"] == 2          # af2_L (strict) + esmfold2_full; Fast not counted
    side = consistency["side_by_side"]
    assert side["inconclusive_models"] == ["esmfold2_fast"]
    assert set(side["models"]) == {"canonical_af2", "esmfold2_full", "esmfold2_fast"}
    assert side["models"]["canonical_af2"]["canonical_evaluation_class"] == "strict" and side["models"]["canonical_af2"]["metrics"]["pLDDT"] == 91.0
    seeds = side["models"]["esmfold2_fast"]["per_seed"]
    assert [s["seed"] for s in seeds] == [0, 1, 2]
    assert seeds[0]["verdict"] == "invalid" and "Binder chain" in seeds[0]["reason"]
    assert {"native_iptm_all_chains", "binder_plddt", "ca8_jaccard"} <= seeds[1].keys()
    assert "binder_ca_rmsd_after_target_fit_A" in side["models"]["esmfold2_full"]["per_seed"][0]


# ------------------------------------------------------------------ AF2 support = the AF2 pose gate

def _reference_human_gate(H, kind, plddt, ipsae, parent_ipsae, key_contact, parent_key_contact, recall,
                        original_floor=False, iptm=None, scrmsd=None):
    """Independent reference rank gate (returns ok, fail)."""
    key_ok = (not parent_key_contact) or str(key_contact) == '1'
    fail = ''
    if plddt is None or plddt < H['plddt_min']:
        fail = 'plddt'
    elif ipsae is None:
        fail = 'ipsae'
    elif not key_ok:
        fail = 'key_contact'
    elif not (ipsae >= H['ipsae_min'] or (parent_ipsae is not None and ipsae >= parent_ipsae + H['ipsae_parent_delta'])):
        fail = 'ipsae'
    elif kind != 'parent' and (recall or 0) < H['recall_min_variants']:
        fail = 'recall'
    elif original_floor and kind == 'parent':
        if (iptm or 0) < H.get('iptm_min_original', 0):
            fail = 'iptm_original'
        elif (scrmsd if scrmsd is not None else 99) >= H.get('scrmsd_max_original', 99):
            fail = 'scrmsd_original'
    return not fail, fail


def _reference_ipsae_both(pae, T, cutoff):
    """Independent reference ipSAE (binder->target, target->binder, min)."""
    def ptm(x, d0):
        return 1.0 / (1.0 + (x / d0) ** 2)

    def d0_of(n):
        n = max(27, n)
        return max(1.0, 1.24 * (n - 15) ** (1.0 / 3.0) - 1.8)

    def ipsae(pae, a_idx, b_idx, cutoff=10.0):
        best = 0.0
        for i in a_idx:
            row = pae[i, b_idx]
            ok = row < cutoff
            n = int(ok.sum())
            if n == 0:
                continue
            best = max(best, float(ptm(row[ok], d0_of(n)).mean()))
        return best
    pae = np.asarray(pae, dtype=np.float64)
    t_idx, b_idx = np.arange(T), np.arange(T, pae.shape[0])
    b2t, t2b = ipsae(pae, b_idx, t_idx, cutoff), ipsae(pae, t_idx, b_idx, cutoff)
    return b2t, t2b, min(b2t, t2b)


#: Reference human rank gate thresholds.
REFERENCE_HUMAN = {"plddt_min": 80, "ipsae_min": 0.30, "ipsae_parent_delta": -0.05, "recall_min_variants": 0.5,
                 "iptm_min_original": 0.80, "scrmsd_max_original": 2.5}


def test_af2_gate_matches_the_reference_human_gate_for_originals():
    gate = SUPPORT["af2_gate"]
    assert (gate["binder_plddt_min"], gate["ipsae_min"], gate["iptm_min_original"],
            gate["scrmsd_max_original_exclusive"], gate["ipsae_pae_cutoff_A"]) == (80, 0.30, 0.80, 2.5, 15.0)
    rng = np.random.default_rng(3)
    grid = [(p, i, t, r) for p in (None, 79.9, 80.0, 92.0) for i in (None, 0.29, 0.30, 0.6)
            for t in (None, 0.79, 0.80, 0.9) for r in (None, 2.49, 2.5, 1.0)]
    for plddt, ipsae, iptm, scrmsd in grid:
        # rank.py:123 calls it with the original's own key contact as parent_key_contact; the other
        # combinations check the conditional clause and the order of checks themselves.
        for key, parent_key in (("1", True), ("0", False), ("", False), ("0", True), ("", True), ("1", False)):
            expected = _reference_human_gate(REFERENCE_HUMAN, "parent", plddt, ipsae, None, key, parent_key, None,
                                           original_floor=True, iptm=iptm, scrmsd=scrmsd)
            assert r_pose.af2_gate(gate, plddt=plddt, ipsae=ipsae, iptm=iptm, scrmsd=scrmsd, key_contact=key,
                                   parent_key_contact=parent_key) == expected
    for _ in range(5):
        pae = rng.uniform(0.3, 25.0, size=(40, 40))
        assert r_pose.ipsae_both(pae, 30, 15.0) == _reference_ipsae_both(pae, 30, 15.0)


def test_af2_gate_inputs_that_cannot_be_verified_are_unavailable_not_non_support(tmp_path):
    state, results = _state(tmp_path, n_mouse=0)
    L1 = results["L1"]
    unverified = _result("L1", "structure_refilter", L1.artifacts, canonical_evaluation_class="strict")    # no frame bin
    entry = memory.build(state, {**results, "L1": unverified})["advisory_prediction_designs"]["items"][0]
    assert entry["complex_prediction"]["consistency"]["canonical_af2"]["verdict"] == "unavailable"
    assert entry["complex_prediction"]["consistency"]["canonical_af2"]["missing_inputs"] == ["scRMSD_frame"]
    Path(L1.artifacts["af2_confidence_file"]).write_bytes(b"changed")      # after a cached computation
    entry = memory.build(state, results)["advisory_prediction_designs"]["items"][0]
    assert entry["complex_prediction"]["consistency"]["canonical_af2"]["missing_inputs"] == ["ipsae"]
    assert "canonical_af2" not in [m for m, v in entry["complex_prediction"]["consistency"]["models"].items() if v == "support"]


def _reference_key_contact(path, hotspots, cutoff=5.0):
    """Independent reference key contact (pair contacts, then every hotspot) with structure.py residue keys,
    logic on {chain_index * 1000 + residue number: (CA, heavy)} built from the same file."""
    from trex.observations.structure import read_chains
    chains = read_chains(path)
    target = {i * 1000 + r.number: (r.ca, np.asarray(list(r.atoms.values())))
              for i, c in enumerate(CHAINS) for r in chains[c]}
    binder = {j: (r.ca, np.asarray(list(r.atoms.values()))) for j, r in enumerate(chains["D"])}
    ball = np.concatenate([h for _, h in binder.values()])
    owner = np.concatenate([np.full(len(h), j) for j, (_, h) in binder.items()])
    pairs = set()
    for k, (ca, h) in target.items():
        if np.min(np.linalg.norm(ball - ca, axis=1)) > cutoff + 15:
            continue
        close = (np.sqrt(((h[:, None] - ball[None]) ** 2).sum(-1)) <= cutoff).any(0)
        for j in np.unique(owner[close]):
            pairs.add((k, int(j)))
    contacted = {k for k, _ in pairs}
    keys = [CHAINS.index(h[0]) * 1000 + int(h[1:]) for h in hotspots]
    for perm in [tuple((i + s) % 3 for i in range(3)) for s in range(3)]:
        if {perm[k // 1000] * 1000 + k % 1000 for k in keys} <= contacted:
            return 1
    return 0


@pytest.mark.parametrize("angle", [300., 60., 150.])
def test_key_contact_matches_the_reference(tmp_path, angle):
    complex_pdb = _complex(tmp_path / f"L_{angle}.pdb", binder_angle=angle)
    contacted = set()
    for hotspots in (["A3"], ["A3", "B5"], ["C1"], ["A14", "C2"], ["B9"]):
        mine = r_pose.key_contact(complex_pdb, CHAINS, "D", hotspots, 5.0)
        assert mine == _reference_key_contact(complex_pdb, hotspots)
        contacted.add(mine)
    assert r_pose.key_contact(complex_pdb, CHAINS, "D", [], 5.0) is None


def test_cross_predictors_do_not_overwrite_same_molecule(tmp_path):
    from copy import deepcopy
    state, results = _state(tmp_path, n_mouse=0)
    record = deepcopy(state['advisory_observations']['r1'])
    record.update(observation_id='boltz', protocol_id='boltz2_complex_prediction', queued_at=2000.)
    record['frozen_input'].update(sample_models=['boltz2'], sample_seeds=[0], r_pose_policy=None)
    record['receipt'] = _receipt(tmp_path, 'boltz', {'samples': [{'seed': 0, 'model': 'boltz2', 'mapping_status': 'complete'}]})
    state['advisory_observations']['boltz'] = record
    view = memory.build(state, results)['advisory_prediction_designs']
    assert view['total'] == 2
    assert {x['protocol_id'] for x in view['items']} == {'esmfold2_complex_prediction', 'boltz2_complex_prediction'}

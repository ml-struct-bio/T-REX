"""Fixtures and helpers that ``test_r_pose_support_and_evidence.py`` shares with other test modules."""
from __future__ import annotations

import json
from types import SimpleNamespace
import numpy as np
from trex.af2_observation import file_sha256
from trex.identity import digest, pose_identity
from trex.observations import protocols, r_pose
from trex.tests.fixtures import observation_structures as fx


CHAINS = ["A", "B", "C"]


TARGET_PROFILE = {"target_id": "TRIMER_FIXTURE", "target_chains": CHAINS, "scope": "fixture_trimer",
                  "structure_sha256": digest("structure"), "sequence_sha256": digest("sequence"),
                  "residue_mapping": [{"pdb": ["A", 1, "", "ALA"], "canonical": 1}],
                  "mapping_sha256": digest([{"pdb": ["A", 1, "", "ALA"], "canonical": 1}])}


EVALUATOR = {f"{k}_sha256": digest(k) for k in ("revision", "weights", "settings")}


CHILD = "WYKLEVRA"           # redesign child (predicted) sequence


PARENT = "GSKLAVRS"          # parent sequence on the same backbone (equal length, differs)


def _complex(path, *, binder_sequence=CHILD, binder_angle=300.):
    return fx.write_pdb(path, {**fx.trimer(), "D": fx.binder(binder_sequence, angle=binder_angle)})


def _r_case(tmp_path, *, models=("esmfold2_full", "esmfold2_fast"), broken=(), angles=None, l_pose=True,
            l_angle=300., iptms=None):
    """An R observation of a ProteinMPNN child: the frozen metric reference is the parent pose."""
    out = tmp_path / "r_out"
    out.mkdir(parents=True)
    reference = _complex(tmp_path / "parent_pose.pdb", binder_sequence=PARENT)
    L_pose = _complex(tmp_path / "L_prediction.pdb", binder_angle=l_angle)
    n = 3 * len(fx.TARGET_SEQUENCE) + len(CHILD)
    meta = []
    for m, model in enumerate(models):
        for seed in (0, 1, 2):
            index = m * 3 + seed
            angle = (angles or {}).get((model, seed), 300.)
            pdb = _complex(out / f"sample_{index}.pdb",
                           binder_sequence="G" * 8 if (model, seed) in broken else CHILD, binder_angle=angle)
            np.savez_compressed(out / f"confidence_{index}.npz", plddt_fraction=np.full(n, .8), pae=np.full((n, n), 5.))
            iptm = (iptms or {}).get((model, seed), .6)
            (out / f"assessment_{index}.json").write_text(json.dumps({"metrics": {"esmfold2_r_multichain_iptm": iptm}}))
            meta.append({"seed": seed, "model": model, "pdb": pdb.name, "confidence": f"confidence_{index}.npz",
                         "assessment": f"assessment_{index}.json", "files": {}})
    launch = out / "launch.json"
    launch.write_text("{}")
    sequences = [[c, fx.TARGET_SEQUENCE] for c in CHAINS] + [["D", CHILD]]
    frozen = {"sample_seeds": [0, 1, 2], "sample_models": list(models), "reference_path": str(reference),
              "reference_sha256": file_sha256(reference),
              "sequence_input": {"chains": sequences, "msa": "query_only", "templates": "none"},
              "target_chains": CHAINS, "binder_chain": "D",
              "design_chain_map": {"target_chains": CHAINS, "binder_chain": "D"},
              "r_pose_policy": {"profile_id": r_pose.SUPPORT_RULE, "per_model_aggregate": "majority_of_valid_seeds",
                                "af2_support_rule": r_pose.AF2_GATE_RULE},
              "target_profile": TARGET_PROFILE,
              "reference_identity": {"pose_sha256": digest("parent_pose"), "atom_map_sha256": digest("ra")},
              "r_evaluator": EVALUATOR,
              "canonical_L_pose": ({"status": "frozen", "path": str(L_pose), "sha256": file_sha256(L_pose),
                                    **{k: v for k, v in pose_identity(L_pose, target_chains=tuple(CHAINS),
                                                                      binder_chain="D").items()
                                       if k in ("pose_sha256", "atom_map_sha256")},
                                    "target_chains": CHAINS, "binder_chain": "D"} if l_pose else
                                   {"status": "unavailable", "reason": "no_complete_canonical_L_for_this_design"})}
    record = {"observation_id": "r1", "request_key": digest("rk"), "request_identity_sha256": digest("ri"),
              "kind": "complex_prediction", "protocol_id": "esmfold2_complex_prediction",
              "protocol_spec_sha256": protocols.spec_sha256("esmfold2_complex_prediction"), "molecule_key": digest("mol"),
              "input_ref": {"local_id": "x"}, "frozen_input": frozen}
    row = SimpleNamespace(artifacts={"output_dir": str(out), "samples": json.dumps(meta), "method_launch": str(launch)})
    return record, row

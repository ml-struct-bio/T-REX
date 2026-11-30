"""Fixtures and helpers that ``test_observations_keys_and_chain_labels.py`` shares with other test modules."""
from __future__ import annotations

import json
import shutil
from types import SimpleNamespace
import numpy as np
from trex.af2_chain_identity import resolve_prediction_chains
from trex.af2_observation import file_sha256
from trex.identity import digest
from trex.tests.fixtures import observation_structures as fx


CHAINS = ["A", "B", "C"]


TARGET_PROFILE = {"target_id": "TRIMER_FIXTURE", "target_chains": CHAINS, "scope": "fixture_trimer",
                  "structure_sha256": digest("structure"), "sequence_sha256": digest("sequence"),
                  "residue_mapping": [{"pdb": ["A", 1, "", "ALA"], "canonical": 1}],
                  "mapping_sha256": digest([{"pdb": ["A", 1, "", "ALA"], "canonical": 1}])}


EVALUATOR = {f"{k}_sha256": digest(k) for k in ("revision", "weights", "settings")}


def _asymmetric_trimer(labels):
    """Campaign protomers at 0/120/240 deg with chain-specific z offsets (breaks exact C3 symmetry)."""
    out = {}
    for label, angle, dz in zip(labels, (0., 120., 240.), (0., .9, 1.8)):
        rows = fx.protomer(fx.TARGET_SEQUENCE, angle=angle)
        out[label] = [(n, aa, {k: v + np.array([0., 0., dz]) for k, v in atoms.items()}) for n, aa, atoms in rows]
    return out


def _geometry_case(tmp_path, *, design_labels=("A", "B", "C"), carries=("A", "B", "C"), design_binder="D",
                   binder_first=False, hotspots=("A3", "C3"), rules=None, binder_kwargs=None):
    """Design file chains ``design_labels`` (file order) carry the coordinates of campaign chains ``carries``."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    campaign = _asymmetric_trimer(CHAINS)
    target_pdb = fx.write_pdb(tmp_path / "target.pdb", campaign)
    # The design copies the campaign coordinates; its labels/file order may differ from the campaign's.
    targets = {label: campaign[c] for label, c in zip(design_labels, carries)}
    binder = fx.binder(**(binder_kwargs or {}))
    chains = {design_binder: binder, **targets} if binder_first else {**targets, design_binder: binder}
    design = fx.write_pdb(tmp_path / "design.pdb", chains)
    design_targets = list(targets)
    l_dir = tmp_path / "L"
    l_dir.mkdir()
    shutil.copy(design, l_dir / "af2_input.pdb")
    # ColabDesign export: targets A,B,C in input segment order, binder D.
    prediction = fx.write_pdb(l_dir / "af2_refilter_prediction.pdb",
                              {**{p: targets[d] for p, d in zip(CHAINS, design_targets)}, "D": binder})
    report = {"input_pdb": str(l_dir / "af2_input.pdb"), "target_chain": ",".join(design_targets),
              "binder_chain": design_binder, "metrics": {"predicted_pdb": str(prediction)},
              "prediction_sha256": file_sha256(prediction),
              "metric_scope": {"physical_export_lengths": [len(fx.TARGET_SEQUENCE)] * 3 + [len(binder)]}}
    report["prediction_chains"] = resolve_prediction_chains(report, prediction, report_dir=l_dir)
    report_path = l_dir / "af2_refilter_result.json"
    report_path.write_text(json.dumps(report))
    config = {"campaign": {"geometry_review": {"rule_profile": rules}}} if rules else {}
    adapter = SimpleNamespace(target=SimpleNamespace(chain_ids=CHAINS, hotspots=list(hotspots)), target_pdb=target_pdb,
                              config=config, target_profile=TARGET_PROFILE, evaluator=EVALUATOR,
                              observation_profile="canonical_af2_binder_aligned", archive=SimpleNamespace(root=tmp_path / "archive"))
    obligation = {"frozen_input": {"path": str(design), "file_sha256": file_sha256(design),
                                   "chain_map": {"target_chains": design_targets, "binder_chain": design_binder}},
                  "evaluation_key": digest("key"), "molecule_key": digest("mol"), "obligation_id": "o1",
                  "receipt_ref": {"local_id": "L1"}}
    return adapter, obligation, report_path

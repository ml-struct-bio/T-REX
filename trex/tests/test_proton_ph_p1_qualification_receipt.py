"""PH-P1 scope/control qualification receipt: tool, admission check, control exclusion.

The control L reports are real canonical-format AF2 receipts on CPU arrays
(``save_observation``; raw values are recomputed by ``verify_observation``);
the evaluator provenance is either a declared synthetic fixture (refused unless
the panel is labelled fixture_only) or a digest-shaped stand-in for a real run.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from trex.af2_observation import file_sha256
from trex.af2_protocol import refilter_protocol
from trex.identity import digest, molecule_key
from trex.proton import ph_p1_qualification as q
from trex.tests.fixtures.tranche_controller import write_pdb

PROTOCOL = refilter_protocol("af2_refold", model_names=["model_1_multimer_v3"], num_recycles=3,
                             use_initial_guess=True)
CLEAN = {"source_files": {"trex/af2_refilter_runner.py": digest("source")}, "runner_files": {"run": digest("run")},
         "weights": {"model_1_multimer_v3": {"sha256": digest("weights")}}}
SYNTHETIC = {"source_files": {}, "runner_files": {"fixture": "synthetic"}, "weights": {"fixture": "synthetic"}}


def evaluator(provenance):
    return {"revision_sha256": digest({"source_files": provenance["source_files"],
                                       "runner_files": provenance["runner_files"]}),
            "weights_sha256": digest({k: v["sha256"] if isinstance(v, dict) else v
                                      for k, v in provenance["weights"].items()}),
            "settings_sha256": digest(PROTOCOL)}


def config(provenance=CLEAN, **changes):
    mapping = [{"pdb": ["A", n, "", aa], "canonical": n} for n, aa in enumerate(["ALA", "GLY", "CYS"], 1)]
    return {"observation_profile": "canonical_af2_target_aligned", "evaluator_profile": evaluator(provenance),
            "target_profile": {"target_id": "fixture", "target_chains": ["A"], "scope": "fixture",
                               "residue_mapping": mapping, "mapping_sha256": digest(mapping)}, **changes}


def control_report(out, *, binder="TRP", iptm=.85, seed=0, provenance=CLEAN):
    """A canonical-format AF2 receipt whose raw arrays verify (binder pLDDT 90, scRMSD 1.0 A)."""
    from trex.af2_observation import json_sha256, recompute, save_observation
    from trex.af2_protocol import protocol_hash
    from trex.observations.structure import read_chains
    out.mkdir(parents=True)
    source = out / "input.pdb"
    write_pdb(source, binder)
    chains = read_chains(source)
    ref = np.asarray([r.ca for c in ("A", "B") for r in chains[c]])
    pred = ref.copy()
    pred[3:, 2] += 1.
    arrays = dict(plddt_0_1=np.array([.1, .1, .1, .8, 1.]), pae_A=np.full((5, 5), 2.), reference_CA=ref,
                  prediction_CA=pred, seq_mask=np.ones(5), reference_CA_mask=np.ones(5), target_length=np.array(3))
    ref37, pred37 = np.zeros((5, 37, 3)), np.zeros((5, 37, 3))
    ref37[:, 1], pred37[:, 1] = ref, pred
    mask = np.zeros((5, 37))
    mask[:, 1] = 1
    raw = recompute(arrays)
    raw["binder_scrmsd_ca"] = float(np.sqrt(np.square(pred[3:] - ref[3:]).sum(1).mean()))
    audit = save_observation(aux=dict(plddt=arrays["plddt_0_1"], pae=arrays["pae_A"], atom_positions=pred37,
                                      i_ptm=iptm),
                             inputs=dict(seq_mask=arrays["seq_mask"],
                                         batch=dict(all_atom_positions=ref37, all_atom_mask=mask)),
                             target_length=3, input_pdb=source, reference_pdb=source, target_chains="A",
                             binder_chain="B", out_dir=out, native_metrics=raw, prediction_frame="native_target_aligned")
    axes = recompute(dict(np.load(audit["confidence_file"])))
    report = dict(input_pdb=str(source), target_chain="A", binder_chain="B", metric_audit=audit,
                  observation_profile="canonical_af2_target_aligned", native_metrics=dict(raw), metrics=dict(axes, iptm=iptm),
                  execution_input=dict(input_sha256=file_sha256(source), seed=seed, target_chain="A", binder_chain="B",
                                       observation_profile="canonical_af2_target_aligned"),
                  scoring_protocol=PROTOCOL, scoring_protocol_sha256=protocol_hash(PROTOCOL),
                  evaluator_provenance=provenance, evaluator_provenance_sha256=json_sha256(provenance))
    path = out / "af2_refilter_result.json"
    path.write_text(json.dumps(report))
    return {"path": str(path), "sha256": file_sha256(path)}


SEQUENCE = {"TRP": "WY", "ALA": "AY", "GLY": "GY"}


def panel(tmp_path, controls, *, fixture_only=False, name="panel.json"):
    items = []
    for i, (role, binder, iptm, provenance) in enumerate(controls):
        items.append({"name": f"control{i}", "role": role, "sequence": SEQUENCE[binder],
                      "source": "public binder (fixture)", "reference": {"kind": "experimental_complex",
                                                                          "description": "fixture complex"},
                      "comparability": {"epitope": "same receptor site", "format": "single-chain protein",
                                        "length": "comparable"},
                      "L_report": control_report(tmp_path / f"{name}_{i}", binder=binder, iptm=iptm,
                                                 provenance=provenance)})
    path = tmp_path / name
    path.write_text(json.dumps({"schema": q.PANEL_SCHEMA, "panel_id": "fixture-panel", "fixture_only": fixture_only,
                                "selection": "controls pre-selected before PH-P1 admission (fixture)",
                                "controls": items}))
    return path


def build(tmp_path, controls, *, status="provisionally_qualified_for_bounded_pilot", cfg=None, **kw):
    return q.build_receipt(panel(tmp_path, controls, **kw), config=cfg or config(), status=status, reviewer="reviewer",
                           rationale="per-axis values, failure causes and reference definitions reviewed",
                           limitations=["one public positive; epitope comparability partial"])


def test_receipt_records_per_axis_values_failure_causes_references_and_is_admission_ready(tmp_path):
    receipt = build(tmp_path, [("positive_control", "TRP", .85, CLEAN), ("scope_control", "ALA", .5, CLEAN)])
    assert receipt["status"] == "provisionally_qualified_for_bounded_pilot" and receipt["fixture_only"] is False
    positive, scope = receipt["controls"]
    assert positive["metrics"]["pLDDT"] == pytest.approx(90.) and positive["metrics"]["RMSD_A"] == pytest.approx(1.)
    assert positive["PH_P1_numeric_pass"] and positive["strict_class"] == "strict"
    assert scope["failure_causes"] == [{"axis": "ipTM", "value": pytest.approx(.5), "threshold": .8,
                                        "deficit": pytest.approx(.3)}]
    assert positive["reference"]["independent_rmsd_evidence"] is True
    assert receipt["summary"]["positive_controls_PH_P1_numeric_pass"] == 1
    assert not receipt["summary"]["gate_effectively_closed_suspected"]
    cfg = config()
    assert q.verify_receipt(receipt, observation_profile="canonical_af2_target_aligned",
                            evaluator_profile_sha256=digest(cfg["evaluator_profile"]),
                            target_profile_sha256=digest(cfg["target_profile"])) is receipt
    with pytest.raises(ValueError, match="not scoped"):
        q.verify_receipt(receipt, observation_profile="canonical_af2_binder_aligned", evaluator_profile_sha256=digest(cfg["evaluator_profile"]),
                         target_profile_sha256=digest(cfg["target_profile"]))
    tampered = {**receipt, "status": "qualified"}
    with pytest.raises(ValueError, match="content changed"):
        q.verify_receipt(tampered, observation_profile="canonical_af2_target_aligned",
                         evaluator_profile_sha256=digest(cfg["evaluator_profile"]),
                         target_profile_sha256=digest(cfg["target_profile"]))
    assert q.control_molecules(receipt) == {molecule_key("WY"): "control0", molecule_key("AY"): "control1"}
    assert q.known_controls_document(receipt)["controls"][0] == {"name": "control0", "sequence": "WY"}


def test_fixture_provenance_is_refused_unless_labelled_and_then_never_admits(tmp_path):
    with pytest.raises(ValueError, match="fixture/synthetic evaluator provenance"):
        build(tmp_path / "a", [("positive_control", "TRP", .85, SYNTHETIC)], cfg=config(SYNTHETIC))
    with pytest.raises(ValueError, match="Refusing provisional"):
        build(tmp_path / "b", [("positive_control", "TRP", .85, SYNTHETIC)], cfg=config(SYNTHETIC), fixture_only=True)
    receipt = build(tmp_path / "c", [("positive_control", "TRP", .85, SYNTHETIC)], cfg=config(SYNTHETIC),
                    fixture_only=True, status="not_qualified")
    assert receipt["status"] == q.FIXTURE_STATUS
    cfg = config(SYNTHETIC)
    with pytest.raises(ValueError, match="Fixture-only"):
        q.verify_receipt(receipt, observation_profile="canonical_af2_target_aligned",
                         evaluator_profile_sha256=digest(cfg["evaluator_profile"]),
                         target_profile_sha256=digest(cfg["target_profile"]))


@pytest.mark.parametrize("change,match", [
    (lambda c: c["evaluator_profile"].update(weights_sha256=digest("other")), "frozen evaluator"),
    (lambda c: c.update(observation_profile="canonical_af2_binder_aligned"), "observation profile"),
    (lambda c: c["target_profile"]["residue_mapping"][0]["pdb"].__setitem__(3, "LYS"), "frozen target sequence"),
])
def test_control_l_must_be_the_campaign_canonical_observation(tmp_path, change, match):
    cfg = config()
    change(cfg)
    with pytest.raises(ValueError, match=match):
        build(tmp_path, [("positive_control", "TRP", .85, CLEAN)], cfg=cfg)


def test_closed_gate_missing_positive_and_bad_declarations_refuse_provisional_status(tmp_path):
    with pytest.raises(ValueError, match="no positive control passes"):
        build(tmp_path / "a", [("positive_control", "TRP", .5, CLEAN)])
    written = build(tmp_path / "b", [("positive_control", "TRP", .5, CLEAN)], status="not_qualified")
    assert written["status"] == "not_qualified" and written["summary"]["gate_effectively_closed_suspected"]
    with pytest.raises(ValueError, match="no public positive control"):
        build(tmp_path / "c", [("scope_control", "TRP", .85, CLEAN)])
    path = panel(tmp_path / "d", [("positive_control", "TRP", .85, CLEAN)])
    body = json.loads(path.read_text())
    body["controls"][0]["sequence"] = "AY"
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="binder differs"):
        q.build_receipt(path, config=config(), status="not_qualified", reviewer="r",
                        rationale="declared sequence must be the evaluated binder", limitations=["fixture limitation"])
    with pytest.raises(ValueError, match="limitation"):
        q.build_receipt(panel(tmp_path / "e", [("positive_control", "TRP", .85, CLEAN)]), config=config(),
                        status="not_qualified", reviewer="r", rationale="no limitation is not allowed here",
                        limitations=[])


def test_cli_writes_receipt_and_controls_and_admission_uses_it(tmp_path, monkeypatch):
    from trex import cli
    from trex.proton.registry import _qualification
    cfg_path = tmp_path / "tranche_controller_config.json"
    cfg = config()
    cfg_path.write_text(json.dumps(cfg))
    panel_path = panel(tmp_path, [("positive_control", "TRP", .85, CLEAN)])
    out, known = tmp_path / "ph_p1.json", tmp_path / "known_controls.json"
    argv = ["campaign", "ph-p1-receipt", "--panel", str(panel_path), "--tranche-config", str(cfg_path),
            "--status", "provisionally_qualified_for_bounded_pilot", "--reviewer", "op",
            "--rationale", "panel reviewed against the frozen canonical profile",
            "--limitation", "single positive control; comparability limited", "--out", str(out),
            "--known-controls-out", str(known)]
    assert cli.main(argv) == 0
    receipt = json.loads(out.read_text())
    assert json.loads(known.read_text())["controls"] == [{"name": "control0", "sequence": "WY"}]
    assert cli.main(argv) == 2  # refuses to overwrite an existing receipt
    view = SimpleNamespace(config={"proton": {"ph_p1_qualification": {"path": str(out), "sha256": file_sha256(out)}}},
                           evaluator=cfg["evaluator_profile"], target_profile=cfg["target_profile"],
                           observation_profile="canonical_af2_target_aligned")
    assert _qualification(view)["receipt_id"] == receipt["receipt_id"]
    Path(receipt["controls"][0]["L_report"]["path"]).write_text("{}")  # hash-bound report drift
    assert _qualification(view)["status"] == "invalid"


def test_known_controls_never_become_parents(tmp_path, monkeypatch):
    from trex.proton import registry
    from trex.proton.registry import CampaignView, campaign_parent_entries
    from trex.tests.fixtures.proton_auto_admission import add_design, build as build_trimer, complete_L, STRICT
    (tmp_path / "admission").mkdir()
    controller, target, binder = build_trimer(tmp_path / "admission", monkeypatch)
    add_design(controller, target, binder, tmp_path, "d0")
    _, obs = complete_L(controller, tmp_path, STRICT, "d0")
    monkeypatch.setattr(registry, "_qualification", lambda view: {
        "status": "provisionally_qualified_for_bounded_pilot",
        "controls": [{"name": "public", "molecule_key": obs["molecule_key"]}]})
    [entry] = campaign_parent_entries(CampaignView.from_adapter(controller))
    assert entry["status"] == "blocked" and entry["admission"]["common"]["known_control"] is True


def test_missing_axis_is_incomplete_never_a_closed_gate():
    """A positive control without ipTM is incomplete, not a PH-P1 failure."""
    assessed = q._assess({"pLDDT": 90., "iPAE": .2, "RMSD_A": 1.0, "ipTM": None}, "canonical_af2_target_aligned")
    assert assessed["PH_P1_numeric_pass"] is None
    assert assessed["failure_causes"] == [{"axis": "ipTM", "cause": "missing_value_incomplete_not_a_failure"}]
    failed = q._assess({"pLDDT": 70., "iPAE": .2, "RMSD_A": 1.0, "ipTM": None}, "canonical_af2_target_aligned")
    assert failed["PH_P1_numeric_pass"] is False


@pytest.mark.parametrize("profile", ["canonical_af2_binder_aligned"])
@pytest.mark.parametrize("provenance", [CLEAN, SYNTHETIC])
def test_control_identity_uses_the_campaign_evaluator_function(tmp_path, monkeypatch, profile, provenance):
    """A binder-aligned campaign's frozen evaluator identity wraps its settings with the
    strict-metric contract; a control L of that campaign must verify against it (bare string
    weight entries, as in the synthetic fixture, are read as their sha256)."""
    import trex.af2_observation as af2_observation
    from trex.execution.tranche_controller import evaluator_profile
    ref = control_report(tmp_path / "control", provenance=provenance)
    report = json.loads(Path(ref["path"]).read_text())
    raw = af2_observation.verify_observation(report, Path(ref["path"]).parent)  # real arrays (fixture profile)
    monkeypatch.setattr(af2_observation, "verify_observation", lambda report, directory, **kw: raw)
    report["observation_profile"] = report["execution_input"]["observation_profile"] = profile
    Path(ref["path"]).write_text(json.dumps(report))
    weights = {k: v if isinstance(v, dict) else {"sha256": v} for k, v in provenance["weights"].items()}
    frozen = evaluator_profile({**report, "evaluator_provenance": {**provenance, "weights": weights}})
    cfg = config(provenance, observation_profile=profile, evaluator_profile=frozen)
    verified = q.verify_control(Path(ref["path"]), file_sha256(Path(ref["path"])), sequence="WY", config=cfg)
    assert verified["metrics"]["pLDDT"] == pytest.approx(90.)
    with pytest.raises(ValueError, match="frozen evaluator"):
        q.verify_control(Path(ref["path"]), file_sha256(Path(ref["path"])), sequence="WY",
                         config={**cfg, "evaluator_profile": {**frozen, "settings_sha256": digest("other")}})

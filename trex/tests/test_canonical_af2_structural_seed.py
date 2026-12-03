"""AF2 evaluation seed under ``canonical_af2_structural``.

A canonical L uses a per-candidate hash seed of its attempt-stable id ``tranche_L_{oid}``
and the frozen campaign seed; advisory observations, evaluator canaries and every other
profile keep seed 0. Every check compares against the expected seed of its own rule.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE, STRUCTURAL_DEFAULT_PROFILE as NEW

L_ID = "tranche_L_" + "ab" * 32


def _launch(tmp_path, monkeypatch, profile, candidate_id, campaign_seed=7, delta=None):
    from trex.backends.af2 import prepare_af2_refilter_launch
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign" if profile == "canonical_af2_target_aligned"
                       else "structural_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", profile)
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    monkeypatch.delenv("TREX_TRANCHE_CONFIG", raising=False)
    source = tmp_path / "source.pdb"
    source.write_text("read-only fixture bytes")
    out = tmp_path / candidate_id.replace(":", "_")
    launch = prepare_af2_refilter_launch(output_dir=out, parent_pdb=source,
        target_chain="A", binder_chain="B", gpu_id="0", python=Path("/usr/bin/python3"),
        community_root=tmp_path, af2_data_dir=tmp_path, trex_repo_root=tmp_path,
        candidate_id=candidate_id, campaign_seed=campaign_seed, config_delta=delta or {})
    seed = int(launch.argv[launch.argv.index("--seed") + 1])
    assert json.loads((out / "af2_expected_input.json").read_text())["seed"] == seed
    return seed


def _hash(candidate_id, campaign_seed):
    key = f"{candidate_id}|af2_refilter|s{campaign_seed}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16) % 1_000_000


def test_canonical_L_seed_is_the_candidate_hash_and_stable_across_retries(tmp_path, monkeypatch):
    from trex.backends.af2 import canonical_l_seed
    first = _launch(tmp_path, monkeypatch, NEW, L_ID + "_a1")
    retry = _launch(tmp_path, monkeypatch, NEW, L_ID + "_a2")
    assert first == retry == _hash(L_ID, 7) == canonical_l_seed(L_ID[len("tranche_L_"):], 7)
    assert _launch(tmp_path, monkeypatch, NEW, L_ID + "_a1", campaign_seed=8) == _hash(L_ID, 8) != first
    other = "tranche_L_" + "cd" * 32 + "_a1"
    assert _launch(tmp_path, monkeypatch, NEW, other) == _hash(other[:-3], 7)


@pytest.mark.parametrize("candidate_id", ["tranche_obs_x_a1", "tranche_canary_x_a1", "qualification", "c"])
def test_observations_canaries_and_other_evaluations_keep_seed_zero(tmp_path, monkeypatch, candidate_id):
    assert _launch(tmp_path, monkeypatch, NEW, candidate_id) == 0


def test_explicit_advisory_seed_and_other_profiles_are_unchanged(tmp_path, monkeypatch):
    assert _launch(tmp_path, monkeypatch, NEW, "tranche_obs_x_a1", delta={"advisory_evaluator_seed": 2}) == 2
    assert _launch(tmp_path, monkeypatch, STRUCTURAL_BINDER_PROFILE, L_ID + "_a1") == 0
    assert _launch(tmp_path, monkeypatch, "canonical_af2_target_aligned", L_ID + "_a2") == 0


def test_malformed_L_candidate_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="attempt-stable"):
        _launch(tmp_path, monkeypatch, NEW, "tranche_L_missing_attempt")


def test_frozen_seed_config_entry():
    from trex.backends.af2 import canonical_evaluation_seed, frozen_campaign_seed
    entry = canonical_evaluation_seed(NEW, 5)
    assert entry == {"canonical_evaluation_seed": {"rule": "candidate_hash_af2_refilter_v1", "campaign_seed": 5}}
    assert frozen_campaign_seed({"observation_profile": NEW, **entry}) == 5
    assert canonical_evaluation_seed(STRUCTURAL_BINDER_PROFILE, 5) == {}
    assert frozen_campaign_seed({"observation_profile": STRUCTURAL_BINDER_PROFILE}) is None
    with pytest.raises(ValueError, match="frozen canonical evaluation seed"):
        frozen_campaign_seed({"observation_profile": NEW})
    with pytest.raises(ValueError):
        frozen_campaign_seed({"observation_profile": STRUCTURAL_BINDER_PROFILE, **entry})


def _verifier(profile):
    from trex.af2_protocol import refilter_protocol
    from trex.evaluation_policy import resolve
    protocol = refilter_protocol("af2_refold", model_names=["model_1_multimer_v3"], num_recycles=3,
                                 use_initial_guess=True)
    report = {"scoring_protocol": protocol, "observation_profile": profile,
              "evaluator_provenance": {"source_files": {}, "runner_files": {}, "weights": {}},
              "resolved_evaluation_policy": resolve(profile).document(), "execution_input": {"seed": 0}}
    from trex.observations.evaluation import evaluator_profile
    adapter = SimpleNamespace(evaluator=evaluator_profile(report), observation_profile=profile,
                              evaluation_policy=resolve(profile))
    return adapter, report


def test_evaluator_verification_compares_the_expected_seed():
    from trex.execution.tranche_controller import TrancheController
    adapter, report = _verifier(NEW)
    TrancheController._verify_evaluator(adapter, report)  # observations/canaries: seed 0
    hashed = {**report, "execution_input": {"seed": 123}}
    with pytest.raises(ValueError, match="frozen seed"):
        TrancheController._verify_evaluator(adapter, hashed)
    TrancheController._verify_evaluator(adapter, hashed, expected_seed=123)
    with pytest.raises(ValueError, match="frozen seed"):
        TrancheController._verify_evaluator(adapter, report, expected_seed=123)
    binder, binder_report = _verifier(STRUCTURAL_BINDER_PROFILE)
    TrancheController._verify_evaluator(binder, binder_report)
    with pytest.raises(ValueError):
        TrancheController._verify_evaluator(binder, {**binder_report, "execution_input": {"seed": 123}})


def test_completed_binding_requires_the_expected_seed(tmp_path):
    from trex.af2_observation import file_sha256
    from trex.identity import digest, evaluation_key, pose_identity
    from trex.observation_binding import verify_completed_binding
    from trex.tests.fixtures.tranche_controller import write_pdb
    path, reference = tmp_path / "child.pdb", tmp_path / "parent.pdb"
    write_pdb(path)
    write_pdb(reference, shift=1)
    identity = pose_identity(path, target_chains=("A",), binder_chain="B")
    parent = pose_identity(reference, target_chains=("A",), binder_chain="B")
    target = {k: digest(k) for k in ("sequence_sha256", "structure_sha256", "mapping_sha256")}
    target["scope"] = "fixture"
    evaluator = {k: digest(k) for k in ("revision_sha256", "weights_sha256", "settings_sha256")}
    seed = _hash(L_ID, 7)
    report = {"input_pdb": str(path), "execution_input": {"seed": seed, "input_sha256": file_sha256(path)},
        "metric_audit": {"metric_reference_sha256": file_sha256(reference),
            "prepared_features_sha256": digest("features"), "prepared_msa_sha256": digest("msa"),
            "prepared_template_sha256": digest("template"), "reference_atom_map_sha256": digest("CA map")}}
    key = evaluation_key(molecule=identity["molecule_key"], target=target, evaluator=evaluator, seed=seed,
        prepared_input={"pose_sha256": identity["pose_sha256"], "features_sha256": digest("features"),
            "msa_sha256": digest("msa"), "template_sha256": digest("template")},
        metric_reference={"pose_sha256": parent["pose_sha256"], "atom_map_sha256": digest("CA map")})
    obligation = {"status": "complete", "molecule_key": identity["molecule_key"], "evaluation_key": key,
        "frozen_input": {"path": str(path), "reference_path": str(reference),
            "file_sha256": file_sha256(path), "reference_sha256": file_sha256(reference),
            "identity": identity, "reference_identity": parent, "pose_sha256": identity["pose_sha256"],
            "chain_map": {"target_chains": ["A"], "binder_chain": "B"}}}
    profiles = {"target_profile": target, "evaluator_profile": evaluator}
    assert verify_completed_binding(obligation, report, **profiles, expected_seed=seed)["seed"] == seed
    with pytest.raises(ValueError, match="frozen evaluation seed"):
        verify_completed_binding(obligation, report, **profiles)  # seed 0 rule
    with pytest.raises(ValueError, match="frozen evaluation seed"):
        verify_completed_binding(obligation, report, **profiles, expected_seed=seed + 1)


def _report(tmp_path, seed):
    """A synthetic audited canonical L report under the new profile with ``seed``."""
    import numpy as np
    from trex.af2_observation import file_sha256, json_sha256, recompute, save_observation
    from trex.af2_protocol import protocol_hash, refilter_protocol
    from trex.tests.fixtures.binder_aligned_report import displaced
    a = displaced(); n = len(a["reference_CA"])

    def write(path, coords):
        lines = []
        for i, xyz in enumerate(coords):
            chain, pos = (chr(65 + i // 24), i % 24 + 1) if i < 72 else ("D", i - 71)
            lines.append(f"ATOM  {i+1:5d}  CA  {'ALA' if i < 72 else 'TRP':3s} {chain}{pos:4d}    "
                         f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 95.00           C")
        path.write_text("\n".join(lines) + "\nEND\n")
    source, pred = tmp_path / "input.pdb", tmp_path / "prediction.pdb"
    write(source, a["reference_CA"]); write(pred, a["prediction_CA"])
    ref37 = np.zeros((n, 37, 3)); ref37[:, 1] = a["reference_CA"]
    pred37 = np.zeros((n, 37, 3)); pred37[:, 1] = a["prediction_CA"]
    mask = np.zeros((n, 37)); mask[:, 1] = 1
    native = recompute(a, NEW)
    # ColabDesign's own RMSD is measured in its native (target-aligned) frame.
    native["binder_scrmsd_ca"] = float(np.sqrt(np.square(a["prediction_CA"][72:] - a["reference_CA"][72:]).sum(1).mean()))
    audit = save_observation(aux=dict(plddt=a["plddt_0_1"], pae=a["pae_A"], atom_positions=pred37, i_ptm=.81),
        inputs=dict(seq_mask=a["seq_mask"], batch=dict(all_atom_positions=ref37, all_atom_mask=mask)),
        target_length=72, input_pdb=source, reference_pdb=source, target_chains="A,B,C", binder_chain="D",
        out_dir=tmp_path, native_metrics=native, prediction_frame="native_target_aligned", observation_profile=NEW)
    protocol = refilter_protocol("af2_refold", model_names=["model_1_multimer_v3"], num_recycles=3,
                                 use_initial_guess=True)
    identity = dict(input_sha256=file_sha256(source), seed=seed, target_chain="A,B,C", binder_chain="D",
                    observation_profile=NEW, metric_reference_sha256=file_sha256(source))
    provenance = dict(weights={"fixture": {"sha256": "synthetic"}}, source_files={"fixture": "synthetic"},
                      runner_files={"fixture": "synthetic"})
    body = dict(input_pdb=str(source), target_chain="A,B,C", binder_chain="D", metric_audit=audit,
        observation_profile=NEW, native_metrics=native, metrics=dict(audit["metrics"], iptm=.81,
            predicted_pdb=str(pred), model_names=["model_1_multimer_v3"]), execution_input=identity,
        scoring_protocol=protocol, scoring_protocol_sha256=protocol_hash(protocol),
        prediction_sha256=file_sha256(pred), evaluator_provenance=provenance,
        evaluator_provenance_sha256=json_sha256(provenance))
    (tmp_path / "af2_expected_protocol.json").write_text(json.dumps(protocol))
    (tmp_path / "af2_expected_input.json").write_text(json.dumps(identity))
    (tmp_path / "af2_refilter_result.json").write_text(json.dumps(body))
    return body


@pytest.mark.parametrize("candidate_id,launch_seed,report_seed,canonical", [
    (L_ID + "_a1", 4242, 4242, True),     # hash-rule L: its launch-pinned seed
    (L_ID + "_a1", 4242, 0, False),       # report seed differs from its launch
    ("tranche_obs_x_a1", 0, 0, True),     # observations keep seed 0
    ("tranche_obs_x_a1", 4242, 4242, False),
])
def test_parser_compares_the_launch_expected_seed(tmp_path, monkeypatch, candidate_id, launch_seed, report_seed,
                                                  canonical):
    from trex.output_parsers.af2_refilter import parse_af2_refilter_output
    from trex.output_parsers.types import ParserContext
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", NEW)
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    body = _report(tmp_path, launch_seed)
    if report_seed != launch_seed:
        body["execution_input"]["seed"] = report_seed
        (tmp_path / "af2_refilter_result.json").write_text(json.dumps(body))
    row = parse_af2_refilter_output(tmp_path, ParserContext("target", "runtime", candidate_id, [],
                                                            binder_chain="D", target_chains_csv="A,B,C"))[0]
    if canonical:
        assert row.bins["evaluation_status"] == "complete" and "pLDDT" in row.metrics
    else:
        # Advisory: measured under refold_* keys, never a canonical class.
        assert "pLDDT" not in row.metrics and row.bins["canonical_evaluation_class"] == "unavailable"


def test_control_L_uses_the_launch_expected_seed(tmp_path):
    from trex.output_parsers.af2_refilter import launch_expected_seed
    body = _report(tmp_path, 4242)
    assert launch_expected_seed(body, tmp_path) == 4242
    assert launch_expected_seed({**body, "observation_profile": STRUCTURAL_BINDER_PROFILE}, tmp_path) == 0
    (tmp_path / "af2_expected_input.json").unlink()
    assert launch_expected_seed(body, tmp_path) is None


def _controller(tmp_path, monkeypatch, profile=NEW, *, seed_entry=True):
    from trex.tests.fixtures.canonical_af2_structural import controller
    return controller(tmp_path, monkeypatch, profile, seed_entry=seed_entry)


def test_controller_freezes_the_campaign_seed_and_names_the_rule_in_request_identity(tmp_path, monkeypatch):
    from trex.archive import Archive
    from trex.execution.tranche_controller import TrancheController
    from trex.schemas import ResultRecord
    controller, candidate, pdb, config = _controller(tmp_path, monkeypatch)
    assert controller.campaign_seed == 7
    frozen = json.loads((controller.archive.root / "tranche_controller_config.json").read_text())
    assert frozen["canonical_evaluation_seed"] == {"rule": "candidate_hash_af2_refilter_v1", "campaign_seed": 7}
    oid = "ab" * 32
    assert controller.canonical_seed(oid) == _hash("tranche_L_" + oid, 7)
    record = ResultRecord("r", [candidate.candidate_id], controller.target.target_id, "fake_generator", {}, 0.001,
                          "ok", {"final_emission_ordinal": "0"}, {"pdb_path": str(pdb)})
    row = controller._row(record, 0)
    assert row["frozen_input"]["request_identity"]["seed"] == "candidate_hash_af2_refilter_v1"
    # A resume without the entry reads the frozen seed; a different seed is a changed configuration.
    resumed = {k: v for k, v in config.items() if k != "canonical_evaluation_seed"}
    again = TrancheController(Archive(controller.archive.root), target=controller.target,
                              target_pdb=controller.target_pdb, config=resumed)
    assert again.campaign_seed == 7
    from trex.identity import ResumeConfigurationChanged
    with pytest.raises(ResumeConfigurationChanged):
        TrancheController(Archive(controller.archive.root), target=controller.target, target_pdb=controller.target_pdb,
                          config={**config, "canonical_evaluation_seed": {"rule": "candidate_hash_af2_refilter_v1",
                                                                          "campaign_seed": 8}})


def test_new_profile_controller_requires_its_frozen_seed(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="frozen canonical evaluation seed"):
        _controller(tmp_path, monkeypatch, seed_entry=False)


def test_seed_zero_profiles_keep_seed_zero_identity(tmp_path, monkeypatch):
    from trex.schemas import ResultRecord
    controller, candidate, pdb, _ = _controller(tmp_path, monkeypatch, STRUCTURAL_BINDER_PROFILE)
    assert controller.campaign_seed is None and controller.canonical_seed("ab" * 32) == 0
    record = ResultRecord("r", [candidate.candidate_id], controller.target.target_id, "fake_generator", {}, 0.001,
                          "ok", {"final_emission_ordinal": "0"}, {"pdb_path": str(pdb)})
    assert controller._row(record, 0)["frozen_input"]["request_identity"]["seed"] == 0

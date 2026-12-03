"""ColabDesign puts i_ptm on aux, independently of its differentiable losses."""
import json
import sys
from types import SimpleNamespace

import pytest

from trex.tests.fixtures.evidence_methods import pdb_file


@pytest.mark.parametrize("iptm", [.81, None])
def test_runner_extracts_aux_iptm_without_changing_scoring_protocol(tmp_path, monkeypatch, iptm):
    from trex import af2_refilter_runner as runner
    from trex.af2_protocol import protocol_hash, refilter_protocol
    source = pdb_file(tmp_path / "input.pdb")
    args = SimpleNamespace(out_dir=tmp_path / "out", community_root=tmp_path / "community",
        protocol="af2_refold", model_names="model_1_multimer_v3", use_initial_guess=1,
        num_recycles=3, use_multimer=True, af2_data_dir=tmp_path, target_chain="A",
        binder_chain="B", input_pdb=source, seed=17)
    class FakeModel:
        _model_names = ["model_1_multimer_v3"]
        def prep_inputs(self, *args, **kwargs):
            pass
        def set_seq(self, **kwargs):
            pass
        def predict(self, **kwargs):
            return {"losses": {"i_pae": .2, "plddt": .1, "rmsd": 1., "i_ptm": .01}, "i_ptm": iptm}
        def save_pdb(self, path, **kwargs):
            pdb_file(runner.Path(path))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "colabdesign", SimpleNamespace(
        __file__=str(args.community_root / "colabdesign/__init__.py"), mk_af_model=lambda **kw: FakeModel()))
    monkeypatch.setattr(runner, "_args", lambda: args)
    runner.main()
    report = json.loads((args.out_dir / "af2_refilter_result.json").read_text())
    assert report["metrics"]["iptm"] == iptm
    assert report["metric_extraction"] == "colabdesign_aux_i_ptm_v1"
    assert report["scoring_protocol_sha256"] == protocol_hash(refilter_protocol(
        "af2_refold", model_names=FakeModel._model_names, num_recycles=3, use_initial_guess=True))


def test_runner_standalone_defaults_are_the_campaign_protocol_and_profile():
    """A bare rescore scores as the campaign does; --use-multimer stays on by default and can be turned off."""
    from trex import af2_refilter_runner as runner
    from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE
    required = ["--input-pdb", "in.pdb", "--out-dir", "out"]
    args = runner._args(required)
    assert (args.protocol, args.observation_profile, args.use_multimer) == ("af2_refold", STRUCTURAL_BINDER_PROFILE, True)
    assert runner._args([*required, "--use-multimer"]).use_multimer is True
    assert runner._args([*required, "--no-use-multimer"]).use_multimer is False


def test_campaign_af2_launch_passes_every_runner_argument_explicitly(tmp_path, monkeypatch):
    """Campaign scoring does not depend on the runner's defaults: the worker command names every
    option except, at most, the two optional inputs, which have no default value (their absence
    means the input pose and the bound default policy, unchanged)."""
    from trex import af2_refilter_runner as runner
    from trex.backends.af2 import prepare_af2_refilter_launch
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    for name in ("TREX_AF2_PROTOCOL", "TREX_CANONICAL_OBSERVATION_PROFILE", "TREX_TRANCHE_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    source = pdb_file(tmp_path / "input.pdb")
    launch = prepare_af2_refilter_launch(
        output_dir=tmp_path / "out", parent_pdb=source, target_chain="A", binder_chain="B", gpu_id="0",
        python=tmp_path / "bin" / "python", community_root=tmp_path, af2_data_dir=tmp_path,
        trex_repo_root=tmp_path, candidate_id="candidate", campaign_seed=3, config_delta={})
    argv = list(launch.argv)
    assert argv[1:3] == ["-m", "trex.af2_refilter_runner"]
    options = {action.option_strings[0] for action in runner._parser()._actions
               if action.option_strings and action.dest != "help"}
    assert options - set(argv[3:]) <= {"--metric-reference-pdb", "--evaluation-policy"}
    assert all(runner._parser().get_default(name) is None for name in ("metric_reference_pdb", "evaluation_policy"))
    parsed = runner._args(argv[3:])
    assert (parsed.protocol, parsed.observation_profile, parsed.use_multimer) == (
        "af2_refold", "canonical_af2_structural_target_aligned", True)

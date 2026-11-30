import json

from trex.backends.af2 import prepare_af2_refilter_launch


def test_compilation_cache_keeps_each_inputs_and_protocol_binding(tmp_path, monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.delenv("TREX_AF2_PROTOCOL", raising=False)
    monkeypatch.delenv("TREX_OBSERVATION_PROFILE", raising=False)
    monkeypatch.setenv("TREX_AF2_COMPILATION_CACHE_DIR", str(tmp_path / "owned-cache"))
    first = tmp_path / "first.pdb"; first.write_text("first input")
    second = tmp_path / "second.pdb"; second.write_text("second input")
    common = dict(target_chain="A", binder_chain="B", gpu_id="0", python=tmp_path / "bin" / "python",
        community_root=tmp_path, af2_data_dir=tmp_path, trex_repo_root=tmp_path,
        candidate_id="candidate", campaign_seed=3, config_delta={})
    a = prepare_af2_refilter_launch(output_dir=tmp_path / "a", parent_pdb=first, **common)
    b = prepare_af2_refilter_launch(output_dir=tmp_path / "b", parent_pdb=second, **common)
    assert a.environment["JAX_COMPILATION_CACHE_DIR"] == b.environment["JAX_COMPILATION_CACHE_DIR"]
    assert (tmp_path / "owned-cache").stat().st_mode & 0o777 == 0o700
    expected = [json.loads((tmp_path / key / "af2_expected_input.json").read_text()) for key in ("a", "b")]
    assert expected[0]["input_sha256"] != expected[1]["input_sha256"]
    assert expected[0]["seed"] == expected[1]["seed"]
    protocols = [(tmp_path / key / "af2_expected_protocol.json").read_bytes() for key in ("a", "b")]
    assert protocols[0] == protocols[1]

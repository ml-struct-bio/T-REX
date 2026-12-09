"""The plugin launches ProteinMPNN exactly as the former built-in family did (v1.1.0)."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from trex.backend_extensions import BackendLaunchContext
from trex.schemas import ActionCandidate, TargetConstraint
from trex_proteinmpnn.adapter import create_adapter, create_soluble_adapter


def _builtin_argv(python, mpnn, parent, out, weights):
    # protein_mpnn_run.py argv of trex/backends/proteinmpnn.py at v1.1.0 (2dbd3cc).
    seed = int(hashlib.sha256(b"cand-1|mpnn|s7").hexdigest()[:8], 16) % 1_000_000
    return [str(python), str(mpnn / "protein_mpnn_run.py"), "--pdb_path", str(parent),
            "--pdb_path_chains", "B", "--out_folder", str(out), "--num_seq_per_target", "12",
            "--batch_size", "1", "--sampling_temp", "0.2", "--seed", str(seed),
            "--model_name", "v_48_030", "--backbone_noise", "0.1",
            "--path_to_model_weights", str(mpnn / weights), "--suppress_print", "1",
            "--omit_AAs", "CX"]


@pytest.mark.parametrize("factory,weights", [(create_adapter, "vanilla_model_weights"),
                                             (create_soluble_adapter, "soluble_model_weights")])
def test_plugin_argv_and_receipt_match_builtin(tmp_path, monkeypatch, factory, weights):
    community = tmp_path / "complexa/community_models"
    mpnn = community / "ProteinMPNN"
    for name in ("protein_mpnn_run.py", "protein_mpnn_utils.py",
                 *(f"{folder}/v_48_0{n}.pt" for folder in ("vanilla_model_weights", "soluble_model_weights")
                   for n in ("02", "10", "20", "30"))):
        (mpnn / name).parent.mkdir(parents=True, exist_ok=True)
        (mpnn / name).write_text(name)
    python = tmp_path / "env/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("python")
    parent = tmp_path / "parent.pdb"
    parent.write_text("ATOM\n")
    for key in [k for k in os.environ if k.startswith("TREX_")]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("TREX_LEGACY_COMPLEXA_REPO", str(tmp_path / "complexa"))
    monkeypatch.setenv("TREX_COMPLEXA_PYTHON", str(python))
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "canonical_af2_binder_aligned")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    delta = {"num_seq_per_target": 12, "sampling_temp": 0.2, "model_name": "v_48_030",
             "backbone_noise": 0.1, "omit_AAs": "CX"}
    candidate = ActionCandidate("cand-1", [], "parent-1", "proteinmpnn_redesign", delta)
    out = tmp_path / "worker"
    context = BackendLaunchContext(candidate=candidate, output_root=out,
                                   target=TargetConstraint(target_id="t", target_class="protein", chain_ids=["A"]),
                                   target_pdb=parent, gpu_id="0", length_range=(80, 150),
                                   parent_pdb=parent, parent_result_id="parent-1",
                                   target_chains_csv="A", binder_chain="B", campaign_seed=7)
    command = factory().build_command(context)
    expected = _builtin_argv(python, mpnn.resolve(), parent, out, weights)
    assert list(command.argv) == expected
    assert command.output_dir == out
    receipt = json.loads((out / "proteinmpnn_input_receipt.json").read_text())
    assert receipt["argv"] == expected
    assert sorted(receipt["runtime_files"]) == sorted(str(path) for path in (
        mpnn.resolve() / "protein_mpnn_run.py", mpnn.resolve() / "protein_mpnn_utils.py",
        mpnn.resolve() / weights / "v_48_030.pt"))
    assert {k: receipt[k] for k in ("schema", "candidate_id", "binder_chain")} == {
        "schema": "trex.native-proteinmpnn-input.v1", "candidate_id": "cand-1", "binder_chain": "B"}

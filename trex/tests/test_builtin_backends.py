"""Contract tests for built-in backend command construction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trex.backends.af2 import prepare_af2_refilter_launch
from trex.backends.complexa import (
    build_complexa_overrides,
    build_complexa_shell_command,
    canonical_af2_overrides,
    refinement_overrides,
)
from trex.backends.proteinmpnn import prepare_proteinmpnn_launch


def _argument(argv: tuple[str, ...], name: str) -> str:
    return argv[argv.index(name) + 1]


def _write_numbered_pdb(
    path: Path,
    residues: list[tuple[str, int, str]],
) -> None:
    lines = []
    for serial, (chain, residue_number, insertion_code) in enumerate(
        residues,
        start=1,
    ):
        lines.append(
            f"ATOM  {serial:5d}  CA  ALA {chain}{residue_number:4d}"
            f"{insertion_code:1s}   {float(serial):8.3f}{0.0:8.3f}{0.0:8.3f}"
            "  1.00 20.00           C"
        )
    path.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize(
    "family,algorithm,specific_override",
    [
        (
            "complexa_beam",
            "beam-search",
            "++generation.search.beam_search.beam_width=4",
        ),
        (
            "complexa_fk_steering",
            "fk-steering",
            "++generation.search.fk_steering.temperature=0.2",
        ),
        (
            "complexa_best_of_n",
            "best-of-n",
            "++generation.search.best_of_n.replicas=3",
        ),
        (
            "complexa_mcts",
            "mcts",
            "++generation.search.mcts.n_simulations=8",
        ),
    ],
)
def test_complexa_family_uses_one_canonical_override_builder(
    family: str,
    algorithm: str,
    specific_override: str,
) -> None:
    overrides = build_complexa_overrides(
        family=family,
        candidate_id="candidate-1",
        config_delta={
            "nsteps": 300,
            "beam_width": 4,
            "temperature": 0.2,
            "replicas": 3,
            "n_simulations": 8,
        },
        target_id="target-1",
        run_name="run-1",
        repo=Path("/opt/complexa"),
        campaign_seed=11,
    )

    assert f"++generation.search.algorithm={algorithm}" in overrides
    assert specific_override in overrides
    assert "++generation.search.step_checkpoints=[0,75,150,225,300]" in overrides
    assert "++job_id=0" in overrides
    assert sum(item.startswith("++seed=") for item in overrides) == 1
    for canonical in canonical_af2_overrides():
        assert canonical in overrides


def test_complexa_launch_seed_is_deterministic_and_campaign_specific() -> None:
    common = {
        "family": "complexa_beam",
        "candidate_id": "candidate-1",
        "config_delta": {},
        "target_id": "target-1",
        "run_name": "run-1",
        "repo": Path("/opt/complexa"),
    }

    first = build_complexa_overrides(**common, campaign_seed=1)
    repeated = build_complexa_overrides(**common, campaign_seed=1)
    replicate = build_complexa_overrides(**common, campaign_seed=2)

    first_seed = next(item for item in first if item.startswith("++seed="))
    repeated_seed = next(item for item in repeated if item.startswith("++seed="))
    replicate_seed = next(item for item in replicate if item.startswith("++seed="))
    assert first_seed == repeated_seed
    assert first_seed != replicate_seed


def test_complexa_output_namespace_does_not_change_launch_seed() -> None:
    common = {
        "family": "complexa_beam",
        "candidate_id": "candidate-1",
        "config_delta": {},
        "target_id": "target-1",
        "repo": Path("/opt/complexa"),
        "campaign_seed": 1,
    }
    historical = build_complexa_overrides(**common, run_name="run-1")
    isolated = build_complexa_overrides(
        **common,
        run_name="run-1-a123456789abc",
        seed_run_name="run-1",
    )

    historical_seed = next(item for item in historical if item.startswith("++seed="))
    isolated_seed = next(item for item in isolated if item.startswith("++seed="))
    assert historical_seed == isolated_seed
    assert "++run_name=run-1-a123456789abc" in isolated


def test_greedy_knobs_activate_the_required_refinement() -> None:
    overrides = refinement_overrides(
        {
            "n_greedy_iters": 5,
            "enable_greedy_optimization": True,
        }
    )

    assert "++generation.refinement.algorithm=sequence_hallucination" in overrides
    assert "++generation.refinement.n_greedy_iters=5" in overrides
    assert "++generation.refinement.enable_greedy_optimization=true" in overrides


def test_complexa_shell_boundary_quotes_paths_and_override_values() -> None:
    command = build_complexa_shell_command(
        repo=Path("/opt/Complexa checkout"),
        python=Path("/opt/python env/bin/python"),
        overrides=["++generation.task_name=target with space"],
    )

    assert "cd '/opt/Complexa checkout' &&" in command
    assert "'/opt/python env/bin/python' -m proteinfoundation.generate" in command
    assert "'++generation.task_name=target with space'" in command


@pytest.mark.parametrize("goal,observation", [
    ("structural_campaign", "canonical_af2_binder_aligned"),
    pytest.param("structural_campaign", "native_af2", marks=pytest.mark.native_library),  # native seed derivation
])
def test_af2_refilter_builder_preserves_scientific_parameters_and_seed(
    tmp_path: Path, monkeypatch, goal, observation,
) -> None:
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", goal)
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", observation)
    common = dict(
        output_dir=tmp_path / "af2",
        parent_pdb=tmp_path / "parent.pdb",
        target_chain="A,C",
        binder_chain="D",
        gpu_id="2",
        python=tmp_path / "af2-env/bin/python",
        community_root=tmp_path / "community_models",
        af2_data_dir=tmp_path / "community_models/ckpts/AF2",
        trex_repo_root=tmp_path / "T-REX",
        candidate_id="candidate-7",
        config_delta={
            "model_names": "model_2_multimer_v3",
            "num_recycles": 5,
            "use_initial_guess": 0,
        },
    )

    _write_numbered_pdb(common["parent_pdb"], [("A", 1, ""), ("C", 1, ""), ("D", 1, "")])
    first = prepare_af2_refilter_launch(**common, campaign_seed=41)
    repeated = prepare_af2_refilter_launch(**common, campaign_seed=41)
    replicate = prepare_af2_refilter_launch(**common, campaign_seed=42)

    assert _argument(first.argv, "--target-chain") == "A,C"
    assert _argument(first.argv, "--binder-chain") == "D"
    assert _argument(first.argv, "--model-names") == "model_2_multimer_v3"
    assert _argument(first.argv, "--num-recycles") == "5"
    assert _argument(first.argv, "--use-initial-guess") == "0"
    assert _argument(first.argv, "--seed") == _argument(repeated.argv, "--seed")
    if observation == "native_af2":
        # Native library seeding: derived from the candidate and the campaign seed.
        assert _argument(first.argv, "--seed") != _argument(replicate.argv, "--seed")
    else:
        # Campaign pair: every canonical evaluation uses the frozen evaluator seed 0.
        assert {_argument(launch.argv, "--seed") for launch in (first, repeated, replicate)} == {"0"}
    assert first.environment["CUDA_VISIBLE_DEVICES"] == "2"
    assert first.environment["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert first.environment["PYTHONPATH"].startswith(f"{tmp_path / 'T-REX'}:")


def test_proteinmpnn_builder_preserves_chain_parameters_and_seed(
    tmp_path: Path,
) -> None:
    common = dict(
        output_dir=tmp_path / "mpnn",
        parent_pdb=tmp_path / "parent.pdb",
        binder_chain="D",
        gpu_id="4",
        python=tmp_path / "complexa-env/bin/python",
        proteinmpnn_dir=tmp_path / "community_models/ProteinMPNN",
        candidate_id="candidate-8",
        config_delta={
            "num_seq_per_target": 12,
            "sampling_temp": 0.2,
            "model_name": "v_48_030",
            "backbone_noise": 0.1,
            "omit_AAs": "CX",
        },
    )

    first = prepare_proteinmpnn_launch(**common, campaign_seed=9)
    repeated = prepare_proteinmpnn_launch(**common, campaign_seed=9)
    replicate = prepare_proteinmpnn_launch(**common, campaign_seed=10)

    assert _argument(first.argv, "--pdb_path_chains") == "D"
    assert _argument(first.argv, "--num_seq_per_target") == "12"
    assert _argument(first.argv, "--sampling_temp") == "0.2"
    assert _argument(first.argv, "--model_name") == "v_48_030"
    assert _argument(first.argv, "--backbone_noise") == "0.1"
    assert _argument(first.argv, "--omit_AAs") == "CX"
    assert _argument(first.argv, "--seed") == _argument(repeated.argv, "--seed")
    assert _argument(first.argv, "--seed") != _argument(replicate.argv, "--seed")
    assert first.environment["CUDA_VISIBLE_DEVICES"] == "4"

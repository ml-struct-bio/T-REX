"""Deterministic command construction for built-in Complexa families."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
from pathlib import Path
from typing import Mapping


ALGORITHM_BY_FAMILY = {
    "complexa_beam": "beam-search",
    "complexa_best_of_n": "best-of-n",
    "complexa_fk_steering": "fk-steering",
    "complexa_mcts": "mcts",
    "complexa_single_pass": "single-pass",
}

NAMESPACE_BY_ALGORITHM = {
    "beam-search": "beam_search",
    "fk-steering": "fk_steering",
    "mcts": "mcts",
    "best-of-n": "best_of_n",
    "single-pass": None,
}


def bounded_complexa_config(config_delta: Mapping[str, object] | None) -> dict[str, object]:
    """Preserve upstream/explicit settings; an optional ceiling never rewrites them."""
    delta = dict(config_delta or {})
    requested = delta.get("batch_size")
    if "batch_size" in delta and (type(requested) is not int or requested < 1):
        raise ValueError("Complexa batch_size must be a positive integer")
    raw = os.environ.get("TREX_COMPLEXA_MAX_BATCH_SIZE", "").strip()
    if raw:
        try:
            cap = int(raw)
        except ValueError as exc:
            raise ValueError("TREX_COMPLEXA_MAX_BATCH_SIZE must be a positive integer or unset") from exc
        if cap < 1:
            raise ValueError("TREX_COMPLEXA_MAX_BATCH_SIZE must be positive")
        if requested is None:
            raise ValueError("Explicit Complexa batch ceiling requires an explicit batch_size; upstream default is not silently changed")
        if requested > cap:
            raise ValueError(f"Requested Complexa batch_size={requested} exceeds explicit ceiling={cap}; no automatic clipping")
    return delta


def refinement_overrides(config_delta: Mapping[str, object]) -> list[str]:
    """Return internally consistent sequence-refinement Hydra overrides."""

    overrides: list[str] = []
    from ..methods.official_defaults import refinement_algorithm
    algorithm = refinement_algorithm(config_delta)
    if "refinement_algorithm" in config_delta or algorithm:
        overrides.append(
            "++generation.refinement.algorithm=" f"{algorithm or 'null'}"
        )
    if algorithm == "sequence_hallucination":
        if "n_greedy_iters" in config_delta:
            overrides.append(
                "++generation.refinement.n_greedy_iters="
                f"{int(config_delta['n_greedy_iters'])}"
            )
        if "enable_greedy_optimization" in config_delta:
            enabled = bool(config_delta["enable_greedy_optimization"])
            overrides.append(
                "++generation.refinement.enable_greedy_optimization="
                f"{str(enabled).lower()}"
            )
        if "greedy_percentage" in config_delta:
            overrides.append(
                "++generation.refinement.greedy_percentage="
                f"{float(config_delta['greedy_percentage'])}"
            )
    return overrides


def phase_workload(family: str, config: Mapping[str, object]) -> dict[str, object]:
    """Describe native phase order without treating a work cap as time needed."""
    from ..methods.official_defaults import greedy_refinement_requested
    refinement = config.get("refinement_algorithm") == "sequence_hallucination" or greedy_refinement_requested(config)
    factor_key = "replicas" if family == "complexa_best_of_n" else "beam_width"
    count = None
    if family in {"complexa_best_of_n", "complexa_beam", "complexa_fk_steering"}:
        if "nsamples" in config and factor_key in config:
            count = int(config["nsamples"]) * int(config[factor_key])
    return {"refinement_enabled": refinement,
            "finalists_before_filter": count,
            "refinement_finalists": count if refinement else 0,
            "count_scope": "configured total finals; native phase receipt records actual per-batch count; lookahead refinement, if enabled natively, is additional",
            "filter_samples_limit": config.get("filter_samples_limit"),
            "filter_scope": "post-refinement and post-reward; does not bound refinement work",
            "runtime_estimate": "unknown; search-work admission is not a runtime guarantee"}


def reward_filter_overrides(config_delta: Mapping[str, object]) -> list[str]:
    """Return bounded hard-target reward and filtering overrides."""

    overrides: list[str] = []
    if "filter_samples_limit" in config_delta:
        overrides.append(
            "++generation.filter.filter_samples_limit="
            f"{int(config_delta['filter_samples_limit'])}"
        )
    reward_keys = {
        "reward_i_pae_weight": "i_pae",
        "reward_plddt_weight": "plddt",
        "reward_min_ipae_weight": "min_ipae",
        "reward_min_ipsae_weight": "min_ipsae",
        "reward_avg_ipsae_weight": "avg_ipsae",
        "reward_max_ipsae_weight": "max_ipsae",
        "reward_i_con_weight": "i_con",
        "reward_i_ptm_weight": "i_ptm",
    }
    from ..methods.official_defaults import COMPLEXA_REWARD_CONTRACTS, DEFAULT_COMPLEXA_REWARD_CONTRACT
    contract = (os.environ.get("TREX_COMPLEXA_REWARD_CONTRACT", DEFAULT_COMPLEXA_REWARD_CONTRACT))
    if contract not in COMPLEXA_REWARD_CONTRACTS:
        raise ValueError("Unknown Complexa reward contract")
    for config_key, reward_key in reward_keys.items():
        if config_key in config_delta:
            weight = float(config_delta[config_key])
            # Pinned AF2 exposes 1-pLDDT and 1-ipTM losses, not raw confidence.
            if contract == "confidence_reward" and reward_key in {"plddt", "i_ptm"}:
                weight = -weight
            overrides.append(
                "++generation.reward_model.reward_models.af2folding."
                f"reward_weights.{reward_key}={weight}"
            )
    return overrides


#: Launch settings T-REX sets itself under the drawing rule (``trex.af2_models``); a launch there
#: that names one is refused.
TREX_SET_PARAMETERS = frozenset({"reward_af2_model_nums"})
#: Every other profile: the launch selects the AF2 reward model(s), model_1 (index 0) unless it
#: names the official Complexa pool (alphafold2_reward.py:110, models 0-4). A model pool alone
#: does not set ColabDesign's num_models; that upstream evaluation-count setting is kept.
REWARD_AF2_MODEL_NUMS = {"0": "0", "0,1,2,3,4": "[0,1,2,3,4]"}


def reward_model_index(candidate_id: str, campaign_seed: int, observation_profile) -> int:
    """The one AF2-Multimer model (index) of Complexa's AF2 reward for this launch.

    Under the drawing rule (``trex.af2_models``) it is the launch's draw; otherwise model_1 (0).
    Complexa's reward otherwise evaluates its first pool model only (alphafold2_reward.py:279
    sample_models=False; ColabDesign num_models=1), so one index states the effective model.
    """
    from ..af2_models import CANDIDATE_HASH_MODEL_RULE, drawn_model_index, model_rule
    if model_rule(observation_profile) != CANDIDATE_HASH_MODEL_RULE:
        return 0
    return drawn_model_index(candidate_id, campaign_seed)


def canonical_af2_overrides(model_index: int = 0) -> list[str]:
    """Complexa's AF2 reward settings: one multimer model, 3 recycles, initial guess.

    The model index is a scalar override: ColabDesign wraps a non-list ``models`` value in a
    list (af/design.py ``_get_model_nums``), so the reward runs exactly that model.
    """
    if type(model_index) is not int or not 0 <= model_index < 5:
        raise ValueError("Complexa AF2 reward model index must be 0-4")
    return [
        f"++generation.reward_model.reward_models.af2folding.model_nums={model_index}",
        "++generation.reward_model.reward_models.af2folding.num_recycles=3",
        "++generation.reward_model.reward_models.af2folding.use_initial_guess=True",
        "++generation.reward_model.reward_models.af2folding.use_multimer=True",
    ]


def selected_af2_overrides(model_nums: str = "0") -> list[str]:
    """Complexa's AF2 reward settings of a launch that selects its reward model(s) (every profile
    without the drawing rule): ``reward_af2_model_nums``, 3 recycles, initial guess."""
    if model_nums not in REWARD_AF2_MODEL_NUMS:
        raise ValueError(f"reward_af2_model_nums must be one of {sorted(REWARD_AF2_MODEL_NUMS)}")
    overrides = [f"++generation.reward_model.reward_models.af2folding.model_nums={REWARD_AF2_MODEL_NUMS[model_nums]}",
                 *canonical_af2_overrides(0)[1:]]
    if model_nums != "0":
        # Hydra otherwise passes ListConfig into ColabDesign, whose selector only
        # recognizes Python list and treats the whole ListConfig as a model name.
        # Convert this AF2 constructor's containers, not the entire native config.
        overrides.append("++generation.reward_model.reward_models.af2folding._convert_=all")
    return overrides


def effective_complexa_config(family: str, config_delta: Mapping[str, object] | None) -> dict[str, object]:
    """The settings a launch states explicitly: the candidate's bounded values plus, under a
    Complexa MCTS initial-default profile, its initial defaults for the settings the Planner
    omitted (explicit values always win). Without a profile (target-frame: native_generic) it is the bounded delta.
    Every other omitted setting inherits the pinned native config."""
    delta = bounded_complexa_config(config_delta)
    from ..methods.official_defaults import (DEFAULT_COMPLEXA_REWARD_CONTRACT, PROFILE_SOURCES, fill_initial,
                                              initial_overrides, mcts_profile)
    if initial_overrides(family):
        required = PROFILE_SOURCES[mcts_profile()]["requires_reward_contract"]
        if os.environ.get("TREX_COMPLEXA_REWARD_CONTRACT", DEFAULT_COMPLEXA_REWARD_CONTRACT) != required:
            raise ValueError(f"Complexa MCTS initial default {mcts_profile()} requires the {required} "
                             "reward contract (pLDDT reward sign)")
        delta = fill_initial(family, delta)
    return delta


def initial_default_record(family: str) -> dict | None:
    """Launch-receipt record of the initial-default profile that filled omitted settings (None without one)."""
    from ..methods.official_defaults import PROFILE_SOURCES, initial_overrides, mcts_profile
    filled = initial_overrides(family)
    if not filled:
        return None
    return {"profile": mcts_profile(), **PROFILE_SOURCES[mcts_profile()], "values": filled}


def _launch_seed(candidate_id: str, run_name: str, campaign_seed: int) -> int:
    material = f"{candidate_id}|{run_name}|s{campaign_seed}".encode()
    return int(hashlib.sha256(material).hexdigest()[:8], 16) % 1_000_000


def build_complexa_overrides(
    *,
    family: str,
    candidate_id: str,
    config_delta: Mapping[str, object] | None,
    target_id: str,
    run_name: str,
    repo: Path,
    campaign_seed: int,
    seed_run_name: str | None = None,
) -> list[str]:
    """Compile one validated candidate into the complete Hydra override list."""

    repo = repo.expanduser().resolve()
    algorithm = ALGORITHM_BY_FAMILY.get(family, "beam-search")
    namespace = NAMESPACE_BY_ALGORITHM.get(algorithm)
    seed = _launch_seed(
        candidate_id,
        seed_run_name if seed_run_name is not None else run_name,
        campaign_seed,
    )
    overrides = [
        f"++generation.task_name={target_id}",
        f"++ckpt_path={repo}/ckpts",
        "++ckpt_name=complexa.ckpt",
        f"++autoencoder_ckpt_path={repo}/ckpts/complexa_ae.ckpt",
        f"++run_name={run_name}",
        "++gen_njobs=1",
        "++job_id=0",
        f"++seed={seed}",
        "++base_config_name=search_binder_local_pipeline",
        f"++generation.search.algorithm={algorithm}",
    ]
    # A profile initial default fills only settings the Planner omitted; an explicit
    # value (including the generic native one) always wins. Recorded in the overrides.
    delta = effective_complexa_config(family, config_delta)
    from ..design_contracts import active_length_limits, length_range
    limits = active_length_limits()
    from .complexa_config import config_directory
    registry_path = config_directory(repo) / "targets/targets_dict.yaml"
    if limits or registry_path.is_file():
        import yaml
        targets = yaml.safe_load(registry_path.read_text())
        target_dict = targets.get("target_dict_cfg", targets)
        if limits:
            length_range(target_dict[target_id]["binder_length"], limits=limits)
        native_target_path = target_dict.get(target_id, {}).get("target_path")
        if (isinstance(native_target_path, str) and native_target_path
                and "${" not in native_target_path and not Path(native_target_path).is_absolute()):
            # Prepared configs can preserve an existing relative target entry.
            # Bind the same file against the previous native cwd before moving
            # generation into the worker; leave native interpolation untouched.
            absolute_target = str((repo / native_target_path).resolve())
            overrides.append(
                f"++generation.target_dict_cfg.{target_id}.target_path={json.dumps(absolute_target)}"
            )
    if "nsteps" in delta:
        nsteps = int(delta["nsteps"])
        checkpoints = sorted(
            {
                0,
                nsteps // 4,
                nsteps // 2,
                3 * nsteps // 4,
                nsteps,
            }
        )
        overrides.extend(
            [
                f"++generation.args.nsteps={nsteps}",
                "++generation.search.step_checkpoints="
                f"[{','.join(str(value) for value in checkpoints)}]",
            ]
        )
    if "nsamples" in delta:
        overrides.append(
            f"++generation.dataloader.dataset.nres.nsamples={int(delta['nsamples'])}"
        )
    if "batch_size" in delta:
        overrides.append(
            f"++generation.dataloader.batch_size={int(delta['batch_size'])}"
        )
    if "sc_scale_noise" in delta:
        overrides.append(
            "++generation.model.bb_ca.simulation_step_params.sc_scale_noise="
            f"{float(delta['sc_scale_noise'])}"
        )
    if "latent_noise_scale" in delta:
        overrides.append("++generation.model.local_latents.simulation_step_params.sc_scale_noise="
                         f"{float(delta['latent_noise_scale'])}")
    overrides.extend(refinement_overrides(delta))
    from ..af2_models import CANDIDATE_HASH_MODEL_RULE, model_rule
    from ..af2_protocol import selected_observation_profile
    observation_profile = selected_observation_profile()
    if model_rule(observation_profile) == CANDIDATE_HASH_MODEL_RULE:
        refused = TREX_SET_PARAMETERS & set(delta)
        if refused:
            raise ValueError(f"{sorted(refused)[0]} is set by T-REX, not by a launch")
        overrides.extend(canonical_af2_overrides(reward_model_index(candidate_id, campaign_seed,
                                                                    observation_profile)))
    else:
        overrides.extend(selected_af2_overrides(str(delta.get("reward_af2_model_nums", "0"))))
    overrides.extend(reward_filter_overrides(delta))

    if namespace in {"beam_search", "fk_steering"}:
        prefix = f"generation.search.{namespace}"
        if "beam_width" in delta:
            overrides.append(f"++{prefix}.beam_width={int(delta['beam_width'])}")
        if "n_branch" in delta:
            overrides.append(f"++{prefix}.n_branch={int(delta['n_branch'])}")
        if "temperature" in delta and namespace == "fk_steering":
            overrides.append(f"++{prefix}.temperature={float(delta['temperature'])}")
    elif namespace == "best_of_n" and "replicas" in delta:
        overrides.append(
            f"++generation.search.best_of_n.replicas={int(delta['replicas'])}"
        )
    elif namespace == "mcts":
        prefix = "generation.search.mcts"
        if "n_simulations" in delta:
            overrides.append(f"++{prefix}.n_simulations={int(delta['n_simulations'])}")
        if "exploration_prob" in delta:
            overrides.append(
                f"++{prefix}.exploration_prob={float(delta['exploration_prob'])}"
            )
        if "exploration_constant" in delta:
            overrides.append(
                "++generation.search.mcts.exploration_constant="
                f"{float(delta['exploration_constant'])}"
            )
    return overrides


def progress_protocol_id(overrides: list[str]) -> str:
    stable = [v for v in overrides if not v.startswith(("++run_name=", "++seed="))]
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


def build_complexa_shell_command(
    *,
    repo: Path,
    python: Path,
    overrides: list[str],
    progress_path: Path | None = None,
    candidate_id: str | None = None,
    worker_out: Path | None = None,
) -> str:
    """Source the checkout environment before generating inside the worker directory.

    Only the child shell changes directory. Keeping native setup responsible for
    its relative output path also preserves its seed initialization.
    """

    repo = repo.expanduser().resolve()
    # Resolving an interpreter symlink would bypass its virtual environment.
    python = Path(os.path.abspath(python.expanduser()))
    override_text = " ".join(shlex.quote(value) for value in overrides)
    from .complexa_config import config_directory
    native_configs = config_directory(repo).resolve()
    generation_directory = (worker_out.expanduser().resolve() if worker_out is not None else repo)
    pythonpath = f"{repo / 'src'}:{repo / 'community_models'}"
    origin_check = (
        "import importlib.util,pathlib; "
        f"root=pathlib.Path({str(repo.resolve())!r}); "
        "specs=[(importlib.util.find_spec(n),root/p) for n,p in "
        "[('proteinfoundation','src/proteinfoundation'),('colabdesign','community_models/colabdesign')]]; "
        "assert all(s is not None and all(pathlib.Path(p).resolve().is_relative_to(r) "
        "for p in ([s.origin] if s.origin else list(s.submodule_search_locations or []))) "
        "for s,r in specs), 'Complexa/ColabDesign import escaped private checkout'"
    )
    progress_environment = ""
    if progress_path is not None:
        if not candidate_id:
            raise ValueError("Worker progress requires explicit candidate_id")
        protocol = progress_protocol_id(overrides)
        progress_environment = (
            f"export TREX_AF2_PROGRESS_JSONL={shlex.quote(str(progress_path.resolve()))} "
            f"TREX_AF2_PROGRESS_PROTOCOL_ID={shlex.quote(protocol)} "
            f"TREX_CANDIDATE_ID={shlex.quote(candidate_id)} && "
        )
    # Fail-closed AF2 verification in the reviewed overlay applies under every campaign
    # goal profile. selected_protocol() validates TREX_AF2_PROTOCOL.
    from ..af2_protocol import selected_protocol
    from ..campaign_profiles import goal_profile
    if selected_protocol() != "af2_refold":
        goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    strict_environment = "export TREX_AF2_STRICT_VERIFICATION=1 && "
    # Recorded non-scientific runtime setting (JAX allocator policy) of every Complexa
    # variant (trex.methods.runtime_settings); exported after env.sh so it is the value the
    # process runs with.
    from ..methods.runtime_settings import COMPLEXA_PREFIX, runtime_environment
    runtime = runtime_environment(COMPLEXA_PREFIX)
    runtime_environment_exports = ("export " + " ".join(f"{name}={shlex.quote(value)}"
                                                        for name, value in sorted(runtime.items())) + " && "
                                   if runtime else "")
    return (
        f"cd {shlex.quote(str(repo))} && "
        "set -a && source env.sh > /dev/null 2>&1 && set +a && "
        f"export PYTHONPATH={shlex.quote(pythonpath)} PYTHONDONTWRITEBYTECODE=1 && "
        f"{shlex.quote(str(python))} -c {shlex.quote(origin_check)} && "
        f"{strict_environment}"
        f"{runtime_environment_exports}"
        f"{progress_environment}"
        f"cd {shlex.quote(str(generation_directory))} && "
        f"{shlex.quote(str(python))} -m proteinfoundation.generate "
        f"--config-path {shlex.quote(str(native_configs))} "
        "--config-name search_binder_local_pipeline "
        f"{override_text}"
    )


__all__ = [
    "ALGORITHM_BY_FAMILY",
    "NAMESPACE_BY_ALGORITHM",
    "build_complexa_overrides",
    "bounded_complexa_config",
    "build_complexa_shell_command",
    "canonical_af2_overrides",
    "effective_complexa_config",
    "initial_default_record",
    "refinement_overrides",
    "reward_filter_overrides",
]

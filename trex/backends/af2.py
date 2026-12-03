"""AF2 refilter launch construction.

The controller owns scheduling and process lifecycle. This module owns the
scientific command contract so it can be reviewed and tested independently.
"""

from __future__ import annotations
from ..campaign_profiles import CANONICAL_OBSERVATION_PROFILES, STRUCTURAL_TARGET_PROFILE


import hashlib
import json
import os
import re
from pathlib import Path
from typing import Mapping

from .process_management import WorkerLaunch, isolated_subprocess_environment


def _launch_seed(candidate_id: str, campaign_seed: int) -> int:
    seed_key = f"{candidate_id}|af2_refilter|s{campaign_seed}".encode()
    return int(hashlib.sha256(seed_key).hexdigest()[:8], 16) % 1_000_000


#: Seed rule of a canonical L under ``canonical_af2_structural_target_aligned``: a per-candidate
#: hash of the attempt-stable L id ``tranche_L_{obligation_id}`` and the frozen campaign seed.
CANDIDATE_HASH_SEED_RULE = "candidate_hash_af2_refilter_v1"
#: Seed rule of every other canonical evaluation (other profiles, observations, canaries).
SEED_ZERO_RULE = "seed_zero"
L_PREFIX = "tranche_L_"


def canonical_seed_rule(observation_profile: str) -> str:
    return CANDIDATE_HASH_SEED_RULE if observation_profile == STRUCTURAL_TARGET_PROFILE else SEED_ZERO_RULE


def canonical_l_seed(obligation_id: str, campaign_seed: int) -> int:
    """The AF2 seed of canonical L ``tranche_L_{obligation_id}``; a retry keeps it."""
    if type(campaign_seed) is not int or campaign_seed < 0:
        raise ValueError("Canonical L seed requires the frozen nonnegative campaign seed")
    return _launch_seed(f"{L_PREFIX}{obligation_id}", campaign_seed)


SEED_CONFIG_KEY = "canonical_evaluation_seed"


def canonical_evaluation_seed(observation_profile: str, campaign_seed: int) -> dict:
    """Tranche-config entry freezing the campaign seed of the hash rule ({} under seed zero)."""
    if canonical_seed_rule(observation_profile) != CANDIDATE_HASH_SEED_RULE:
        return {}
    if type(campaign_seed) is not int or campaign_seed < 0:
        raise ValueError("Canonical L seed requires the frozen nonnegative campaign seed")
    return {SEED_CONFIG_KEY: {"rule": CANDIDATE_HASH_SEED_RULE, "campaign_seed": campaign_seed}}


def frozen_campaign_seed(config: dict) -> int | None:
    """The frozen campaign seed of a hash-rule controller config; None under seed zero."""
    if canonical_seed_rule(config.get("observation_profile")) != CANDIDATE_HASH_SEED_RULE:
        if SEED_CONFIG_KEY in config:
            raise ValueError("A seed-zero observation profile carries no canonical evaluation seed")
        return None
    value = config.get(SEED_CONFIG_KEY)
    if (not isinstance(value, dict) or set(value) != {"rule", "campaign_seed"}
            or value["rule"] != CANDIDATE_HASH_SEED_RULE
            or type(value["campaign_seed"]) is not int or value["campaign_seed"] < 0):
        raise ValueError("Controller config lacks its frozen canonical evaluation seed")
    return value["campaign_seed"]


def _canonical_seed(observation_profile: str, candidate_id: str, campaign_seed: int) -> int:
    """Seed 0, except a canonical L under the per-candidate hash rule."""
    if canonical_seed_rule(observation_profile) != CANDIDATE_HASH_SEED_RULE or not candidate_id.startswith(L_PREFIX):
        return 0
    match = re.fullmatch(re.escape(L_PREFIX) + r"(.+)_a[1-9][0-9]*", candidate_id)
    if match is None:
        raise ValueError("Canonical L candidate lacks its attempt-stable obligation id")
    return canonical_l_seed(match.group(1), campaign_seed)


def canonical_l_model(obligation_id: str, campaign_seed: int) -> str:
    """The AF2-Multimer model of canonical L ``tranche_L_{obligation_id}``; a retry keeps it."""
    from ..af2_models import drawn_model
    return drawn_model(f"{L_PREFIX}{obligation_id}", campaign_seed)


def _canonical_model(observation_profile: str, candidate_id: str, campaign_seed: int) -> str | None:
    """The drawn model of a canonical L under the drawing rule; None for every other evaluation."""
    from ..af2_models import CANDIDATE_HASH_MODEL_RULE, model_rule
    if model_rule(observation_profile) != CANDIDATE_HASH_MODEL_RULE or not candidate_id.startswith(L_PREFIX):
        return None
    match = re.fullmatch(re.escape(L_PREFIX) + r"(.+)_a[1-9][0-9]*", candidate_id)
    if match is None:
        raise ValueError("Canonical L candidate lacks its attempt-stable obligation id")
    return canonical_l_model(match.group(1), campaign_seed)


def prepare_af2_refilter_launch(
    *,
    output_dir: Path,
    parent_pdb: Path,
    target_chain: str,
    binder_chain: str,
    gpu_id: str,
    python: Path,
    community_root: Path,
    af2_data_dir: Path,
    trex_repo_root: Path,
    candidate_id: str,
    campaign_seed: int,
    config_delta: Mapping[str, object] | None,
    metric_reference_pdb: Path | None = None,
    evaluation_policy=None,
) -> WorkerLaunch:
    """Resolve one reproducible AF2-multimer refilter command."""

    from ..af2_protocol import selected_protocol, effective_refilter_protocol, selected_observation_profile
    profile = selected_protocol()
    observation_profile = selected_observation_profile()
    delta = config_delta or {}
    expected = effective_refilter_protocol(profile, delta)
    if observation_profile in CANONICAL_OBSERVATION_PROFILES:
        drawn = _canonical_model(observation_profile, candidate_id, campaign_seed)
        if drawn is not None and "af2_model" in delta:
            # The canonical L of a Proton paired arm runs its parent's L model (set by the controller).
            from ..af2_models import MULTIMER_MODELS
            if delta["af2_model"] not in MULTIMER_MODELS:
                raise ValueError("A canonical L model must be one of the five AF2-Multimer models")
            drawn = delta["af2_model"]
        if drawn is not None:
            from ..af2_protocol import refilter_protocol
            expected = refilter_protocol(profile, model_names=[drawn], num_recycles=expected["num_recycles"],
                                         use_initial_guess=expected["use_initial_guess"])
    model_names = ",".join(expected["model_names"])
    num_recycles = expected["num_recycles"]
    seed = (_canonical_seed(observation_profile, candidate_id, campaign_seed)
            if observation_profile in CANONICAL_OBSERVATION_PROFILES else _launch_seed(candidate_id, campaign_seed))
    # Extra seeds require an explicitly advisory refold, never seed shopping.
    if "advisory_evaluator_seed" in delta:
        seed = delta["advisory_evaluator_seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("Invalid advisory evaluator seed")
    argv = (
        str(python),
        "-m",
        "trex.af2_refilter_runner",
        "--protocol", profile,
        "--observation-profile", observation_profile,
        "--input-pdb",
        str(parent_pdb),
        "--out-dir",
        str(output_dir),
        "--community-root",
        str(community_root),
        "--af2-data-dir",
        str(af2_data_dir),
        "--target-chain",
        target_chain,
        "--binder-chain",
        binder_chain,
        "--model-names",
        model_names,
        "--num-recycles",
        str(num_recycles),
        "--use-initial-guess",
        str(int(expected["use_initial_guess"])),
        "--seed",
        str(seed),
        "--use-multimer",
    )
    if metric_reference_pdb is not None:
        argv += ("--metric-reference-pdb", str(metric_reference_pdb))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "af2_expected_protocol.json").write_text(json.dumps(expected, sort_keys=True))
    expected_input = {
        "input_sha256": hashlib.sha256(parent_pdb.read_bytes()).hexdigest() if parent_pdb.is_file() else None,
        "seed": seed, "target_chain": target_chain, "binder_chain": binder_chain}
    if observation_profile in CANONICAL_OBSERVATION_PROFILES:
        reference = metric_reference_pdb or parent_pdb
        expected_input.update(observation_profile=observation_profile,
            metric_reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest())
        from ..evaluation_policy import validate_worker_binding, is_default
        selected = evaluation_policy or validate_worker_binding(observation_profile, os.environ.get('TREX_TRANCHE_CONFIG'))
        if selected.observation_profile != observation_profile:
            raise ValueError('AF2 launch and strict policy use different metric profiles')
        if not is_default(selected):
            expected_input['evaluation_policy_sha256'] = selected.document()['sha256']
            policy_path = output_dir / 'af2_evaluation_policy.json'
            policy_path.write_text(json.dumps(selected.document(), sort_keys=True))
            argv += ('--evaluation-policy', str(policy_path.resolve()))
    (output_dir / "af2_expected_input.json").write_text(json.dumps(expected_input, sort_keys=True))
    environment = isolated_subprocess_environment(python.parent.parent)
    environment["PYTHONPATH"] = (
        f"{trex_repo_root}:" + environment.get("PYTHONPATH", "")
    )
    from ..native.gpu import physical_gpu
    environment["CUDA_VISIBLE_DEVICES"] = physical_gpu(gpu_id)
    environment.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    # Campaign-owned JAX executable cache. Every input still runs predict and
    # the canonical metric/provenance checks; no structure or score is reused.
    if cache_dir := os.environ.get("TREX_AF2_COMPILATION_CACHE_DIR"):
        cache = Path(cache_dir).expanduser().resolve()
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        environment["JAX_COMPILATION_CACHE_DIR"] = str(cache)
    return WorkerLaunch(
        argv=argv,
        output_dir=output_dir,
        environment=environment,
    )


__all__ = ["prepare_af2_refilter_launch", "canonical_l_seed", "canonical_seed_rule"]

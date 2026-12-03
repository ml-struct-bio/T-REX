"""Which AF2-Multimer model judges a design.

Under ``canonical_af2_structural_target_aligned`` T-REX draws one of the five AlphaFold-Multimer
v3 models for every strict judgement: a canonical L uses the draw of its attempt-stable id
``tranche_L_{obligation_id}`` (a retry keeps it), a Complexa launch the draw of its candidate id;
both use the frozen campaign seed. The canonical L of a Proton paired arm and the tau calibration
repeats use the model of their parent's canonical L, so a paired comparison holds the model fixed.
The draw is not a launch setting and is never offered to the LLMs (``redact_drawn_model``). Every
other evaluation (other profiles, observations, evaluator canaries, Proton PH-P1 controls) uses
``model_1_multimer_v3``.
"""
from __future__ import annotations

import hashlib
import json

from .campaign_profiles import STRUCTURAL_TARGET_PROFILE

MULTIMER_MODELS = tuple(f"model_{k}_multimer_v3" for k in range(1, 6))
DEFAULT_MODEL = MULTIMER_MODELS[0]
#: Model rule of a strict judgement under the structural target-aligned profile.
CANDIDATE_HASH_MODEL_RULE = "candidate_hash_af2_model_v1"
#: Model rule of every other evaluation.
MODEL_1_RULE = "model_1_multimer_v3"


def model_rule(observation_profile) -> str:
    return CANDIDATE_HASH_MODEL_RULE if observation_profile == STRUCTURAL_TARGET_PROFILE else MODEL_1_RULE


def drawn_model_index(stable_id: str, campaign_seed: int) -> int:
    """Uniform draw over the five models from the stable id and the frozen campaign seed."""
    if type(campaign_seed) is not int or campaign_seed < 0:
        raise ValueError("The AF2 model draw requires the frozen nonnegative campaign seed")
    material = f"{stable_id}|af2_model|s{campaign_seed}".encode()
    return int(hashlib.sha256(material).hexdigest(), 16) % len(MULTIMER_MODELS)


def drawn_model(stable_id: str, campaign_seed: int) -> str:
    return MULTIMER_MODELS[drawn_model_index(stable_id, campaign_seed)]


def evaluator_weight_models(observation_profile, model_names) -> list[str]:
    """Weights an evaluator identity binds: all five under the drawing profile, else the named ones."""
    return list(MULTIMER_MODELS) if model_rule(observation_profile) == CANDIDATE_HASH_MODEL_RULE else list(model_names)


def scope_protocol(protocol: dict, observation_profile) -> dict:
    """The protocol identity rows carry (scoring_protocol_sha256): under the drawing rule the model
    is replaced by the rule, so rows of all five models share one evaluation scope; the model
    itself is recorded separately (``af2_model_name``)."""
    if model_rule(observation_profile) != CANDIDATE_HASH_MODEL_RULE or not isinstance(protocol, dict):
        return protocol
    return {**protocol, "model_names": CANDIDATE_HASH_MODEL_RULE}


#: Fields naming a drawn model (result bins ``af2_model_*``, the frozen ``af2_model`` of an
#: evaluation): controller-only, removed from every view the LLMs read.
LLM_HIDDEN_PREFIX = "af2_model"
#: Complexa's AF2 reward model override; under the drawing rule it names the launch's draw.
REWARD_MODEL_OVERRIDE = "++generation.reward_model.reward_models.af2folding.model_nums="


def drawing_selected() -> bool:
    """Whether the selected observation profile draws the model (an unknown profile does not)."""
    from .af2_protocol import selected_observation_profile
    try:
        return model_rule(selected_observation_profile()) == CANDIDATE_HASH_MODEL_RULE
    except ValueError:
        return False


def launch_configuration_view(config):
    """A recorded launch configuration as the LLMs read it.

    Under the drawing rule the reward model override is a per-launch setting (like the run name
    and seed) and the progress protocol id is derived from it: both are removed, so a setup is one
    configuration whichever model its launches drew. Every other profile: unchanged.
    """
    if not isinstance(config, dict) or not drawing_selected():
        return config
    overrides = config.get("native_overrides")
    if not isinstance(overrides, list) or not any(
            isinstance(o, str) and o.startswith(REWARD_MODEL_OVERRIDE) for o in overrides):
        return config
    out = {k: v for k, v in config.items() if k != "progress_protocol_id"}
    out["native_overrides"] = [o for o in overrides if not (isinstance(o, str) and o.startswith(REWARD_MODEL_OVERRIDE))]
    return out


def redact_drawn_model(value):
    """A copy of an LLM-visible value without the drawn model (under the drawing rule).

    Keys starting with ``af2_model`` are dropped at any depth, and a recorded launch configuration
    (also one stored as a JSON string, ``effective_launch_config``) loses its reward model override.
    """
    if not drawing_selected():
        return value
    return _redact(value)


def _redact(value):
    if isinstance(value, dict):
        out = {k: _redact(v) for k, v in value.items()
               if not (isinstance(k, str) and k.startswith(LLM_HIDDEN_PREFIX))}
        return launch_configuration_view(out) if "native_overrides" in out else out
    if isinstance(value, list):
        return [_redact(v) for v in value]
    if isinstance(value, str) and REWARD_MODEL_OVERRIDE in value:
        try:
            parsed = json.loads(value)
        except ValueError:
            return value
        if isinstance(parsed, (dict, list)):
            return json.dumps(_redact(parsed), sort_keys=True)
    return value

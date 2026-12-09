"""Official native defaults and the campaign's initial defaults.

A native method's or original T-REX's recommended setup is never modified
arbitrarily. The *initial default* (what a launch uses when the Planner omits a
parameter) equals the official native value unless a recorded decision says
otherwise; the qualified search space must contain both. A budget-forced
narrowing is a recorded ``budget_decision`` with evidence, never a silent
qualification domain.

This table is the one place those values live. Every official value names its
pinned upstream source (file:line). ``initial`` differs from ``official`` only where
a row records a ``decision`` (PXDesign, the paper's App. I.4 MCTS recipe, original T-REX values).
The table is read by ``trex campaign method-receipt``/``trex prepare`` (containment)
and shown to the Planner/Supervisor next to each capability (what omitting a
parameter means). It never changes what an executor passes for an explicit value.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "trex.method-official-defaults.v1"

_CX = "Proteina-Complexa 5ae24b05 "
_GEN = _CX + "configs/pipeline/binder/binder_generate.yaml"
_COMPLEXA_COMMON = {
    "batch_size": {"official": 16, "source": _GEN + ":19"},
    "nsamples": {"official": 4, "source": _GEN + ":26"},
    "nsteps": {"official": 400, "source": _CX + "configs/pipeline/model_sampling.yaml:10"},
    "reward_i_pae_weight": {"official": -1.0, "source": _GEN + ":141"},
    # i_con is absent from binder_generate.yaml, so the AF2 reward model
    # weights it 0.0; it is a contact loss, and the reward is the weighted sum of losses.
    "reward_i_con_weight": {
        "official": 0.0, "source": _CX + "src/proteinfoundation/rewards/alphafold2_reward.py:122-124,323-325",
        "meaning": "i_con is ColabDesign's interface contact loss (lower = more contacts), passed raw in every "
                   "reward contract: the reward sums weight x loss, so a negative weight rewards more interface "
                   "contact and a positive weight fewer"},
    # The launch selects it, except under canonical_af2_structural, where T-REX sets
    # one drawn AF2-Multimer model per launch (trex.af2_models) and it is not a launch parameter.
    "reward_af2_model_nums": {
        "official": "0,1,2,3,4", "source": _CX + "src/proteinfoundation/rewards/alphafold2_reward.py:110",
        "initial": "0", "decision": "original_trex_initial_default",
        "initial_basis": "original T-REX canonical_af2_overrides (one AF2 model, as the canonical L gate)",
        "fixed_by_trex_under": "canonical_af2_structural",
        "effective_official": "0 (model_1_multimer_v3)",
        "effective_source": (_CX + "src/proteinfoundation/rewards/alphafold2_reward.py:279 (run() with "
                             "sample_models=False); community_models/colabdesign/af/model.py:49 (num_models=1); "
                             "af/design.py:73-77 (ns[:min(num_models, len)]); "
                             "src/proteinfoundation/utils/colabdesign_utils.py:124-129 (final evaluation models=[0])")},
}


def _complexa(**variant) -> dict:
    return {"native_revision": "Proteina-Complexa 5ae24b055d828918296f2aad63616b1f4cc0e491",
            "parameters": {**_COMPLEXA_COMMON, **variant}}


def _mpnn() -> dict:
    # SolubleMPNN is the same script and defaults with soluble_model_weights (--use_soluble_model).
    return {"native_revision": "ProteinMPNN 8907e6671bfbfc92303b5f79c4b5e6ce47cdef57",
            "parameters": {
                "num_seq_per_target": {"official": 1, "source": "ProteinMPNN protein_mpnn_run.py:444",
                                       "initial": 8, "decision": "original_trex_initial_default",
                                       "initial_basis": "original T-REX (trex_proteinmpnn/launch.py)"},
                "sampling_temp": {"official": 0.1, "source": "ProteinMPNN protein_mpnn_run.py:447"},
                "model_name": {"official": "v_48_020", "source": "ProteinMPNN protein_mpnn_run.py:426"},
                "backbone_noise": {"official": 0.0, "source": "ProteinMPNN protein_mpnn_run.py:443"}}}


DEFAULTS: dict[str, dict] = {
    "complexa_beam": _complexa(
        beam_width={"official": 4, "source": _GEN + ":61"},
        n_branch={"official": 4, "source": _GEN + ":60"}),
    "complexa_fk_steering": _complexa(
        beam_width={"official": 4, "source": _GEN + ":68"},
        n_branch={"official": 4, "source": _GEN + ":67"},
        temperature={"official": 0.1, "source": _GEN + ":69"}),
    "complexa_best_of_n": _complexa(replicas={"official": 2, "source": _GEN + ":57"}),
    "complexa_mcts": _complexa(
        n_simulations={"official": 20, "source": _GEN + ":73"},
        exploration_prob={"official": 0.5, "source": _GEN + ":74"},
        exploration_constant={"official": 1.0, "source": _GEN + ":75"},
        reward_plddt_weight={"official": 0.0, "source": _GEN + ":142"},
        refinement_algorithm={"official": "", "source": _GEN + ":82 (null)"},
        greedy_percentage={"official": 1, "source": _GEN + ":100"}),
    "bindcraft2": {
        "native_revision": "BindCraft2 d502f19a",
        "parameters": {
            "number_of_final_designs": {"official": 1, "source": "BindCraft2 d502f19a bindcraft/campaign.py:144"}}},
    "rfdiffusion3": {
        "native_revision": "Foundry 0932f1cb165ae7d413c11b1a7acc04ee31758817",
        "parameters": {
            "num_samples": {"official": 8, "source": "Foundry models/rfd3/configs/inference_engine/"
                                                     "rfdiffusion3.yaml:20-21 (diffusion_batch_size 8 x n_batches 1)"},
            "sampler_preset": {"official": "binder_recommended",
                               "source": "RFD3 binder recommendation (step_scale 3, gamma_0 0.2)"}}},
    "pxdesign": {
        "native_revision": "PXDesign f788441313c84c3074fe9596ac2433f96b15c763",
        "parameters": {
            "num_samples": {"official": 500, "source": "PXDesign pxdesign/runner/presets.py:21 (extended N_sample)",
                            "decision": "official_extended_preset"},
            "return_topk": {"official": 5, "source": "PXDesign pxdesign/runner/presets.py:23 (extended)"}}},
    "esmfold2_design": {
        "native_revision": "esm 43b4548b86762edfa747b07d5f440aad3c33acee",
        "parameters": {
            "num_designs": {"official": 1, "source": "esm binder design cookbook batch_size=1 "
                                                     "(esm 43b4548 cookbook/tutorials/binder_design.py:100)"}}},
    "proteinmpnn_redesign": _mpnn(),
    "solublempnn_redesign": _mpnn(),
}

# Complexa MCTS profile initial default = Proteina-Complexa paper App. I.4 (very hard
# targets): reward pLDDT - ipAE/31 (sign-correct only under the confidence_reward
# reward contract), MCTS K=100 / eps 0.5 / C 1 / Nsim 20 (K = rollout length = the
# official step_checkpoints spacing 100 of nsteps 400; eps/C/Nsim are the official values),
# then Generate&Hallucinate with 0.05 x binder-length mutations per iteration
# (greedy_percentage 5). The generic pinned config stays inside the search space.
PROFILE_INITIAL: dict[tuple[str, str], dict] = {
    ("complexa_mcts", "paper_app_i4_v1"): {
        "reward_plddt_weight": 1.0, "reward_i_pae_weight": -1.0,
        "refinement_algorithm": "sequence_hallucination", "greedy_percentage": 5,
    },
}
#: The Complexa reward contracts and the one default used by the campaign configuration
#: and by the backend when the environment states none. The pinned AF2 reward exposes
#: 1-pLDDT and 1-ipTM losses; confidence_reward negates those two semantic weights so +weight
#: raises confidence. ``legacy_raw_v1`` passes weights raw (to replay runs that stated it).
COMPLEXA_REWARD_CONTRACTS = ("legacy_raw_v1", "confidence_reward")
DEFAULT_COMPLEXA_REWARD_CONTRACT = "confidence_reward"
PROFILE_SOURCES = {
    "paper_app_i4_v1": {"decision": "paper_appendix_i4_initial_default", "requires_reward_contract": "confidence_reward",
                            "source": "Proteina-Complexa paper (papers/Proteina Complexa.pdf) Appendix I.4"},
}
# A recipe's refinement settings form one unit. The recipe's unit
# values fill every omitted member (a card stating only n_greedy_iters or
# enable_greedy_optimization still runs the recipe's greedy_percentage 5 and
# sequence_hallucination); an explicitly stated value always wins. The one exception is an
# explicit disable: no refinement values are inherited from the recipe.
REFINEMENT_KEYS = frozenset({"refinement_algorithm", "greedy_percentage", "n_greedy_iters",
                             "enable_greedy_optimization"})


def greedy_refinement_requested(delta: Mapping) -> bool:
    return (int(delta.get("n_greedy_iters", 0) or 0) > 0
            or bool(delta.get("enable_greedy_optimization", False))
            or "greedy_percentage" in delta)


def refinement_algorithm(delta: Mapping) -> str:
    """An omitted algorithm can be inferred from greedy settings; an explicit disable is binding."""
    greedy = greedy_refinement_requested(delta)
    if delta.get("refinement_algorithm") == "" and greedy:
        raise ValueError("refinement_algorithm is explicitly disabled but greedy refinement was requested")
    return delta.get("refinement_algorithm") or ("sequence_hallucination" if greedy else "")


def refinement_explicitly_disabled(delta: Mapping) -> bool:
    return delta.get("refinement_algorithm") == "" and not greedy_refinement_requested(delta)


def fill_initial(family: str, delta: Mapping, *, mcts_default: str | None = None) -> dict:
    """``delta`` with the profile initial defaults for omitted settings (explicit values win)."""
    defaults = initial_overrides(family, mcts_default=mcts_default)
    if refinement_explicitly_disabled(delta):
        defaults = {k: v for k, v in defaults.items() if k not in REFINEMENT_KEYS}
    return {**defaults, **dict(delta)}


def omitted_refinement_value(family: str, name: str, delta: Mapping, row: Mapping):
    """What an omitted tabled parameter runs with (the validator's model of :func:`fill_initial`):
    its recorded initial default, except a recipe refinement-unit member of an explicitly
    disabled unit, which inherits the pinned native (official) value."""
    if name in REFINEMENT_KEYS and name in initial_overrides(family) and refinement_explicitly_disabled(delta):
        return row["official"]
    return row["initial"]


# Not LLM-selectable count parameters: the exact binder length is required by design.
REQUIRED_ALLOWED = frozenset({"binder_length"})


def mcts_profile() -> str:
    """Execution setting execution.complexa_mcts_initial_default (env TREX_COMPLEXA_MCTS_DEFAULT)."""
    import os
    value = os.environ.get("TREX_COMPLEXA_MCTS_DEFAULT", "native_generic") or "native_generic"
    if value not in {"native_generic", *PROFILE_SOURCES}:
        raise ValueError(f"Unknown Complexa MCTS initial default {value!r}")
    return value


def initial_overrides(family: str, *, mcts_default: str | None = None) -> dict:
    """Profile initial values that differ from the native config (applied only when omitted)."""
    if family != "complexa_mcts":
        return {}
    profile = mcts_default if mcts_default is not None else mcts_profile()
    return dict(PROFILE_INITIAL.get((family, profile), {}))


def _fixed_by_trex(row, observation_profile) -> bool:
    """Whether T-REX sets this native setting under the campaign's observation profile
    (``observation_profile``, else the selected one)."""
    under = row.get("fixed_by_trex_under")
    if under is None:
        return False
    if observation_profile is None:
        from ..af2_protocol import selected_observation_profile
        try:
            observation_profile = selected_observation_profile()
        except ValueError:
            return False
    return observation_profile == under


def parameters(family: str, *, mcts_default: str | None = None, observation_profile: str | None = None) -> dict:
    """{param: {official, initial, source, decision?, ...}} for one family (empty if untabled)."""
    entry = DEFAULTS.get(family)
    if entry is None:
        return {}
    out = {}
    profile_initial = initial_overrides(family, mcts_default=mcts_default)
    profile = mcts_default if mcts_default is not None else (mcts_profile() if family == "complexa_mcts" else None)
    for name, row in entry["parameters"].items():
        if _fixed_by_trex(row, observation_profile):
            continue  # set by T-REX under this profile (fixed_by_trex), not a launch parameter
        row = dict(row)
        row.setdefault("initial", row["official"])
        if name in profile_initial:
            row.update(initial=profile_initial[name], decision=PROFILE_SOURCES[profile]["decision"],
                       initial_basis=PROFILE_SOURCES[profile]["source"])
        out[name] = row
    return out


def fixed_by_trex(family: str, *, observation_profile: str | None = None) -> dict:
    """Native settings T-REX sets itself under the profile ({name: row}); never launch parameters there."""
    entry = DEFAULTS.get(family) or {}
    return {name: dict(row) for name, row in entry.get("parameters", {}).items()
            if _fixed_by_trex(row, observation_profile)}


def view(family: str, *, mcts_default: str | None = None, observation_profile: str | None = None) -> dict | None:
    """Prompt form: what omitting each parameter means (value used, official value, source)."""
    rows = parameters(family, mcts_default=mcts_default, observation_profile=observation_profile)
    if not rows:
        return None
    # A tabled meaning is shown too (reward_i_con_weight, max_trajectories).
    return {name: {key: row[key] for key in ("initial", "official", "source", "decision", "meaning") if key in row}
            for name, row in rows.items()}


def _admits(rule: Mapping, value: Any) -> bool:
    if "enum" in rule:
        from .capability import _allowed_category
        return _allowed_category(value, rule["enum"])
    if isinstance(value, bool) or type(value) not in (int, float) or not math.isfinite(value):
        return False
    if rule.get("type") == "integer" and type(value) is not int and float(value) != int(value):
        return False
    low = rule.get("minimum", -math.inf)
    if value < low or value > rule.get("maximum", math.inf):
        return False
    return not ("exclusiveMinimum" in rule and value <= rule["exclusiveMinimum"])


def budget_decision_problems(decisions: Any) -> tuple[dict, list]:
    """Recorded budget decisions {parameter: decision}; evidence must exist with its SHA256."""
    from ..af2_observation import file_sha256
    problems, out = [], {}
    if decisions in (None, []):
        return out, problems
    if not isinstance(decisions, list):
        return out, ["budget_decisions must be a list"]
    for item in decisions:
        if not isinstance(item, Mapping) or not isinstance(item.get("parameter"), str):
            problems.append("budget decision needs a parameter")
            continue
        evidence = item.get("evidence") or []
        if not (item.get("decision_id") and item.get("decided_by") and str(item.get("rationale", "")).strip()
                and evidence):
            problems.append(f"budget decision for {item['parameter']} needs decision_id, decided_by, "
                            "rationale and evidence")
            continue
        for ref in evidence:
            try:
                if file_sha256(Path(ref["path"])) != ref["sha256"]:
                    raise ValueError("changed")
            except (OSError, KeyError, TypeError, ValueError):
                problems.append(f"budget decision evidence for {item['parameter']} is missing or changed")
                break
        else:
            out[item["parameter"]] = dict(item)
    return out, problems


def containment_problems(family: str, native_parameters: Mapping, *, budget_decisions: Any = None,
                         qualified_length=None, initial_length=None, mcts_default: str | None = None,
                         observation_profile: str | None = None) -> list[str]:
    """Check of a qualified domain: it must contain the initial and official defaults.

    ``native_parameters`` is the receipt's qualified parameter domain. A tabled parameter
    absent from it is not LLM-selectable, so it runs at its initial value; that is only
    admissible when initial == official. A ``required`` rule on any setting except the exact
    ``binder_length`` removes its default (counts and settings must stay optional, tabled or
    not). ``qualified_length``/``initial_length`` (lo, hi) check the
    initial length range. Any narrowing needs a recorded, evidence-backed budget decision.
    """
    decisions, problems = budget_decision_problems(budget_decisions)
    domain = native_parameters if isinstance(native_parameters, Mapping) else {}
    tabled = parameters(family, mcts_default=mcts_default, observation_profile=observation_profile)
    # A `required` rule removes the omitted-parameter default of any setting, tabled or not
    # (an untabled setting's default is its pinned native one); only the exact length is required.
    for name, rule in domain.items():
        if (isinstance(rule, Mapping) and rule.get("required") is True and name not in REQUIRED_ALLOWED
                and name not in decisions):
            default = repr(tabled[name]["initial"]) if name in tabled else "(pinned native default)"
            problems.append(f"{family}.{name} is required, which removes its initial default "
                            f"{default}; counts and settings must stay optional")
    # A setting T-REX sets under the profile (fixed_by_trex) may stay in the method's qualified
    # domain: the campaign's capabilities leave it out, and the launch refuses it.
    for name, row in tabled.items():
        if name in decisions:
            continue
        rule = domain.get(name)
        values = {"initial": row["initial"], "official": row["official"]}
        if rule is None:
            if row["initial"] != row["official"]:
                problems.append(f"{row.get('decision', 'original_trex_initial_default')}: {family}.{name} official {row['official']!r} "
                                f"is outside the search space (parameter not in the qualified domain)")
            continue
        if not isinstance(rule, Mapping):
            problems.append(f"{family}.{name}: invalid domain rule")
            continue
        for label, value in values.items():
            if not _admits(rule, value):
                problems.append(f"{family}.{name} {label} default {value!r} ({row['source']}) is outside "
                                f"the qualified domain {dict(rule)}; narrowing needs a recorded budget_decision")
    if initial_length is not None and "binder_length" not in decisions:
        lo, hi = initial_length
        if qualified_length is not None and not (qualified_length[0] <= lo and hi <= qualified_length[1]):
            problems.append(f"{family} qualified length domain {list(qualified_length)} does not contain the "
                            f"initial length range [{lo}, {hi}]; narrowing needs a recorded budget_decision")
    return problems


__all__ = ["DEFAULTS", "PROFILE_INITIAL", "PROFILE_SOURCES", "REFINEMENT_KEYS", "SCHEMA", "budget_decision_problems",
           "containment_problems", "fill_initial", "fixed_by_trex", "initial_overrides", "mcts_profile", "omitted_refinement_value",
           "parameters", "refinement_explicitly_disabled", "view"]

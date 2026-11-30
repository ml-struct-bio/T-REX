"""Load and validate the single-file T-REX campaign input contract."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from ..capability_registry import default_registry
from ..document_formats import document_schema
from ..targets import resolve_target
from ..validation import DEFAULT_FAMILIES
from .models import (
    CAMPAIGN_SCHEMA,
    BackendPaths,
    CampaignConfig,
    LLMConfig,
    MemoryConfig,
    PolicyConfig,
    ResolvedCampaign,
    RunConfig,
    TargetInput,
)
from .runtime.paths import (
    BACKEND_PATH_ENVIRONMENT_VARIABLES,
    EXECUTABLE_BACKEND_PATH_FIELDS,
)


class ConfigError(ValueError):
    """A campaign file is invalid or cannot be resolved."""


class CampaignPreflightError(ConfigError):
    """Deterministic startup failure; retrying the same input cannot fix it."""


from ..configuration_yaml import (
    UniqueKeyLoader as _UniqueKeyLoader,
)


_TOP_LEVEL_KEYS = {
    "schema",
    "name",
    "target",
    "run",
    "llm",
    "policy",
    "memory",
    "execution",
    "backends",
    "variant",
}
_TARGET_KEYS = {"name", "asset_root", "constraint", "pdb", "residue_map", "scope", "msa", "ph", "mouse", "geometry"}
_RUN_KEYS = {
    "archive_root",
    "max_wall_hours",
    "seed",
    "worker_gpus",
    "llm_gpu",
    "charged_worker_gpus",
    "enabled_families",
}
_LLM_KEYS = {"base_url", "server", "model", "profile", "binary", "timeout_s", "max_tokens",
             "max_retries", "enable_thinking", "effort", "capture_thinking", "max_cost_usd"}
_MEMORY_KEYS = {"cross_campaign_path", "target_context_path"}
_POLICY_KEYS = {
    "mode", "task_control_path",
    "critic",
    "evidence_skip",
    "exemplars",
    "foldseek_su_tm_score",
    "foldseek_collapse_tm_score",
    "selector_mode_window_k",
}
_BACKEND_KEYS = set(BackendPaths.__dataclass_fields__)


def _absolute_path(path: Path, *, dereference: bool = True) -> Path:
    """Make a path absolute while preserving virtualenv executable symlinks."""

    expanded = path.expanduser()
    if not expanded.is_absolute():
        expanded = Path(os.path.abspath(expanded))
    return expanded.resolve() if dereference else expanded


def _object(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{location} must be a mapping")
    return value


def _reject_unknown(data: Mapping[str, Any], allowed: set[str], location: str) -> None:
    unknown = sorted(str(key) for key in data if key not in allowed)
    if unknown:
        raise ConfigError(
            f"{location} contains unknown key(s): {', '.join(unknown)}; "
            f"allowed: {', '.join(sorted(allowed))}"
        )


def _required_text(data: Mapping[str, Any], key: str, location: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{location}.{key} must be a non-empty string")
    return value.strip()


def _text(data: Mapping[str, Any], key: str, default: str, location: str) -> str:
    value = data.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{location}.{key} must be a non-empty string")
    return value.strip()


def _boolean(data: Mapping[str, Any], key: str, default: bool, location: str) -> bool:
    value = data.get(key, default)
    if type(value) is not bool:
        raise ConfigError(f"{location}.{key} must be true or false")
    return value


def _integer(data: Mapping[str, Any], key: str, default: int, location: str) -> int:
    value = data.get(key, default)
    if type(value) is not int:
        raise ConfigError(f"{location}.{key} must be an integer")
    return value


def _number(data: Mapping[str, Any], key: str, default: float, location: str) -> float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{location}.{key} must be a number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ConfigError(f"{location}.{key} must be finite") from exc
    if not math.isfinite(number):
        raise ConfigError(f"{location}.{key} must be finite")
    return number


def _path_value(
    data: Mapping[str, Any],
    key: str,
    base_dir: Path,
    location: str,
    *,
    required: bool = False,
    dereference: bool = True,
) -> Path | None:
    value = data.get(key)
    if value is None:
        if required:
            raise ConfigError(f"{location}.{key} is required")
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{location}.{key} must be a path string")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return _absolute_path(path, dereference=dereference)


def _string_tuple(
    data: Mapping[str, Any],
    key: str,
    default: Iterable[str],
    location: str,
) -> tuple[str, ...]:
    value = data.get(key, list(default))
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{location}.{key} must be a non-empty list")
    items: list[str] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (str, int)):
            raise ConfigError(f"{location}.{key}[{index}] must be a string or integer")
        text = str(item).strip()
        if not text:
            raise ConfigError(f"{location}.{key}[{index}] must not be empty")
        if "," in text or "\n" in text or "\r" in text:
            raise ConfigError(f"{location}.{key}[{index}] must be one unambiguous item")
        items.append(text)
    if len(items) != len(set(items)):
        raise ConfigError(f"{location}.{key} must not contain duplicates")
    return tuple(items)


def _llm_gpu(run_data: Mapping[str, Any]) -> str | None:
    """Explicit decision-LLM GPU: an index, or null for a CPU transport."""
    if "llm_gpu" not in run_data or run_data["llm_gpu"] is None:
        return None
    value = run_data["llm_gpu"]
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip().isdecimal():
        raise ConfigError("run.llm_gpu must be a logical GPU index or null")
    return str(int(str(value).strip()))


def _policy_critic(policy_data: Mapping[str, Any]) -> bool:
    """policy.critic: accepted only as false/0 or omitted; campaigns have no Critic role."""
    value = policy_data.get("critic")
    if type(value) is int and value in (0, 1):
        # Omitted, false or 0 are accepted for compatibility.
        policy_data = {**policy_data, "critic": bool(value)}
    critic = _boolean(policy_data, "critic", False, "policy")
    if critic:
        raise ConfigError("The campaign Critic is not supported; set policy.critic=false or omit it")
    return critic


def _parse_llm(llm_data: Mapping[str, Any], *, base_dir: Path, run: RunConfig) -> LLMConfig:
    """Resolve the explicit LLM transport, profile and decoding contract."""
    from ..llm.profiles import resolve_llm
    from ..llm.claude_cli_client import EFFORT_LEVELS, thinking_is_mandatory
    profile = llm_data.get("profile")
    if profile is not None and (not isinstance(profile, str) or not profile.strip()):
        raise ConfigError("llm.profile must be a profile name or null")
    model = llm_data.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ConfigError("llm.model must be a non-empty string")
    explicit: dict[str, Any] = {}
    for key, reader, default in (("timeout_s", _number, 0.0), ("max_tokens", _integer, 0),
                                 ("max_retries", _integer, 0),
                                 ("enable_thinking", _boolean, False),
                                 ("capture_thinking", _boolean, False)):
        if key in llm_data:
            explicit[key] = reader(llm_data, key, default, "llm")
    if "effort" in llm_data:
        effort = llm_data["effort"]
        if effort is not None and (not isinstance(effort, str) or not effort.strip()):
            raise ConfigError("llm.effort must be a non-empty string or null")
        explicit["effort"] = effort.strip() if isinstance(effort, str) else None
    try:
        resolved = resolve_llm(model=model.strip() if model else None,
                               profile=profile.strip() if profile else None,
                               explicit=explicit, campaign=True)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    provider = resolved.provider
    base_url = llm_data.get("base_url", "")
    if base_url not in ("", None):
        base_url = _text(llm_data, "base_url", "", "llm")
    else:
        base_url = ""
    effort = resolved.effort
    if provider == "vllm":
        if explicit.get("effort") is not None:
            raise ConfigError("Qwen uses enable_thinking; set effort to null or omit it")
        effort = None
    max_cost_usd = llm_data.get("max_cost_usd")
    if max_cost_usd is not None:
        from ..execution.provider_budget import ProviderBudget
        if not ProviderBudget._valid_cost(max_cost_usd, positive=True):
            raise ConfigError("llm.max_cost_usd must be finite and positive")
        if provider != "claude_cli":
            raise ConfigError("llm.max_cost_usd currently requires Claude CLI accounting")
    llm = LLMConfig(
        base_url=base_url,
        binary=_text(llm_data, "binary", "claude", "llm"),
        timeout_s=resolved.timeout_s,
        max_tokens=resolved.max_tokens,
        max_retries=resolved.max_retries,
        enable_thinking=resolved.enable_thinking,
        effort=effort,
        capture_thinking=resolved.capture_thinking,
        max_cost_usd=max_cost_usd,
        model=resolved.model,
        profile=resolved.profile,
        planner_temperature=resolved.planner_temperature,
        supervisor_temperature=resolved.supervisor_temperature,
    )
    from ..llm.local_server import validate_server_config
    try:
        server = validate_server_config(llm_data.get("server", {}), base_dir=base_dir,
                                        worker_gpus=run.worker_gpus)
        if server and provider != "vllm":
            raise ValueError("llm.server is only used by local Qwen")
        if server and run.llm_gpu_declared and run.llm_gpu != server["gpu"]:
            raise ValueError("run.llm_gpu must equal llm.server.gpu")
        llm = replace(llm, server=server)
        if provider == "vllm":
            # Owned/qualified local Qwen transport: loopback endpoint only.
            from ..llm.registry import validate_local_qwen_endpoint
            validate_local_qwen_endpoint(llm.base_url)
        elif llm.base_url:
            # SDK providers use their own endpoints; a base_url passed to an SDK
            # constructor would misroute or fail the call.
            raise ValueError("base_url is only used by OpenAI-compatible endpoints")
    except (ValueError, TypeError) as exc:
        raise ConfigError(str(exc)) from exc
    if run.llm_gpu_declared:
        if provider == "claude_cli" and run.llm_gpu is not None:
            raise ConfigError("Claude Code CLI uses no local GPU; set run.llm_gpu: null")
        if provider == "vllm" and (run.llm_gpu is None or not server):
            raise ConfigError("Local Qwen requires llm.server and run.llm_gpu equal to its GPU")
    if llm.timeout_s <= 0 or llm.max_tokens < 1 or not 0 <= llm.max_retries <= 3:
        raise ConfigError("llm requires positive timeout_s/max_tokens and max_retries in [0,3]")
    if llm.effort is not None and llm.effort not in EFFORT_LEVELS:
        raise ConfigError(f"llm.effort must be one of {EFFORT_LEVELS}")
    if (llm.effort or llm.capture_thinking) and not (llm.enable_thinking or thinking_is_mandatory(llm.model)):
        raise ConfigError("llm.effort/capture_thinking require enable_thinking")
    return llm


def _load_yaml(path: Path, source_content: bytes | None = None) -> Mapping[str, Any]:
    if source_content is None:
        try:
            source_content = path.read_bytes()
        except OSError as exc:
            raise ConfigError(f"cannot read campaign config {path}: {exc}") from exc
    try:
        payload = yaml.load(source_content, Loader=_UniqueKeyLoader) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    return _object(payload, "campaign config")


def parse_campaign(
    path: Path | str,
    *,
    _source_content: bytes | None = None,
) -> CampaignConfig:
    """Parse one YAML file into a strictly validated typed input model."""

    source = Path(path).expanduser().resolve()
    payload = _load_yaml(source, _source_content)
    _reject_unknown(payload, _TOP_LEVEL_KEYS, "campaign config")
    try:
        schema = document_schema(payload)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    if schema != CAMPAIGN_SCHEMA:
        raise ConfigError(
            f"campaign config.schema must identify {CAMPAIGN_SCHEMA!r}, "
            f"got {schema!r}"
        )
    name = _text(payload, "name", source.stem, "campaign config")
    base_dir = source.parent
    from .execution_policy import ExecutionConfig
    try:
        execution = ExecutionConfig.parse(payload.get("execution", {}))
    except (ValueError, TypeError) as exc:
        raise ConfigError(str(exc)) from exc
    if execution.tranche_config_path is not None:
        execution = replace(execution, tranche_config_path=str(
            (base_dir / Path(execution.tranche_config_path).expanduser()).resolve()))

    target_data = _object(payload.get("target"), "target")
    _reject_unknown(target_data, _TARGET_KEYS, "target")
    from .target_assets import parse_msa, parse_ph, parse_mouse, parse_geometry
    try:
        target_msa = parse_msa(target_data.get('msa'), base_dir)
        target_ph = parse_ph(target_data.get('ph'))
        target_mouse = parse_mouse(target_data.get('mouse'), base_dir)
        target_geometry = parse_geometry(target_data.get('geometry'), base_dir)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    target = TargetInput(
        name=_required_text(target_data, "name", "target"),
        asset_root=_path_value(target_data, "asset_root", base_dir, "target"),
        constraint=_path_value(target_data, "constraint", base_dir, "target"),
        pdb=_path_value(target_data, "pdb", base_dir, "target"),
        residue_map=_path_value(target_data, "residue_map", base_dir, "target"),
        scope=(_required_text(target_data, "scope", "target") if "scope" in target_data else None),
        msa=target_msa,
        ph=target_ph,
        mouse=target_mouse,
        geometry=target_geometry,
    )

    run_data = _object(payload.get("run"), "run")
    _reject_unknown(run_data, _RUN_KEYS, "run")
    max_wall_hours = _number(
        run_data, "max_wall_hours", RunConfig.max_wall_hours, "run"
    )
    seed = _integer(run_data, "seed", 0, "run")
    if "worker_gpus" not in run_data:
        raise ConfigError("Campaign runs must declare run.worker_gpus explicitly")
    if "llm_gpu" not in run_data:
        raise ConfigError("Campaign runs must declare run.llm_gpu explicitly "
                          "(null for Claude Code CLI; the Qwen server GPU otherwise)")
    if "max_wall_hours" not in run_data:
        raise ConfigError("Campaign runs must declare run.max_wall_hours explicitly")
    worker_gpus = _string_tuple(run_data, "worker_gpus", RunConfig.worker_gpus, "run")
    llm_gpu = _llm_gpu(run_data)
    if llm_gpu is not None and llm_gpu in {str(int(w)) for w in worker_gpus if str(w).isdecimal()}:
        raise ConfigError("run.llm_gpu must not be a worker GPU")
    charged_worker_gpus = run_data.get("charged_worker_gpus")
    if charged_worker_gpus is not None:
        # worker_gpus already excludes the separate serving GPU. Never reduce
        # the scientific denominator by excluding that GPU a second time.
        if llm_gpu is None:
            raise ConfigError("run.charged_worker_gpus is only for a run that reserves run.llm_gpu for a "
                              "served model; otherwise every allocated GPU is charged")
        if (isinstance(charged_worker_gpus, bool) or not isinstance(charged_worker_gpus, int)
                or charged_worker_gpus != len(worker_gpus)):
            raise ConfigError("run.charged_worker_gpus must equal len(run.worker_gpus)")
    if execution.campaign_goal_profile == "structural_campaign":
        from ..campaign_profiles import SIMPLE_CONTROLLER_FAMILIES
        default_families = SIMPLE_CONTROLLER_FAMILIES
    else:
        default_families = DEFAULT_FAMILIES
    enabled_families = _string_tuple(
        run_data, "enabled_families", default_families, "run"
    )
    if max_wall_hours <= 0:
        raise ConfigError("run.max_wall_hours must be greater than zero")
    if seed < 0:
        raise ConfigError("run.seed must be non-negative")
    run = RunConfig(
        archive_root=_path_value(
            run_data, "archive_root", base_dir, "run", required=True
        ),  # type: ignore[arg-type]
        max_wall_hours=max_wall_hours,
        seed=seed,
        worker_gpus=worker_gpus,
        enabled_families=enabled_families,
        llm_gpu=llm_gpu,
        llm_gpu_declared="llm_gpu" in run_data,
        charged_worker_gpus=charged_worker_gpus,
    )

    llm_data = _object(payload.get("llm", {}), "llm")
    _reject_unknown(llm_data, _LLM_KEYS, "llm")
    llm = _parse_llm(llm_data, base_dir=base_dir, run=run)

    policy_data = _object(payload.get("policy", {}), "policy")
    _reject_unknown(policy_data, _POLICY_KEYS, "policy")
    # A profile that declares Foldseek thresholds fixes both here: omitted keys take the profile's
    # value and a disagreeing file is refused at load, matching the runtime clustering guard
    # (trex.tick.evidence_clustering). Profiles that declare none (e.g. ``legacy``) keep the defaults.
    from ..diversity_profile import PROFILE_THRESHOLDS
    _profile = getattr(execution, "structural_diversity_profile", "legacy")
    _declared = PROFILE_THRESHOLDS.get(_profile, {})
    su_tm = _number(policy_data, "foldseek_su_tm_score", _declared.get("su", 0.60), "policy")
    collapse_tm = _number(policy_data, "foldseek_collapse_tm_score", _declared.get("collapse", 0.60), "policy")
    if not 0 < su_tm <= 1:
        raise ConfigError("policy.foldseek_su_tm_score must be in (0, 1]")
    if not 0 < collapse_tm <= 1:
        raise ConfigError("policy.foldseek_collapse_tm_score must be in (0, 1]")
    if _declared and (su_tm, collapse_tm) != (_declared["su"], _declared["collapse"]):
        raise ConfigError(f"execution.structural_diversity_profile {_profile} requires policy.foldseek_su_tm_score "
                          f"{PROFILE_THRESHOLDS[_profile]['su']} and foldseek_collapse_tm_score "
                          f"{PROFILE_THRESHOLDS[_profile]['collapse']}")
    mode_window = _integer(
        policy_data, "selector_mode_window_k",
        PolicyConfig.selector_mode_window_k, "policy"
    )
    if mode_window < 1:
        raise ConfigError("policy.selector_mode_window_k must be at least 1")
    critic = _policy_critic(policy_data)
    policy = PolicyConfig(
        mode=_text(policy_data, "mode", "legacy_su", "policy"),
        task_control_path=_path_value(policy_data, "task_control_path", base_dir, "policy"),
        critic=critic,
        evidence_skip=_boolean(policy_data, "evidence_skip", False, "policy"),
        exemplars=_boolean(policy_data, "exemplars", True, "policy"),
        foldseek_su_tm_score=su_tm,
        foldseek_collapse_tm_score=collapse_tm,
        selector_mode_window_k=mode_window,
    )

    memory_data = _object(payload.get("memory", {}), "memory")
    if policy.mode not in {"legacy_su", "task_portfolio"}:
        raise ConfigError("policy.mode must be legacy_su or task_portfolio")
    if (policy.mode == "task_portfolio") != (policy.task_control_path is not None):
        raise ConfigError("task_portfolio requires task_control_path; legacy_su must not supply it")
    if policy.task_control_path is not None:
        from ..tasks.control import load_control
        try:
            control = load_control(policy.task_control_path)
            policy = replace(policy, task_control_sha256=control.sha256)
        except (OSError, ValueError) as exc:
            raise ConfigError(str(exc)) from exc
    _reject_unknown(memory_data, _MEMORY_KEYS, "memory")
    memory = MemoryConfig(
        cross_campaign_path=_path_value(
            memory_data, "cross_campaign_path", base_dir, "memory"
        ),
        target_context_path=_path_value(memory_data, "target_context_path", base_dir, "memory")
    )

    backend_data = _object(payload.get("backends", {}), "backends")
    _reject_unknown(backend_data, _BACKEND_KEYS, "backends")
    backends = BackendPaths(
        **{
            key: _path_value(
                backend_data,
                key,
                base_dir,
                "backends",
                dereference=key not in EXECUTABLE_BACKEND_PATH_FIELDS,
            )
            for key in sorted(_BACKEND_KEYS)
        }
    )
    # The SU-only / target-goals switch; prepare materializes the selected variant.
    from .variants import parse as parse_variant
    try:
        variant = parse_variant(payload.get("variant"))
    except ValueError as exc:
        raise ConfigError(f"campaign config.variant: {exc}") from None
    return CampaignConfig(
        execution=execution,
        variant=variant,
        name=name,
        target=target,
        run=run,
        llm=llm,
        policy=policy,
        memory=memory,
        backends=backends,
    )


def _resolve_backend_environment(
    config: CampaignConfig,
) -> tuple[CampaignConfig, tuple[str, ...]]:
    """Materialize explicit, inherited, and derived backend execution paths."""

    supplied = vars(config.backends)
    notes: list[str] = []

    def choose(
        field_name: str,
        default: Path | None = None,
    ) -> Path | None:
        explicit = supplied[field_name]
        if explicit is not None:
            return explicit
        environment_name = BACKEND_PATH_ENVIRONMENT_VARIABLES[field_name]
        raw = os.environ.get(environment_name, "").strip()
        dereference = field_name not in EXECUTABLE_BACKEND_PATH_FIELDS
        if raw:
            notes.append(f"backends.{field_name} inherited from {environment_name}")
            return _absolute_path(Path(raw), dereference=dereference)
        if default is None:
            return None
        return _absolute_path(default, dereference=dereference)

    package_root = Path(__file__).resolve().parents[2]
    repo_root = choose("repo_root", package_root)
    assert repo_root is not None
    external_root = choose("external_root", repo_root / "external")
    assert external_root is not None
    complexa_repo = choose(
        "complexa_repo", repo_root / "external" / "Proteina-Complexa"
    )
    assert complexa_repo is not None
    legacy_complexa_repo = choose("legacy_complexa_repo", complexa_repo)
    foldseek = shutil.which("foldseek")
    mmseqs = shutil.which("mmseqs")
    values = {
        "repo_root": repo_root,
        "external_root": external_root,
        "complexa_repo": complexa_repo,
        "legacy_complexa_repo": legacy_complexa_repo,
        "complexa_python": choose(
            "complexa_python", complexa_repo / ".venv" / "bin" / "python"
        ),
        "foldseek_binary": choose(
            "foldseek_binary", Path(foldseek) if foldseek else None
        ),
        "mmseqs_binary": choose("mmseqs_binary", Path(mmseqs) if mmseqs else None),
    }
    # The local Qwen model identity comes only from llm.server.
    if supplied["qwen_model_path"] is not None or supplied["qwen_model_manifest"] is not None:
        raise ConfigError("backends.qwen_model_path/qwen_model_manifest are not supported; declare the local Qwen model under llm.server")
    if config.target.asset_root is None:
        raw_asset_root = os.environ.get("TREX_TARGET_ASSET_ROOT", "").strip()
        if raw_asset_root:
            target = replace(
                config.target,
                asset_root=Path(raw_asset_root).expanduser().resolve(),
            )
            config = replace(config, target=target)
            notes.append("target.asset_root inherited from TREX_TARGET_ASSET_ROOT")
    return replace(config, backends=BackendPaths(**values)), tuple(notes)


def _effective_families(
    requested: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    registry = default_registry()
    unknown = [family for family in requested if registry.get(family) is None]
    if unknown:
        raise ConfigError(
            f"run.enabled_families contains unknown family(s): {', '.join(unknown)}"
        )
    effective = list(requested)
    diagnostic = [
        family
        for family in requested
        if registry.get(family) is not None
        and registry.get(family).outputs_diagnostic_only  # type: ignore[union-attr]
        and registry.get(family).role != "refilter"  # type: ignore[union-attr]
    ]
    notes: list[str] = []
    if diagnostic and "structure_refilter" not in effective:
        effective.append("structure_refilter")
        notes.append(
            "auto-enabled structure_refilter because diagnostic-only families "
            f"need canonical AF2 scoring: {', '.join(diagnostic)}"
        )
    return tuple(effective), tuple(notes)


def load_campaign(path: Path | str) -> ResolvedCampaign:
    """Load, validate, and resolve a campaign file to concrete execution input."""

    source = Path(path).expanduser().resolve()
    try:
        source_content = source.read_bytes()
    except OSError as exc:
        raise ConfigError(f"cannot read campaign config {source}: {exc}") from exc
    parsed = parse_campaign(source, _source_content=source_content)
    config, environment_notes = _resolve_backend_environment(parsed)
    try:
        target = resolve_target(
            config.target.name,
            repo_root=config.backends.repo_root,
            asset_root=config.target.asset_root,
            target_config=config.target.constraint,
            target_pdb=config.target.pdb,
        )
        from ..target_context import environment_for_context
        environment_for_context(config.memory.target_context_path, target)
        requested = config.run.enabled_families
        if config.execution.require_esmfold2 and "esmfold2_full" not in requested:
            requested = (*requested, "esmfold2_full")
        effective, notes = _effective_families(requested)
        registry = default_registry()
        unknown_timeouts = sorted(family for family in config.execution.worker_timeout_s
                                  if registry.get(family) is None)
        if unknown_timeouts:
            raise ConfigError("execution.worker_timeout_s contains unknown family(s): "
                              + ", ".join(unknown_timeouts))
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return ResolvedCampaign(
        config=config,
        target=target,
        source_path=source,
        source_content=source_content,
        source_sha256=hashlib.sha256(source_content).hexdigest(),
        effective_families=effective,
        resolution_notes=environment_notes + notes,
    )

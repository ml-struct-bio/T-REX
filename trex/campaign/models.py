"""Typed campaign input and resolved execution models.

These dataclasses deliberately contain no parsing or terminal-rendering code.
They are the stable hand-off between the user input layer and the existing
scientific controller.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..targets import ResolvedTarget
from ..validation import DEFAULT_FAMILIES
from .environment import inspectable_environment
from .execution_policy import ExecutionConfig
from .runtime.paths import (
    BACKEND_PATH_ENVIRONMENT_VARIABLES,
    RuntimePaths,
)


CAMPAIGN_SCHEMA = "trex.campaign"
RESOLVED_SCHEMA = "trex.resolved-campaign"


@dataclass(frozen=True)
class TargetInput:
    """Target name plus either registered assets or explicit custom files."""

    name: str
    asset_root: Path | None = None
    constraint: Path | None = None
    pdb: Path | None = None
    residue_map: Path | None = None
    scope: str | None = None
    msa: dict[str, dict[str, Path | str]] = field(default_factory=dict)
    mouse: dict = field(default_factory=dict)
    geometry: dict = field(default_factory=dict)
    ph: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    """Cumulative controller time limit and execution settings.

    Campaign profiles declare ``worker_gpus`` and ``llm_gpu`` explicitly and
    use the campaign hours as the scheduler allocation. Explicit values in an
    existing campaign file are preserved on resume.
    """

    archive_root: Path
    max_wall_hours: float = 48.0
    seed: int = 0
    worker_gpus: tuple[str, ...] = ("1", "2", "3")
    enabled_families: tuple[str, ...] = DEFAULT_FAMILIES
    # Decision-LLM GPU; None with llm_gpu_declared=True means a CPU transport.
    # Undeclared (campaign load always declares it) means the default reserved GPU 0.
    llm_gpu: str | None = None
    llm_gpu_declared: bool = False
    #: Scientific worker GPUs this run's GPU-h is charged on. ``None`` charges every allocated
    #: GPU. Only a run that reserves ``llm_gpu`` for a served model may declare it; see
    #: ``charged_gpus``.
    charged_worker_gpus: int | None = None

    def reserved_llm_gpu(self) -> str | None:
        return self.llm_gpu if self.llm_gpu_declared else "0"

    def charged_gpus(self) -> int:
        """GPUs this run's SU/GPU-h is charged on, and the rule is recorded, never guessed.

        Default: every allocated GPU, i.e. the workers plus the
        reserved decision-LLM GPU. A run that reserves a GPU for a locally served model MAY instead
        declare ``run.charged_worker_gpus``: that GPU produces no designs, so the campaign is charged
        on its scientific workers only. A run without a reserved LLM
        GPU -- every Claude Code CLI campaign -- cannot declare it and is unaffected.
        """
        llm_gpu = self.reserved_llm_gpu()
        if llm_gpu is not None and self.charged_worker_gpus is not None:
            return int(self.charged_worker_gpus)
        return len(self.worker_gpus) + (llm_gpu is not None)


@dataclass(frozen=True)
class LLMConfig:
    """Decision transport shared by Planner and Supervisor.

    Defaults are the reference local Qwen profile; campaign runs must select
    an explicit model or named profile.
    """

    base_url: str = "http://127.0.0.1:12000/v1"
    model: str = "vllm/Qwen/Qwen3.6-27B-FP8"
    binary: str = "claude"
    server: dict = field(default_factory=dict)
    timeout_s: float = 90.0
    max_tokens: int = 3072
    max_retries: int = 1
    enable_thinking: bool = False
    effort: str | None = None
    capture_thinking: bool = False
    max_cost_usd: float | None = None
    profile: str | None = None
    planner_temperature: float | None = 0.2
    supervisor_temperature: float | None = 0.0


@dataclass(frozen=True)
class PolicyConfig:
    """Named controller policies that are safe for users to configure."""

    # Campaigns have no Critic role: the campaign loader accepts only false and defaults to it.
    critic: bool = True
    evidence_skip: bool = False
    exemplars: bool = True
    foldseek_su_tm_score: float = 0.60
    foldseek_collapse_tm_score: float = 0.60
    selector_mode_window_k: int = 1
    mode: str = "legacy_su"
    task_control_path: Path | None = None
    task_control_sha256: str | None = None


@dataclass(frozen=True)
class MemoryConfig:
    """Optional, content-addressed historical evidence for the LLMs."""

    cross_campaign_path: Path | None = None
    target_context_path: Path | None = None


@dataclass(frozen=True)
class BackendPaths:
    """Explicit backend and model paths supplied through campaign configuration or TREX_* variables."""

    repo_root: Path | None = None
    external_root: Path | None = None
    complexa_repo: Path | None = None
    legacy_complexa_repo: Path | None = None
    complexa_python: Path | None = None
    foldseek_binary: Path | None = None
    mmseqs_binary: Path | None = None
    # Local-Qwen weight paths; campaign load rejects them. The local Qwen model
    # identity comes from llm.server.
    qwen_model_path: Path | None = None
    qwen_model_manifest: Path | None = None

    def environment(self) -> dict[str, str]:
        """Return the compatibility environment consumed by current adapters."""

        environment: dict[str, str] = {}
        for field_name, environment_name in (
            BACKEND_PATH_ENVIRONMENT_VARIABLES.items()
        ):
            path = getattr(self, field_name)
            if path is not None:
                environment[environment_name] = str(path)
        return environment

    def as_dict(self) -> dict[str, str | None]:
        return {
            name: str(value) if value is not None else None
            for name, value in vars(self).items()
        }

    def to_runtime_paths(self) -> RuntimePaths:
        """Materialize the immutable controller view of these backend paths."""

        return RuntimePaths.from_environment(
            self.environment(),
            default_repo_root=self.repo_root,
        )


@dataclass(frozen=True)
class CampaignConfig:
    """Validated, but not yet target-resolved, campaign input."""

    name: str
    target: TargetInput
    run: RunConfig
    llm: LLMConfig = field(default_factory=LLMConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    backends: BackendPaths = field(default_factory=BackendPaths)
    # The validated ``variant`` section (selected su_only/target_goals), or None.
    variant: dict | None = None


@dataclass(frozen=True)
class ResolvedCampaign:
    """Concrete execution input with absolute paths and effective families."""

    config: CampaignConfig
    target: ResolvedTarget
    source_path: Path
    source_content: bytes = field(repr=False, compare=False)
    source_sha256: str
    effective_families: tuple[str, ...]
    resolution_notes: tuple[str, ...] = ()

    def controller_argv(self) -> list[str]:
        """Translate the typed contract to the low-level controller CLI boundary."""

        run = self.config.run
        policy = self.config.policy
        return [
            "--archive-root", str(run.archive_root),
            "--target-constraint", str(self.target.config_path),
            "--target-pdb", str(self.target.pdb_path),
            "--llm-model", self.config.llm.model,
            "--vllm-base-url", self.config.llm.base_url,
            "--llm-timeout-s", str(self.config.llm.timeout_s),
            "--llm-max-tokens", str(self.config.llm.max_tokens),
            "--llm-max-retries", str(self.config.llm.max_retries),
            *(("--llm-profile", self.config.llm.profile) if self.config.llm.profile else ()),
            "--max-wall-h", str(run.max_wall_hours),
            "--worker-gpus", ",".join(run.worker_gpus),
            "--enabled-families", ",".join(self.effective_families),
            "--enable-critic", str(int(policy.critic)),
            "--enable-evidence-skip", str(int(policy.evidence_skip)),
            "--enable-exemplars", str(int(policy.exemplars)),
            "--foldseek-su-tm-score", str(policy.foldseek_su_tm_score),
            "--foldseek-collapse-tm-score", str(policy.foldseek_collapse_tm_score),
            "--seed", str(run.seed),
            "--selector-mode-window-k", str(policy.selector_mode_window_k),
        ]

    def environment(self) -> dict[str, str]:
        """Return the complete compatibility environment for one controller run."""

        env = self.config.backends.environment()
        env.update(self.config.execution.environment())
        env.update({"TREX_POLICY_MODE": self.config.policy.mode, "TREX_TASK_CONTROL": "",
                    "TREX_TASK_CONTROL_SHA256": ""})
        if self.config.policy.mode == "task_portfolio":
            from ..tasks.control import load_control, bind_target
            control = load_control(self.config.policy.task_control_path,
                                   expected_sha256=self.config.policy.task_control_sha256)
            bind_target(control, self.target.target_id, self.target.pdb_path)
            env.update(control.environment())
            env["TREX_LLM_AUDIT_DIR"] = str(self.config.run.archive_root / "llm_inputs")
        from ..target_context import environment_for_context
        env.update(environment_for_context(self.config.memory.target_context_path, self.target))
        env["TREX_TARGET_DIAGNOSTICS_DIR"] = str(self.config.run.archive_root / "target_diagnostics") if self.config.memory.target_context_path else ""
        import json
        server = self.config.llm.server
        env["TREX_LOCAL_SERVER_CONFIG"] = json.dumps(server, sort_keys=True)
        if server:
            env["TREX_QWEN_MODEL_PATH"] = server["model_path"]
            env["TREX_MODEL_MANIFEST"] = server["model_manifest"]
        else:
            # The local Qwen model identity comes only from llm.server.
            env["TREX_QWEN_MODEL_PATH"] = ""
            env["TREX_MODEL_MANIFEST"] = ""
        env["TREX_MAX_WALL_H"] = str(self.config.run.max_wall_hours)
        run = self.config.run
        llm_gpu = run.reserved_llm_gpu()
        env["TREX_LLM_GPU"] = llm_gpu if llm_gpu is not None else "none"
        # Charged GPUs default to the allocated GPUs: workers plus the reserved LLM GPU
        # (1 LLM + workers; a CPU transport adds none). A run that reserves
        # a GPU for a served model may declare run.charged_worker_gpus and be charged on its
        # scientific workers only; RunConfig.charged_gpus is the single place that resolves this and
        # the declaration is recorded in campaign.yaml and run_manifest.json.
        env["TREX_CHARGED_GPUS"] = str(run.charged_gpus())
        # Always emitted ("" when memory.cross_campaign_path is null) so an inherited
        # or installation-profile value cannot inject another campaign's memory into the
        # Planner/Supervisor while preflight reports memory as disabled.
        env["TREX_CROSS_CAMPAIGN_MEMORY"] = (
            str(self.config.memory.cross_campaign_path)
            if self.config.memory.cross_campaign_path is not None else "")
        env.update({
            "TREX_WORKER_GPUS": ",".join(self.config.run.worker_gpus),
            "TREX_ENABLED_FAMILIES": ",".join(self.effective_families),
            "TREX_LLM_MODEL": self.config.llm.model,
            "TREX_CLAUDE_BINARY": self.config.llm.binary,
            "TREX_LLM_TIMEOUT_S": str(self.config.llm.timeout_s),
            "TREX_LLM_MAX_TOKENS": str(self.config.llm.max_tokens),
            "TREX_LLM_MAX_RETRIES": str(self.config.llm.max_retries),
            "TREX_LLM_THINKING": str(int(self.config.llm.enable_thinking)),
            "TREX_LLM_EFFORT": self.config.llm.effort or "",
            "TREX_LLM_CAPTURE_THINKING": str(int(self.config.llm.capture_thinking)),
            "TREX_LLM_PROFILE": self.config.llm.profile or "",
            "TREX_ENABLE_CRITIC": str(int(self.config.policy.critic)),
        })
        # Configured endpoint of the LLM transport or of an owned llm.server.
        env["TREX_VLLM_BASE_URL"] = self.config.llm.base_url
        return env

    def runtime_paths(self) -> RuntimePaths:
        """Return the typed backend-path input passed to the controller."""

        return self.config.backends.to_runtime_paths()

    def as_dict(self) -> dict[str, Any]:
        """Return the canonical, human-inspectable resolved input artifact."""

        from ..llm.registry import detect_provider
        run = self.config.run
        policy = self.config.policy
        configured_environment = self.environment()
        return {
            "schema": RESOLVED_SCHEMA,
            "campaign": {
                "name": self.config.name,
                "source_path": str(self.source_path),
                "source_sha256": self.source_sha256,
                "resolution_notes": list(self.resolution_notes),
            },
            "target": self.target.as_json(),
            "run": {
                "archive_root": str(run.archive_root),
                "max_wall_hours": run.max_wall_hours,
                "seed": run.seed,
                "worker_gpus": list(run.worker_gpus),
                "llm_gpu": run.reserved_llm_gpu(),
                "llm_gpu_declared": run.llm_gpu_declared,
                "charged_worker_gpus": run.charged_worker_gpus,
                "enabled_families": list(self.effective_families),
            },
            "llm": {
                "provider": detect_provider(self.config.llm.model, campaign=True),
                "profile": self.config.llm.profile,
                "planner_temperature": self.config.llm.planner_temperature,
                "supervisor_temperature": self.config.llm.supervisor_temperature,
                "base_url": self.config.llm.base_url,
                "server": self.config.llm.server,
                "enable_thinking": self.config.llm.enable_thinking,
                "capture_thinking": self.config.llm.capture_thinking,
                "effort": self.config.llm.effort,
                "binary": self.config.llm.binary,
                "timeout_s": self.config.llm.timeout_s,
                "max_tokens": self.config.llm.max_tokens,
                "max_retries": self.config.llm.max_retries,
                "max_cost_usd": self.config.llm.max_cost_usd,
                "model": self.config.llm.model,
            },
            "policy": {
                "mode": policy.mode,
                "task_control_path": str(policy.task_control_path) if policy.task_control_path else None,
                "task_control_sha256": policy.task_control_sha256,
                "critic": policy.critic,
                "evidence_skip": policy.evidence_skip,
                "exemplars": policy.exemplars,
                "foldseek_su_tm_score": policy.foldseek_su_tm_score,
                "foldseek_collapse_tm_score": policy.foldseek_collapse_tm_score,
                "selector_mode_window_k": policy.selector_mode_window_k,
            },
            "memory": {
                "target_context_path": str(self.config.memory.target_context_path) if self.config.memory.target_context_path else None,
                "cross_campaign_path": (
                    str(self.config.memory.cross_campaign_path)
                    if self.config.memory.cross_campaign_path is not None
                    else None
                ),
            },
            "execution": asdict(self.config.execution),
            "backends": self.config.backends.as_dict(),
            "controller_interface": {
                "argv": self.controller_argv(),
                "runtime_paths": self.runtime_paths().as_dict(),
                "configured_environment": configured_environment,
                "inherited_trex_environment": inspectable_environment(
                    os.environ,
                    prefix="TREX_",
                    excluded_names=frozenset(configured_environment),
                ),
            },
        }

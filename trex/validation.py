"""Fail-closed installation and target validation for T-REX.

This module validates the *execution contract* without launching an LLM or a
GPU worker.  It is intentionally stricter than an import smoke: enabled
families must have the executables and assets that their dispatch paths use,
and registered targets must match both their JSON constraint and PDB content.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from Bio.PDB import PDBParser
import yaml

from .capability_registry import default_registry
# The one transient-error rule lives in the stdlib-only identity module
# (storage_write applies it too); re-exported here for this module and its callers.
from .identity import transient_failure  # noqa: F401
from .provenance import verify_model_manifest
from .resource_paths import publication_data_path


REPO_ROOT = (
    Path(os.environ.get("TREX_REPO_ROOT", Path(__file__).resolve().parents[1]))
    .expanduser()
    .resolve()
)
TARGET_REGISTRY = publication_data_path(REPO_ROOT, "config/targets/registry.json")
TARGET_ASSET_MANIFEST = publication_data_path(
    REPO_ROOT, "config/targets/assets.sha256.json"
)
# Reviewed native-backend overlay pins (Complexa AF2 strictness/events)
# required by the campaign AF2 settings.
CAMPAIGN_STACK = publication_data_path(
    REPO_ROOT, "config/reproducibility/campaign_stack.json"
)
AF2_ASSET_MANIFEST = publication_data_path(
    REPO_ROOT, "config/reproducibility/af2_parameters_manifest.json"
)
PROTEINMPNN_ASSET_MANIFEST = publication_data_path(
    REPO_ROOT, "config/reproducibility/proteinmpnn_weights_manifest.json"
)
DEFAULT_FAMILIES = (
    "complexa_beam",
    "complexa_best_of_n",
    "complexa_fk_steering",
    "complexa_mcts",
    "proteinmpnn_redesign",
    "solublempnn_redesign",
    "structure_refilter",
)
INSTALLATION_VALIDATION_SCHEMA = "trex.installation-validation"


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str
    required: bool = True
    # The check failed because of a transient error (see transient_failure), so the same
    # input may pass on retry; a start whose failures are all transient exits 1, not 4.
    transient: bool = False

    @property
    def passed(self) -> bool:
        return self.status == "ok" or not self.required


def selected_stack_path() -> Path:
    from .campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    return CAMPAIGN_STACK


def _env_path(name: str, default: Path | None = None) -> Path | None:
    raw = os.environ.get(name, "").strip()
    if raw:
        return Path(raw).expanduser()
    return default


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _family_set(value: str | Iterable[str]) -> set[str]:
    items = value.split(",") if isinstance(value, str) else value
    return {str(item).strip() for item in items if str(item).strip()}


def _which(explicit: str | None, fallback: str) -> str | None:
    if explicit:
        path = Path(explicit).expanduser()
        return str(path) if path.is_file() and os.access(path, os.X_OK) else None
    return shutil.which(fallback)


def _git_head(path: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _git_diff_sha256(path: Path) -> str | None:
    """Hash the tracked working-tree diff using the provenance convention."""
    try:
        proc = subprocess.run(
            ["git", "diff", "HEAD", "--binary", "--no-ext-diff"],
            cwd=path,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    diff = proc.stdout.strip()
    return hashlib.sha256(diff.encode()).hexdigest() if diff else None


def _equivalent_source_checks(
    path: Path, component: str, source_trees: dict[str, str]
) -> list[Check]:
    """Verify unchanged source subtrees in an explicitly permitted public checkout."""
    checks: list[Check] = []
    if not source_trees:
        return [
            Check(f"{component} source equivalence", "fail", "no source trees declared")
        ]
    for relative, expected in sorted(source_trees.items()):
        try:
            tree = subprocess.run(
                ["git", "rev-parse", "--verify", f"HEAD:{relative}"],
                cwd=path,
                capture_output=True,
                text=True,
                timeout=15,
            )
            diff = subprocess.run(
                ["git", "diff", "--quiet", "HEAD", "--", relative],
                cwd=path,
                capture_output=True,
                text=True,
                timeout=15,
            )
            observed = tree.stdout.strip() if tree.returncode == 0 else None
            ok = observed == expected and diff.returncode == 0
            detail = (
                f"tree={observed or '<unavailable>'} expected={expected} "
                f"tracked_source_unchanged={diff.returncode == 0}"
                + (f" git_diff_exit={diff.returncode} stderr={diff.stderr.strip()[:500]}"
                   if diff.returncode > 1 else "")
            )
        except (OSError, subprocess.SubprocessError) as exc:
            ok, detail, transient = False, str(exc), transient_failure(exc)
        else:
            transient = False
        checks.append(
            Check(f"{component} source {relative}", "ok" if ok else "fail", detail,
                  transient=not ok and transient)
        )
    return checks


def _target_checks(
    target: str,
    *,
    target_config: Path | None,
    target_pdb: Path | None,
    asset_root: Path | None,
    verify_asset_hash: bool,
) -> tuple[list[Check], Path | None, Path | None, str | None]:
    checks: list[Check] = []
    if TARGET_REGISTRY.is_file():
        registry = json.loads(TARGET_REGISTRY.read_text())
        entry = registry.get("targets", {}).get(target)
    else:
        registry = {}
        entry = None
    if entry is None and target_config is None:
        detail = (
            f"unknown target without --target-config: {target}"
            if TARGET_REGISTRY.is_file()
            else "registered-target data are unavailable; use a source checkout, set "
            "TREX_REPO_ROOT, or pass --target-config and --target-pdb"
        )
        return [Check("target registry", "fail", detail)], None, None, None

    if entry is None:
        assert target_config is not None
        config = target_config
        pdb = target_pdb
        expected_id = None
        checks.append(
            Check(
                "target registry",
                "warn",
                "custom target; registry hash is unavailable",
                required=False,
            )
        )
    else:
        config = target_config or publication_data_path(
            REPO_ROOT, Path("config/targets") / entry["config"]
        )
        pdb = target_pdb or (asset_root / entry["pdb"] if asset_root else None)
        expected_id = str(entry["target_id"])
    checks.append(
        Check("target config", "ok" if config.is_file() else "fail", str(config))
    )
    if not config.is_file():
        return checks, config, pdb, expected_id

    payload = json.loads(config.read_text())
    actual_id = str(payload.get("target_id", ""))
    if expected_id is None:
        expected_id = actual_id or None
    checks.append(
        Check(
            "target id",
            "ok" if actual_id == expected_id else "fail",
            f"expected={expected_id} observed={actual_id or '<missing>'}",
        )
    )
    chains = [str(chain) for chain in payload.get("chain_ids", [])]
    checks.append(
        Check(
            "target chains",
            "ok" if chains and len(chains) == len(set(chains)) else "fail",
            ",".join(chains) if chains else "chain_ids is empty",
        )
    )
    if pdb is None:
        checks.append(
            Check(
                "target PDB",
                "warn",
                "not configured; set TREX_TARGET_ASSET_ROOT or pass --target-pdb",
                required=False,
            )
        )
        return checks, config, pdb, expected_id
    checks.append(Check("target PDB", "ok" if pdb.is_file() else "fail", str(pdb)))
    if not pdb.is_file():
        return checks, config, pdb, expected_id

    try:
        structure = PDBParser(QUIET=True).get_structure(target, str(pdb))
        model = next(structure.get_models())
        residues_by_chain = {
            chain.id: {
                (int(residue.id[1]), str(residue.id[2]).strip())
                for residue in chain.get_residues()
                if residue.id[0] == " "
            }
            for chain in model
        }
    except Exception as exc:
        checks.append(Check("PDB parse", "fail", f"{type(exc).__name__}: {exc}",
                            transient=transient_failure(exc)))
        return checks, config, pdb, expected_id

    missing_chains = [chain for chain in chains if chain not in residues_by_chain]
    checks.append(
        Check(
            "configured chains in PDB",
            "fail" if missing_chains else "ok",
            f"missing={missing_chains}" if missing_chains else ",".join(chains),
        )
    )

    bad_hotspots: list[str] = []
    for hotspot in payload.get("hotspots", []):
        text = str(hotspot)
        match = re.fullmatch(r"(.)(-?\d+)([A-Za-z]?)", text)
        if match is None:
            bad_hotspots.append(text)
            continue
        chain, residue_no, insertion = (
            match.group(1),
            int(match.group(2)),
            match.group(3),
        )
        if (residue_no, insertion) not in residues_by_chain.get(chain, set()):
            bad_hotspots.append(text)
    checks.append(
        Check(
            "hotspots in PDB",
            "fail" if bad_hotspots else "ok",
            f"missing_or_invalid={bad_hotspots}"
            if bad_hotspots
            else ",".join(payload.get("hotspots", [])),
        )
    )

    if verify_asset_hash and entry is not None and TARGET_ASSET_MANIFEST.is_file():
        manifest = json.loads(TARGET_ASSET_MANIFEST.read_text())
        expected_sha = manifest.get("targets", {}).get(target, {}).get("sha256")
        observed_sha = _sha256(pdb)
        checks.append(
            Check(
                "target PDB SHA256",
                "ok" if expected_sha and observed_sha == expected_sha else "fail",
                f"expected={expected_sha or '<missing>'} observed={observed_sha}",
            )
        )
    return checks, config, pdb, expected_id


def _complexa_target_check(repo, config, pdb, target_id, *, required, config_dir=None):
    """Check the native target actually selected by generation.task_name.

    The controller's JSON/PDB checks alone cannot validate a separate native
    registry. Read it without rewriting either target or backend settings.
    """
    try:
        from .backends.complexa_config import config_directory
        registry_path = (config_dir if config_dir is not None else config_directory(repo)) / "targets/targets_dict.yaml"
        registry = yaml.safe_load(registry_path.read_text())
        entry = registry["target_dict_cfg"][target_id]
        # Hydra resolves the fallback expression even when target_path is supplied.
        for field in ('source', 'target_filename'):
            if not isinstance(entry.get(field), str) or not entry[field]:
                raise ValueError(f'missing native Hydra field: {field}')
        if 'pdb_id' not in entry:
            raise ValueError('missing native Hydra field: pdb_id (null is allowed)')
        constraint = json.loads(config.read_text())
        lengths = entry.get("binder_length")
        if not (isinstance(lengths, list) and len(lengths) == 2
                and all(type(n) is int and n > 0 for n in lengths)
                and lengths[0] <= lengths[1]):
            raise ValueError("missing or invalid native binder_length")
        native_path = entry.get("target_path")
        if native_path:
            native_pdb = Path(native_path)
        else:
            native_pdb = Path("assets/target_data") / entry["source"] / (entry["target_filename"] + ".pdb")
        if not native_pdb.is_absolute():
            native_pdb = repo / native_pdb
        if _sha256(native_pdb) != _sha256(pdb):
            raise ValueError("native target PDB differs from campaign PDB")
        if set(entry.get("hotspot_residues") or []) != set(constraint.get("hotspots") or []):
            raise ValueError("native hotspots differ from campaign hotspots")
        model = PDBParser(QUIET=True).get_structure("native_target", str(pdb))[0]
        residues = {(c.id, r.id[1]) for c in model for r in c if r.id[0] == " "}
        expected = {r for r in residues if r[0] in constraint["chain_ids"]}
        selected = set()
        for segment in entry["target_input"].split(","):
            match = re.fullmatch(r"([A-Za-z0-9])([0-9]+)-([0-9]+)", segment.strip())
            if not match:
                raise ValueError("unsupported native target_input; verify residue mapping explicitly")
            chain, start, end = match.groups()
            selected.update(r for r in residues if r[0] == chain and
                            int(start) <= r[1] <= int(end))
        if selected != expected:
            raise ValueError("native target_input differs from configured campaign chains/residues")
        return Check("Complexa native target", "ok", f"{target_id}: PDB, hotspots, residue selection and binder_length verified")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError) as exc:
        return Check("Complexa native target", "fail" if required else "warn",
                     f"{target_id}: {type(exc).__name__}: {exc}; check configs/targets/targets_dict.yaml",
                     required=required, transient=transient_failure(exc))


def validate_install(
    *,
    target: str,
    enabled_families: str | Iterable[str] = DEFAULT_FAMILIES,
    target_config: Path | None = None,
    target_pdb: Path | None = None,
    asset_root: Path | None = None,
    require_backends: bool = False,
    require_model: bool = False,
    verify_asset_hash: bool = True,
    verify_backend_revisions: bool = False,
    verify_checkpoint_content: bool = False,
) -> list[Check]:
    """Return all preflight checks; callers decide how to render failures."""
    families = _family_set(enabled_families)
    checks, resolved_config, resolved_pdb, resolved_id = _target_checks(
        target,
        target_config=target_config,
        target_pdb=target_pdb,
        asset_root=asset_root,
        verify_asset_hash=verify_asset_hash,
    )

    try:
        registry = default_registry()
    except Exception as exc:  # noqa: BLE001 - malformed operator plugin.
        checks.append(
            Check(
                "backend extension registry",
                "fail",
                f"{type(exc).__name__}: {exc}",
            )
        )
        registry = None
    if registry is not None:
        unknown = sorted(family for family in families if registry.get(family) is None)
        unavailable = sorted(
            family
            for family in families
            if (cap := registry.get(family)) is not None
            and cap.availability != "available"
        )
        checks.append(
            Check(
                "enabled family registry",
                "fail" if unknown or unavailable else "ok",
                f"unknown={unknown} unavailable={unavailable}"
                if unknown or unavailable
                else ",".join(sorted(families)) or "none",
            )
        )
        diagnostic = sorted(
            family
            for family in families
            if (cap := registry.get(family)) is not None and cap.outputs_diagnostic_only
        )
        if diagnostic and "structure_refilter" not in families:
            # Match the controller's fail-safe auto-enable behavior, and make
            # the resulting AF2 dependency visible during preflight.
            families.add("structure_refilter")
            checks.append(
                Check(
                    "canonical score-conversion route",
                    "warn",
                    f"auto-required for diagnostic families: {','.join(diagnostic)}",
                    required=False,
                )
            )
        for family in sorted(families):
            cap = registry.get(family)
            if cap is None or cap.preflight is None:
                continue
            transient = False
            try:
                ok, detail = cap.preflight()
            except Exception as exc:  # noqa: BLE001 - operator hook boundary.
                ok, detail, transient = False, f"{type(exc).__name__}: {exc}", transient_failure(exc)
            checks.append(
                Check(
                    f"{family} adapter preflight",
                    "ok" if ok else ("fail" if require_backends else "warn"),
                    detail,
                    required=require_backends,
                    transient=transient,
                )
            )

    foldseek = _which(os.environ.get("TREX_FOLDSEEK_BIN"), "foldseek")
    checks.append(
        Check(
            "Foldseek executable",
            "ok" if foldseek else ("fail" if require_backends else "warn"),
            foldseek or "not found; set TREX_FOLDSEEK_BIN or PATH",
            required=require_backends,
        )
    )
    mmseqs = _which(os.environ.get("TREX_MMSEQS_BIN"), "mmseqs")
    checks.append(
        Check(
            "MMseqs2 executable",
            "ok" if mmseqs else ("fail" if require_backends else "warn"),
            mmseqs or "not found; set TREX_MMSEQS_BIN or PATH",
            required=require_backends,
        )
    )
    if verify_backend_revisions and selected_stack_path().is_file():
        tool_stack = json.loads(selected_stack_path().read_text()).get("components", {})
        for label, executable, component in (
            ("Foldseek version", foldseek, "foldseek"),
            ("MMseqs2 version", mmseqs, "mmseqs2"),
        ):
            if not executable:
                continue
            expected = str(tool_stack.get(component, {}).get("version", ""))
            try:
                observed = subprocess.run(
                    [executable, "version"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                detail = (observed.stdout or observed.stderr).strip()
                ok = observed.returncode == 0 and bool(expected) and expected in detail
            except (OSError, subprocess.SubprocessError) as exc:
                ok, detail, transient = False, str(exc), transient_failure(exc)
            else:
                transient = False
            checks.append(
                Check(
                    label,
                    "ok" if ok else "fail",
                    f"expected={expected or '<missing>'} observed={detail or '<unavailable>'}",
                    transient=not ok and transient,
                )
            )

    need_complexa = any(family.startswith("complexa_") for family in families)
    from .backend_extensions import is_design_redesign
    need_mpnn = registry is not None and any(map(is_design_redesign, families))
    need_af2 = "structure_refilter" in families or need_mpnn
    complexa = _env_path(
        "TREX_COMPLEXA_REPO", REPO_ROOT / "external" / "Proteina-Complexa"
    )
    legacy = _env_path("TREX_LEGACY_COMPLEXA_REPO", complexa)
    complexa_python = _env_path(
        "TREX_COMPLEXA_PYTHON",
        complexa / ".venv" / "bin" / "python" if complexa else None,
    )

    def path_check(
        name: str, path: Path | None, required: bool, kind: str = "exists"
    ) -> None:
        if kind == "file":
            ok = bool(path and path.is_file())
        elif kind == "exec":
            ok = bool(path and path.is_file() and os.access(path, os.X_OK))
        else:
            ok = bool(path and path.exists())
        checks.append(
            Check(
                name,
                "ok" if ok else ("fail" if required and require_backends else "warn"),
                str(path) if path else "not configured",
                required=required and require_backends,
            )
        )

    path_check("Proteina-Complexa checkout", complexa, need_complexa)
    if need_complexa and complexa and resolved_config and resolved_pdb and resolved_id:
        if require_backends:
            from .campaign_profiles import goal_profile
            goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
        checks.append(_complexa_target_check(complexa, resolved_config, resolved_pdb,
                                            resolved_id, required=require_backends))
    path_check(
        "Proteina-Complexa env.sh",
        complexa / "env.sh" if complexa else None,
        need_complexa,
        "file",
    )
    path_check(
        "Complexa/AF2 Python", complexa_python, need_complexa or need_af2, "exec"
    )
    path_check(
        "Complexa checkpoint",
        complexa / "ckpts" / "complexa.ckpt" if complexa else None,
        need_complexa,
        "file",
    )
    path_check(
        "Complexa AE checkpoint",
        complexa / "ckpts" / "complexa_ae.ckpt" if complexa else None,
        need_complexa,
        "file",
    )
    af2_root = legacy / "community_models" / "ckpts" / "AF2" if legacy else None
    path_check("AF2 parameters", af2_root, need_af2)
    for model_index in range(1, 6):
        path_check(
            f"AF2 multimer-v3 model {model_index}",
            af2_root / f"params_model_{model_index}_multimer_v3.npz"
            if af2_root
            else None,
            need_af2,
            "file",
        )
    mpnn_root = (
        legacy / "community_models" / "ProteinMPNN" / "vanilla_model_weights"
        if legacy
        else None
    )
    for model_name in ("v_48_002", "v_48_010", "v_48_020", "v_48_030"):
        path_check(
            f"ProteinMPNN weight {model_name}",
            mpnn_root / f"{model_name}.pt" if mpnn_root else None,
            need_mpnn,
            "file",
        )

    def manifest_check(name: str, root: Path | None, manifest_path: Path) -> None:
        path_check(f"{name} manifest", manifest_path, True, "file")
        if not root or not root.is_dir() or not manifest_path.is_file():
            return
        try:
            digest = verify_model_manifest(
                root,
                json.loads(manifest_path.read_text()),
                verify_content=verify_checkpoint_content,
            )
        except Exception as exc:
            checks.append(
                Check(
                    f"{name} verification",
                    "fail" if require_backends else "warn",
                    str(exc),
                    required=require_backends,
                    transient=transient_failure(exc),
                )
            )
        else:
            mode = "full SHA256" if verify_checkpoint_content else "manifest + sizes"
            checks.append(
                Check(
                    f"{name} verification",
                    "ok",
                    f"{digest} ({mode})",
                    required=require_backends,
                )
            )

    if need_af2:
        manifest_check("AF2 parameters", af2_root, AF2_ASSET_MANIFEST)
    if need_mpnn:
        manifest_check("ProteinMPNN weights", mpnn_root, PROTEINMPNN_ASSET_MANIFEST)

    if require_model:
        from .campaign_profiles import goal_profile
        goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
        from .llm.claude_cli_client import cli_metadata, DEFAULT_MODEL
        from .llm.registry import detect_provider
        controller_python = _env_path("TREX_CONTROLLER_PYTHON") or Path(sys.executable)
        checks.append(Check("campaign controller Python",
                            "ok" if controller_python.is_file() and os.access(controller_python, os.X_OK) else "fail",
                            str(controller_python)))
        try:
            provider = detect_provider(os.environ.get("TREX_LLM_MODEL", DEFAULT_MODEL))
            if provider == "vllm":
                from .llm.registry import local_qwen_metadata
                metadata = local_qwen_metadata()
                checks.append(Check("local Qwen model", "ok", metadata["content_sha256"] or "external loopback model identity verified"))
                import importlib.util
                for module in ("openai", "httpx"):
                    checks.append(Check(f"Qwen transport {module}", "ok" if importlib.util.find_spec(module) else "fail", "install trex-binder-design[qwen]"))
                server = json.loads(os.environ.get("TREX_LOCAL_SERVER_CONFIG", "{}"))
                if server:
                    executable = Path(server["python"])
                    checks.append(Check("Qwen serving Python", "ok" if executable.is_file() and os.access(executable, os.X_OK) else "fail", str(executable)))
                    probe = subprocess.run([str(executable), "-c",
                        "import importlib.util; assert importlib.util.find_spec('vllm'), 'vllm not installed'"],
                        capture_output=True, text=True, timeout=15)
                    checks.append(Check("Qwen serving vLLM", "ok" if probe.returncode == 0 else "fail",
                        str(executable) if probe.returncode == 0 else probe.stderr[-500:]))
            elif provider == "claude_cli":
                metadata = cli_metadata()
                checks.append(Check("Claude Code subscription", "ok",
                                    f"{metadata['cli_version']} / {metadata['auth_method']} / {metadata['binary']}"))
            else:
                # Provider routing outside campaign profiles: declared only;
                # account, endpoint and model identity are not verified here.
                checks.append(Check("decision model provider", "ok",
                                    f"{provider}: {os.environ.get('TREX_LLM_MODEL')} (routing outside campaign profiles; unverified)"))
        except Exception as exc:
            checks.append(Check("decision model availability", "fail", str(exc),
                                transient=transient_failure(exc)))

    if verify_backend_revisions:
        stack_path = selected_stack_path()
        if not stack_path.is_file():
            checks.append(
                Check(
                    "production stack manifest",
                    "fail",
                    f"not found: {stack_path}",
                )
            )
            return checks
        stack = json.loads(stack_path.read_text())
        paths = {
            "proteina_complexa": (complexa, need_complexa or need_af2),
            "proteina_complexa_community": (
                legacy,
                need_af2,
            ),
        }
        for name, (path, enabled) in paths.items():
            if not enabled:
                continue
            component = stack.get("components", {}).get(name, {})
            # Pin the reviewed target-frame native-backend safety overlay, including
            # untracked diagnostic helpers, without weakening CLI validation.
            for relative, expected_sha in component.get("reviewed_source_sha256", {}).items():
                source_path = (path / relative).resolve() if path else None
                within_checkout = source_path is not None and source_path.is_relative_to(path.resolve())
                observed_sha = _sha256(source_path) if within_checkout and source_path.is_file() else None
                checks.append(Check(
                    f"{name} reviewed source {relative}",
                    "ok" if observed_sha == expected_sha else "fail",
                    f"expected={expected_sha} observed={observed_sha or '<missing-or-outside-checkout>'}",
                ))
            expected = component.get("git_commit")
            if path and path.is_dir() and expected:
                observed = _git_head(path)
                exact_revision = observed == expected
                equivalent_checks: list[Check] = []
                if not exact_revision and observed in component.get(
                    "equivalent_git_commits", []
                ):
                    equivalent_checks = _equivalent_source_checks(
                        path, name, component.get("equivalent_source_trees", {})
                    )
                equivalent_revision = bool(equivalent_checks) and all(
                    check.passed for check in equivalent_checks
                )
                checks.append(
                    Check(
                        f"{name} revision",
                        "ok" if exact_revision or equivalent_revision else "fail",
                        f"expected={expected} observed={observed or '<unavailable>'}"
                        + (
                            "; identical declared source trees"
                            if equivalent_revision
                            else ""
                        ),
                    )
                )
                checks.extend(equivalent_checks)
    return checks


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", required=True, help="registered key or custom target label"
    )
    parser.add_argument("--target-config", type=Path)
    parser.add_argument("--target-pdb", type=Path)
    parser.add_argument(
        "--asset-root", type=Path, default=_env_path("TREX_TARGET_ASSET_ROOT")
    )
    parser.add_argument(
        "--enabled-families",
        default=os.environ.get("TREX_ENABLED_FAMILIES", ",".join(DEFAULT_FAMILIES)),
    )
    parser.add_argument("--require-backends", action="store_true")
    parser.add_argument("--require-model", action="store_true")
    parser.add_argument("--skip-asset-hash", action="store_true")
    parser.add_argument("--verify-backend-revisions", action="store_true")
    parser.add_argument(
        "--verify-checkpoint-content",
        action="store_true",
        help="rehash model/checkpoint bytes; slower than the default file/size check",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    checks = validate_install(
        target=args.target,
        enabled_families=args.enabled_families,
        target_config=args.target_config,
        target_pdb=args.target_pdb,
        asset_root=args.asset_root,
        require_backends=args.require_backends,
        require_model=args.require_model,
        verify_asset_hash=not args.skip_asset_hash,
        verify_backend_revisions=args.verify_backend_revisions,
        verify_checkpoint_content=args.verify_checkpoint_content,
    )
    failed = [check for check in checks if check.required and check.status == "fail"]
    if args.as_json:
        print(
            json.dumps(
                {
                    "ok": not failed,
                    "schema": INSTALLATION_VALIDATION_SCHEMA,
                    "failure_count": len(failed),
                    "checks": [asdict(check) for check in checks],
                },
                indent=2,
            )
        )
    else:
        width = max(len(check.name) for check in checks)
        for check in checks:
            print(f"{check.status.upper():4}  {check.name:<{width}}  {check.detail}")
        print(
            "\nPreflight passed."
            if not failed
            else f"\nPreflight failed: {len(failed)} required check(s).",
            file=sys.stdout if not failed else sys.stderr,
        )
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())

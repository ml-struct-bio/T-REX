"""Create the fail-closed provenance record for a campaign run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from ..document_formats import document_schema

from ..provenance import capture_run_provenance, source_tree_digest
from .artifacts import CampaignArtifacts
from .models import ResolvedCampaign


@dataclass(frozen=True)
class CampaignProvenanceArtifact:
    """Written provenance path and identities needed by the controller."""

    path: Path
    source_tree_sha256: str
    model_content_sha256: str | None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _next_provenance_path(archive_root: Path) -> Path:
    primary = archive_root / "run_provenance.json"
    if not primary.exists():
        return primary
    sequence = 1
    while True:
        candidate = archive_root / f"run_provenance_resume_{sequence:03d}.json"
        if not candidate.exists():
            return candidate
        sequence += 1


def check_resume_provenance(campaign: ResolvedCampaign) -> None:
    """An in-place resume keeps the archive's recorded campaign seed and source tree.

    A crash restart reruns the same input and passes. Provenance that records no seed or
    source digest is never refused; the skipped check is logged.
    """
    from ..identity import ResumeConfigurationChanged
    recorded_path = campaign.config.run.archive_root / "run_provenance.json"
    if not recorded_path.is_file():
        return  # a fresh archive
    recorded = json.loads(recorded_path.read_text())
    seed = (recorded.get("controller") or {}).get("seed")
    if seed is None:
        print(f"[resume] {recorded_path} records no campaign seed; seed check skipped", file=sys.stderr)
    elif int(seed) != int(campaign.config.run.seed):
        raise ResumeConfigurationChanged(
            f"Campaign seed changed on resume: {recorded_path} records seed {seed}, this campaign "
            f"uses {campaign.config.run.seed}; use a fresh run.archive_root")
    recorded_digest = (recorded.get("source") or {}).get("tree_sha256")
    if recorded_digest is None:
        print(f"[resume] {recorded_path} (schema {document_schema(recorded)}) records no source "
              "tree digest; source check skipped", file=sys.stderr)
        return
    current, _ = source_tree_digest(Path(__file__).resolve().parents[2])
    if current != recorded_digest:
        raise ResumeConfigurationChanged(
            f"T-REX source tree changed on resume: {recorded_path} records {recorded_digest}, the "
            f"running source is {current}; resume with the recorded source or use a fresh run.archive_root")


def write_campaign_provenance(
    campaign: ResolvedCampaign,
    campaign_artifacts: CampaignArtifacts,
) -> CampaignProvenanceArtifact:
    """Write complete source/model/target provenance before worker startup.

    Claude Code CLI and other remote-model profiles: remote model weights are not
    locally hashable. Record the CLI identity and subscription method; each call
    records the resolved model and token usage.
    """

    runtime_paths = campaign.runtime_paths()
    executed_source_root = Path(__file__).resolve().parents[2]
    if runtime_paths.repo_root.resolve() != executed_source_root:
        raise ValueError(
            "backends.repo_root must identify the T-REX source executing this "
            f"campaign: running={executed_source_root} "
            f"configured={runtime_paths.repo_root.resolve()}"
        )

    output_path = _next_provenance_path(campaign.config.run.archive_root)
    policy = campaign.config.policy
    client_model = campaign.config.llm.model
    args = argparse.Namespace(
        out=str(output_path),
        source_root=str(executed_source_root),
        llm_model=client_model,
        target=campaign.target.name,
        target_id=campaign.target.target_id,
        target_pdb=str(campaign.target.pdb_path),
        target_config=str(campaign.target.config_path),
        max_wall_h=str(campaign.config.run.max_wall_hours),
        foldseek_su_tm_score=str(policy.foldseek_su_tm_score),
        foldseek_collapse_tm_score=str(policy.foldseek_collapse_tm_score),
        enabled_families=",".join(campaign.effective_families),
        worker_gpus=",".join(campaign.config.run.worker_gpus),
        charged_gpus=os.environ.get("TREX_CHARGED_GPUS"),
        seed=str(campaign.config.run.seed),
        critic_enabled=str(int(policy.critic)),
        evidence_skip_enabled=str(int(policy.evidence_skip)),
        campaign_name=campaign.config.name,
        campaign_source_path=str(campaign.source_path),
        campaign_source_sha256=campaign.source_sha256,
        campaign_input_artifact=str(campaign_artifacts.input_path),
        campaign_input_artifact_sha256=_file_sha256(campaign_artifacts.input_path),
        campaign_resolved_artifact=str(campaign_artifacts.resolved_path),
        campaign_resolved_artifact_sha256=_file_sha256(
            campaign_artifacts.resolved_path
        ),
    )
    payload = capture_run_provenance(args)
    return CampaignProvenanceArtifact(
        path=output_path,
        source_tree_sha256=payload["source"]["tree_sha256"],
        model_content_sha256=payload["model"]["content_sha256"],
    )

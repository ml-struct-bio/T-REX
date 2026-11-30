#!/usr/bin/env python3
"""Exercise public T-REX workflows from an installed wheel, outside the source tree."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any


TARGET_CONFIG = {
    "target_id": "smoke_target",
    "target_class": "protein",
    "hotspots": ["A1"],
    "forbidden_surfaces": [],
    "chain_ids": ["A"],
    "assay_geometry": None,
    "developability_filters": {},
    "panel_size_K": 8,
}
TARGET_PDB = """\
ATOM      1  N   ALA A   1      11.104  13.207   9.121  1.00 20.00           N
ATOM      2  CA  ALA A   1      12.560  13.207   9.121  1.00 20.00           C
ATOM      3  C   ALA A   1      13.000  14.620   9.500  1.00 20.00           C
TER
END
"""
EXPECTED_MANIFEST_FIELDS = [
    "rank",
    "result_id",
    "target_id",
    "method_family",
    "generating_family",
    "binder_sequence",
    "molecule_key",
    "sequence_status",
    "production_quality",
    "pLDDT",
    "iPAE",
    "binder_scRMSD",
    "ipTM",
    "iptm",
    "min_ipae",
    "avg_ipsae",
    "interface_contact_loss",
    "structure_bin",
    "strict_sequence_cluster_id",
    "binder_chain",
    "target_chains",
    "output_chain_identity",
    "campaign_scoring_protocol",
    "scoring_protocol_id",
    "scoring_protocol_status",
    "scoring_protocol_sha256",
    "scoring_input_sha256",
    "scoring_seed",
    "src_pdb",
    "dst_pdb",
]


def _run(
    bin_dir: Path,
    work_dir: Path,
    command: str,
    *arguments: object,
    expected_returncode: int = 0,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        [str(bin_dir / command), *(str(value) for value in arguments)],
        cwd=work_dir,
        # This fixture must resolve the installed package, not host campaign
        # paths or settings inherited from the source-checkout release gate.
        env={
            **{key: value for key, value in os.environ.items()
               if not key.startswith("TREX_")},
            "PYTHONPATH": "",
            # This gate tests the built-in distribution. A shared dependency
            # environment can expose editable-plugin metadata without its
            # import hook; optional plugins have their own adapter tests.
            "TREX_DISABLE_ENTRYPOINT_BACKENDS": "1",
        },
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != expected_returncode:
        # The exception type and cause are at the end of a Python traceback.
        detail = (completed.stderr or completed.stdout).strip()[-4_000:]
        raise RuntimeError(f"{command} exited with {completed.returncode} "
                           f"(expected {expected_returncode}): {detail}")
    return completed


def _run_json(
    bin_dir: Path,
    work_dir: Path,
    command: str,
    *arguments: object,
    expected_returncode: int = 0,
) -> dict[str, Any]:
    completed = _run(bin_dir, work_dir, command, *arguments,
                     expected_returncode=expected_returncode)
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"{command} did not emit one JSON document: {completed.stdout[:2_000]}"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"{command} JSON output must be an object")
    return payload


def _expect_schema(payload: dict[str, Any], expected: str) -> None:
    from trex.document_formats import document_schema
    observed = document_schema(payload)
    if observed != expected:
        raise RuntimeError(f"expected schema {expected!r}, observed {observed!r}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--expected-prefix", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    bin_dir = args.bin_dir.expanduser().resolve()
    expected_prefix = args.expected_prefix.expanduser().resolve()

    import trex

    importlib.import_module("trex.llm.lookup_dialogue")
    importlib.import_module("trex.planner")
    imported_package = Path(trex.__file__).resolve()
    if not imported_package.is_relative_to(expected_prefix):
        raise RuntimeError(
            "wheel smoke imported T-REX outside the isolated environment: "
            f"{imported_package}"
        )

    if (imported_package.parent / "tests").exists():
        raise RuntimeError("wheel unexpectedly includes development tests")

    # Every console script the installed wheel declares, so a new one cannot be missed.
    distribution = importlib.metadata.distribution("trex-binder-design")
    if not Path(distribution.locate_file("")).resolve().is_relative_to(expected_prefix):
        raise RuntimeError("wheel smoke read distribution metadata outside the isolated environment")
    commands = tuple(sorted(entry.name for entry in distribution.entry_points
                            if entry.group == "console_scripts"))
    missing = [command for command in commands if not (bin_dir / command).is_file()]
    if not commands or missing:
        raise RuntimeError(f"installed console scripts missing: {missing or 'none declared'}")
    with tempfile.TemporaryDirectory(prefix="trex-installed-wheel-") as temp:
        work_dir = Path(temp)
        for command in commands:
            _run(bin_dir, work_dir, command, "--help")

        # Without a checkout plugins/ tree an uninstalled provider package is a
        # structured failed check (exit 1), not a traceback.
        method_check = _run_json(bin_dir, work_dir, "trex-methods", "check", "esmfold2_full",
                                 expected_returncode=1)
        if method_check.get("family") != "esmfold2_full" or method_check.get("ok") is not False\
                or not method_check.get("message"):
            raise RuntimeError(f"unexpected trex-methods check result: {method_check}")

        target_config = work_dir / "target.json"
        target_config.write_text(
            json.dumps(TARGET_CONFIG, indent=2) + "\n", encoding="utf-8"
        )
        target_pdb = work_dir / "target.pdb"
        target_pdb.write_text(TARGET_PDB, encoding="utf-8")
        archive_root = work_dir / "archive"
        archive_root.mkdir()

        campaign_archive = work_dir / "campaign-archive"
        campaign = {
            "schema": "trex.campaign",
            "name": "wheel-reader",
            "target": {"name": "custom", "constraint": str(target_config), "pdb": str(target_pdb)},
            "run": {"archive_root": str(campaign_archive), "max_wall_hours": 1,
                    "worker_gpus": ["0"], "llm_gpu": None, "enabled_families": ["structure_refilter"]},
            "llm": {"model": "claude-cli/claude-opus-5"},
        }
        # An authoring scaffold (no execution section) is not runnable. Only prepare binds an actual run.
        campaign_path = work_dir / "campaign.yaml"
        campaign_path.write_text(json.dumps(campaign), encoding="utf-8")
        missing_path = "Sequence tranches require an explicit frozen config path"
        rejected = _run(bin_dir, work_dir, "trex", "campaign", "show", campaign_path, "--json",
                        expected_returncode=2)
        if missing_path not in rejected.stderr:
            raise RuntimeError("show did not identify the missing controller config")
        rejected = _run(bin_dir, work_dir, "trex", "design", campaign_path, "--dry-run",
                        expected_returncode=2)
        if "trex prepare" not in rejected.stderr:
            raise RuntimeError("design did not point the scaffold to trex prepare")

        # Exercise the definition reader with an execution section.
        missing_config = work_dir / "controller_config.json"
        campaign_path = work_dir / "reader-example.yaml"
        campaign_path.write_text(json.dumps({
            **campaign, "execution": {"tranche_config_path": str(missing_config)},
        }), encoding="utf-8")
        resolved = _run_json(bin_dir, work_dir, "trex", "campaign", "show", campaign_path, "--json")
        _expect_schema(resolved, "trex.resolved-campaign")
        preflight = _run_json(bin_dir, work_dir, "trex", "campaign", "preflight",
                              campaign_path, "--json", expected_returncode=1)
        _expect_schema(preflight, "trex.campaign-preflight")
        _expect_schema(preflight["preflight"], "trex.preflight-report")
        if not any(check["name"] == "sequence-tranche controller config" and check["status"] == "fail"
                   and str(missing_config.resolve()) in check["detail"] for check in preflight["preflight"]["checks"]):
            raise RuntimeError("preflight omitted the missing controller config")
        if campaign_archive.exists():
            raise RuntimeError("campaign dry-run created its archive")
        status = _run_json(
            bin_dir, work_dir, "trex", "campaign", "status", archive_root, "--json"
        )
        _expect_schema(status, "trex.campaign-status")

        target_list = _run_json(bin_dir, work_dir, "trex-target", "list", "--json")
        _expect_schema(target_list, "trex.target-list")
        resolved_target = _run_json(
            bin_dir,
            work_dir,
            "trex-target",
            "resolve",
            "custom",
            "--target-config",
            target_config,
            "--target-pdb",
            target_pdb,
            "--format",
            "json",
        )
        _expect_schema(resolved_target, "trex.resolved-target")
        backend_list = _run_json(bin_dir, work_dir, "trex-backend", "list", "--json")
        _expect_schema(backend_list, "trex.backend-list")
        validation = _run_json(
            bin_dir,
            work_dir,
            "trex-validate",
            "--target",
            "custom",
            "--target-config",
            target_config,
            "--target-pdb",
            target_pdb,
            "--enabled-families",
            "",
            "--json",
        )
        _expect_schema(validation, "trex.installation-validation")
        if not validation.get("ok"):
            raise RuntimeError("custom-target installation validation failed")

        analysis_commands = (
            ("summary", "trex.analysis-summary"),
            ("validate", "trex.archive-validation"),
            ("trace", "trex.decision-trace"),
        )
        for subcommand, schema in analysis_commands:
            payload = _run_json(
                bin_dir,
                work_dir,
                "trex-analyze",
                subcommand,
                "--archive-root",
                archive_root,
                "--json",
            )
            _expect_schema(payload, schema)
        layout = _run_json(bin_dir, work_dir, "trex-analyze", "schema", "--json")
        from trex.archive import RECORD_FILES
        if {s['file_name'] for s in layout.get('streams', [])} != set(RECORD_FILES.values()):
            raise RuntimeError("archive layout does not expose the installed record streams")

        panel = _run_json(
            bin_dir,
            work_dir,
            "trex-panel",
            "--archive-root",
            archive_root,
            "--target-id",
            "custom",
            "--panel-size",
            5,
            "--no-dedup",
        )
        _expect_schema(panel, "trex.final-panel")
        export_dir = work_dir / "export"
        exported = _run_json(
            bin_dir,
            work_dir,
            "trex-export",
            "--archive-root",
            archive_root,
            "--target-id",
            "custom",
            "--n",
            5,
            "--out-dir",
            export_dir,
            "--no-copy",
            "--no-dedup",
        )
        _expect_schema(exported, "trex.best-n-export")
        manifest = json.loads(
            (export_dir / "manifest.json").read_text(encoding="utf-8")
        )
        _expect_schema(manifest, "trex.best-n-manifest")
        with (export_dir / "manifest.csv").open(encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle))
        if header != EXPECTED_MANIFEST_FIELDS:
            raise RuntimeError(f"unexpected manifest.csv fields: {header}")

        example_script = Path(__file__).resolve().parents[1] / "examples/analysis_demo/run_demo.py"
        example = _run_json(
            bin_dir, work_dir, "python", example_script,
            "--out", work_dir / "analysis-demo",
        )
        if not example.get("ok") or example.get("exported_result_ids") != ["demo_qualified"]:
            raise RuntimeError("installed-wheel analysis example failed")

    print(
        json.dumps(
            {
                "schema": "trex.installed-wheel-smoke",
                "ok": True,
                "imported_package": str(imported_package),
                "commands_checked": list(commands),
                "analysis_example_checked": True,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

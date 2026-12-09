"""ProteinMPNN and SolubleMPNN sequence-redesign adapters for the T-REX host.

Both families run the same ProteinMPNN script, parser and defaults from the
Complexa checkout; they differ only in the weights folder passed through
``--path_to_model_weights`` (upstream ``--use_soluble_model`` selects
``soluble_model_weights`` the same way).
"""
from __future__ import annotations

import json
from pathlib import Path

from trex.backend_extensions import BackendAdapter, BackendCommand
from trex.methods.capability import Capability

from .launch import prepare_proteinmpnn_launch
from .parser import parse_proteinmpnn_output

_SETTINGS = json.loads(Path(__file__).with_name("proteinmpnn.json").read_text())
_NOTES = {
    "proteinmpnn_redesign": "Fixed-backbone conditional sequence redesign of the identified binder chain; target sequence remains fixed. Requires a concrete parent complex, then canonical AF2 and required independent evaluation. Descendants share parent geometry and are not independent generator trials. ProteinMPNN likelihood is not affinity or pH selectivity.",
    "solublempnn_redesign": "Fixed-backbone conditional sequence redesign of the identified binder chain with the ProteinMPNN weights trained on soluble proteins only; target sequence remains fixed. Requires a concrete parent complex, then canonical AF2 and required independent evaluation. Descendants share parent geometry and are not independent generator trials. ProteinMPNN likelihood is not affinity or pH selectivity.",
}


def _allowed_params() -> dict:
    allowed = {}
    for name, rule in _SETTINGS["controller_domains"]["base"].items():
        allowed[name] = tuple(rule["range"]) if "range" in rule else list(rule["choices"])
    return allowed


def preflight(weights_folder: str) -> tuple[bool, str]:
    from trex.campaign.runtime.paths import RuntimePaths
    weights = RuntimePaths.from_environment().proteinmpnn_dir / weights_folder
    missing = [name for name in _SETTINGS["controller_domains"]["base"]["model_name"]["choices"]
               if not (weights / f"{name}.pt").is_file()]
    return (not missing, f"missing {missing} in {weights}" if missing else str(weights))


def build_command(context, *, weights_folder: str) -> BackendCommand:
    from trex.campaign.runtime.paths import RuntimePaths
    paths = RuntimePaths.from_environment()
    weights = paths.proteinmpnn_dir / weights_folder
    if not paths.proteinmpnn_dir.exists() or not (weights / "v_48_020.pt").exists():
        raise ValueError(f"ProteinMPNN scripts/weights missing: {weights}")
    if not paths.complexa_python.exists() or context.parent_pdb is None or not context.parent_pdb.exists():
        raise ValueError("ProteinMPNN python or parent PDB missing")
    launch = prepare_proteinmpnn_launch(
        output_dir=context.output_root,
        parent_pdb=context.parent_pdb,
        binder_chain=context.binder_chain,
        gpu_id=context.gpu_id,
        python=paths.complexa_python,
        proteinmpnn_dir=paths.proteinmpnn_dir,
        candidate_id=context.candidate.candidate_id,
        campaign_seed=context.campaign_seed,
        config_delta=context.candidate.config_delta,
        weights_folder=weights_folder,
    )
    return BackendCommand(argv=launch.argv, output_dir=launch.output_dir, env=launch.environment)


def _adapter(family: str) -> BackendAdapter:
    from functools import partial
    settings = _SETTINGS["families"][family]
    budget = _SETTINGS["controller_budget"]
    capability = Capability(
        family=family,
        default_operator_id=settings["default_operator_id"],
        default_lane_id=family,
        default_cost_class="low",
        runtime_bucket_id="rb_default",
        availability="available",
        preflight=partial(preflight, settings["weights_folder"]),
        allowed_params=_allowed_params(),
        role="seq_redesign",
        requires_parent_pdb=True,
        outputs_diagnostic_only=True,  # no scoring; refold via AF2 chain
        notes=_NOTES[family],
    )
    return BackendAdapter(
        capability=capability,
        build_command=partial(build_command, weights_folder=settings["weights_folder"]),
        parse_output=parse_proteinmpnn_output,
        budget_parameters=tuple(budget["defaults"]),
        budget_defaults=dict(budget["defaults"]),
        eval_budget_cap=int(budget["cap"]),
        hard_ceiling_seconds=int(_SETTINGS["hard_ceiling_seconds"]),
        emission_ordinal={"source": "proteinmpnn_sorted_fasta_sample_order", "coverage": "all_finals"},
    )


def create_adapter() -> BackendAdapter:
    return _adapter("proteinmpnn_redesign")


def create_soluble_adapter() -> BackendAdapter:
    return _adapter("solublempnn_redesign")

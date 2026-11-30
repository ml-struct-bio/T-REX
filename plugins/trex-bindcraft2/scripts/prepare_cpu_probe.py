"""Build inputs with native defaults without launching any molecular backend."""
import argparse
import json
import os
from pathlib import Path

from trex.backend_extensions import BackendLaunchContext
from trex.schemas import ActionCandidate, TargetConstraint
from trex_bindcraft2.adapter import build_command, create_adapter

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--paired", action="store_true")
args = parser.parse_args()
tool = create_adapter()
repo = Path(os.environ["TREX_BINDCRAFT2_REPO"])
for mode in (("paired",) if args.paired else ("specified", "unconstrained")):
    if args.paired:
        from smoke_inputs import paired_profile
        profile = paired_profile(repo, "cpu_probe_hPDL1", args.output / "paired-profile.json")
        os.environ["TREX_BINDCRAFT2_TARGET_PROFILE"] = str(profile.resolve())
    candidate = ActionCandidate(
        candidate_id=f"cpu_probe_{mode}", hypothesis_refs=[], parent_result_id=None,
        method_family="bindcraft2", config_delta={})
    context = BackendLaunchContext(
        candidate=candidate, output_root=args.output / mode,
        target=TargetConstraint("cpu_probe_hPDL1", "protein", chain_ids=["A"],
                                hotspots=["A54", "A56", "A66", "A115"] if mode != "unconstrained" else []),
        target_pdb=repo / "settings/target/structures/hPDL1.pdb", gpu_id="0", length_range=(80, 80),
        target_chains_csv="A", binder_chain="B")
    command = build_command(context)
    print(json.dumps({"mode": mode, "settings": str(command.output_dir / "settings.json"),
                      "launched": False}))

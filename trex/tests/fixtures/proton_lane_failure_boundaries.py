"""Fixtures and helpers that ``test_proton_lane_failure_boundaries.py`` shares with other test modules."""

import copy
import json
import sys
from pathlib import Path
from trex.af2_observation import file_sha256
from trex.archive import Archive
from trex.execution.tranche_controller import TrancheController
from trex.identity import digest
from trex.output_identity import chain_sequences
from trex.proton import registry as reg
from trex.proton.profiles import FROZEN_SHA256, STRUCTURAL_OFF_PROFILE_ID
from trex.schemas import TargetConstraint
from trex.tests.fixtures.proton_auto_admission import STRICT, add_design, complete_L, prepared, review
from trex.tests.fixtures.proton_multichain import write_complex


PROTON = "proton_pottsmpnn_redesign"


def build_trimer(tmp_path, monkeypatch, *, total=15., ph_gpu=1.5, L_cap_s=60, proton=None):
    """The trimer controller of test_proton_auto_admission with explicit budgets.

    One parent's three Stage A blocks commit 1.297 GPU-h here (3 x .277 block + the tau
    calibration panel, 3 x .133 + .067 for the parent), so 1.5 GPU-h covers one parent, not two.
    The panel is active only when ``proton`` enables it (``CALIBRATED``).
    """
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "canonical_af2_binder_aligned")
    chains = ["A", "B", "C"]
    target = [(c, n, name, (60. * i + 3.8 * (n - 1), 0., 0.))
              for i, c in enumerate(chains) for n, name in ((1, "ALA"), (2, "GLY"))]
    target_pdb = write_complex(tmp_path / "target.pdb", target)
    mapping = [{"pdb": [c, n, "", name], "canonical": k} for k, (c, n, name, _) in enumerate(target, 1)]
    profile = {"target_id": "trimer_fixture", "target_chains": chains, "scope": "fixture",
               "structure_sha256": file_sha256(target_pdb),
               "sequence_sha256": digest({c: list(chain_sequences(target_pdb)[c]) for c in chains}),
               "residue_mapping": mapping, "mapping_sha256": digest(mapping)}
    config = {"schema": 'trex.tranche-controller', "mode": "fixed_qualification", "total_gpu_h": total,
              "canonical_evaluation_attempt_cap_s": L_cap_s, "observation_profile": "canonical_af2_binder_aligned", "target_profile": profile,
              "evaluator_profile": {f"{k}_sha256": digest(k) for k in ["revision", "weights", "settings"]},
              "proton": {"limits": {"gpu_h": ph_gpu, "cpu_core_h": 80., "total_cpu_core_h": 160.,
                                    "max_gpu_fraction": .1},
                         "L_cpu_threads": 4, "solver_profile_sha256": FROZEN_SHA256[STRUCTURAL_OFF_PROFILE_ID],
                         **(proton or {})}}
    controller = TrancheController(Archive(tmp_path / "archive"),
                                   target=TargetConstraint("trimer_fixture", "receptor", chain_ids=chains),
                                   target_pdb=target_pdb, config=config)
    controller.ledger.qualify_evaluator(receipt_sha256=digest("fixture"), healthy=True)
    return controller, target, "D"


def admit_parents(controller, target, binder, tmp_path, names, metrics=STRICT):
    """Each name -> a campaign de novo design with complete L and a clear geometry review."""
    for name in names:
        add_design(controller, target, binder, tmp_path, name)
        _, obs = complete_L(controller, tmp_path, metrics, name)
        review(controller, tmp_path, obs["frozen_input"]["file_sha256"], "clear", name=f"review_{name}")
    receipt = reg.admit_campaign_parents(controller)
    return [e for e in receipt["entries"] if e["status"] == "admissible"]


def proton_python(controller, tmp_path, *, behavior=None):
    """A fake Proton interpreter: runs the real wrapper target, emulates the runner."""
    fake = tmp_path / "proton_env" / "bin" / "python"
    fake.parent.mkdir(parents=True, exist_ok=True)
    (fake.parent / "behavior.json").write_text(json.dumps(behavior or {"mode": "ok"}))
    fake.write_text(f"#!{sys.executable}\n" + FAKE_RUNNER)
    fake.chmod(0o755)
    manifest = tmp_path / "runtime_manifest.json"
    manifest.write_text(json.dumps({"schema": "trex.proton-runtime.v1"}))
    controller.config["proton"].update(
        python=str(fake), python_sha256=file_sha256(fake), auto_prepare_stage_a=True,
        center_preparation={"runtime_manifest": str(manifest), "runtime_manifest_sha256": file_sha256(manifest),
                            "cpu_threads": 2, "timeout_s": 60},
        pilot_block_caps={"native_gpu_h": .01, "native_cpu_core_h": .04})
    controller.config["campaign"] = {"capabilities": {PROTON: {"qualification_receipt": str(manifest),
                                                                 "qualification_sha256": digest("q")}}}
    return fake


FAKE_RUNNER = r'''
import json, sys, time
from pathlib import Path
args = sys.argv[1:]
assert args[:2] == ["-m", "trex.proton.runner"], args
request = Path(args[args.index("--request") + 1]); out = Path(args[args.index("--output") + 1])
behavior = json.loads((Path(__file__).parent / "behavior.json").read_text())
if behavior.get("mode") == "crash":
    sys.exit(3)
if behavior.get("mode") == "sleep":
    time.sleep(behavior.get("seconds", 30))
from trex.af2_observation import file_sha256
from trex.identity import digest
from trex.proton.plans import build_plan
from trex.proton.profiles import profile
from trex.proton.registry import current_source_hashes
req = json.loads(request.read_text())
out.mkdir(parents=True)
(out / "request.json").write_text(json.dumps(req))
(out / "encoded_context.npz").write_bytes(b"tables" + req["parent_sha256"].encode())
ctx = digest(["ctx", req["parent_sha256"], current_source_hashes()])
(out / "context.json").write_text(json.dumps({"encoded_context_id": ctx,
    "encoded_context_sha256": file_sha256(out / "encoded_context.npz"), "parent_sha256": req["parent_sha256"],
    "adapter_source_hashes": current_source_hashes()}))
groups = []
for family in req["families"]:
    d = out / family; d.mkdir()
    if family in behavior.get("fail", []):
        groups.append({"family": family, "status": "incomplete", "reason": "ValueError: no_free_interface_center"})
        continue
    sites = [{"binder_position": i, "native_res_id": i+1, "context_position": 6+i, "placement_gap": -1.}
             for i in range(len(family.split("+")))]
    plan = build_plan(profile(req["solver_profile"]), family=family, context={"encoded_context_id": ctx},
        potts_table_hash=digest("tables"), scans=[[s] for s in sites], sites=sites, pins=[{"position": 6}],
        designable_context=[8], designable_binder=[2], cap=3, allowed=[0], pinned_assignment=[0],
        normalization={"sdH": 1., "sdSel": 1.}, criteria_template={}, target_chains=req["target_chains"])
    plan["comparison_group_id"] = digest(plan)
    (d / "center_plan.json").write_text(json.dumps(plan))
    (d / "pinned_baseline.json").write_text(json.dumps({"kind": "counterfactual_pinned_baseline"}))
    (d / "normalization_diagnostics.json").write_text(json.dumps({"comparison_group_id": plan["comparison_group_id"],
        "selective_axis": "informative", "stability_axis": "informative",
        "selective_axis_informative": True, "stability_axis_informative": True}))
    groups.append({"family": family, "status": "prepared", "center_plan_sha256": file_sha256(d / "center_plan.json")})
status = "prepared" if all(g["status"] == "prepared" for g in groups) else "incomplete"
(out / "run_result.json").write_text(json.dumps({"status": status, "groups": groups}))
sys.exit(0 if status == "prepared" else 1)
'''


def lane_available(monkeypatch):
    from trex.execution import campaign_runtime
    monkeypatch.setattr(campaign_runtime, 'capabilities',
                        lambda adapter: {PROTON:{"executable": True, "availability": "available"}})


def production_config(adapter, tmp_path, monkeypatch):
    from trex.execution import production, tranche_controller
    from trex.schemas import to_jsonable
    config = copy.deepcopy(adapter.config)
    config.update(mode=production.PRODUCTION_MODE, campaign={"provider_limits": {
        "max_attempts": 5, "max_output_tokens_per_call": 100, "max_prompt_bytes": 1000}})
    config["target_constraint_sha256"] = digest(to_jsonable(adapter.target))
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    monkeypatch.setenv("TREX_PROVIDER_BUDGET_ROOT", "")
    monkeypatch.setattr(tranche_controller, "validate_activation", lambda config: {})
    return config


def registered_plan(tmp_path, monkeypatch, family="H"):
    controller, target, binder = build_trimer(tmp_path, monkeypatch)
    [entry] = admit_parents(controller, target, binder, tmp_path, ["d0"])
    parent = reg.load_parent(controller, entry["registration_id"])
    plan = reg.register_plan(controller, parent_id=parent["registration_id"], family=family,
                             prepared_root=prepared(controller, parent, tmp_path, family))
    controller.config["proton"].update(python=sys.executable, python_sha256=file_sha256(Path(sys.executable)))
    return controller, parent, plan

"""Official-default parity of native methods: failure boundaries.

The initial default of a native method equals its official value unless a recorded
decision says otherwise; qualified domains contain both; a narrowing needs a recorded,
evidence-backed budget decision; shakedown domains never become production domains.
"""
import json
from pathlib import Path
from types import SimpleNamespace

_COMMON_EXECUTION = {"tranche_config_path": str(Path(__file__).resolve().parents[2] / "config/campaigns/structural.template.json")}

import pytest

from trex import campaign_entry as ce
from trex.af2_observation import file_sha256
from trex.identity import digest
from trex.methods import official_defaults as od

ROOT = Path(__file__).resolve().parents[2]
EVALUATOR = {"revision_sha256": digest("r"), "weights_sha256": digest("w"), "settings_sha256": digest("s")}


def _cd45(tmp_path, families):
    """The CD45 example copied as its README describes, its run selecting ``families``."""
    import yaml
    from trex.tests.fixtures.cd45_example import copy_example
    config = copy_example(tmp_path / "cd45")
    raw = yaml.safe_load(config.read_text())
    raw["run"]["enabled_families"] = [*families, "structure_refilter"]
    config.write_text(yaml.safe_dump(raw, sort_keys=False))
    return config


def _write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body))
    return {"path": str(path), "sha256": file_sha256(path)}


def _range(lo, hi, integer=True):
    return {**({"type": "integer"} if integer else {}), "minimum": lo, "maximum": hi}


def test_every_official_value_names_its_pinned_source_and_decisions_are_explicit():
    for family in od.DEFAULTS:
        for name, row in od.parameters(family, mcts_default="native_generic").items():
            assert row["source"] and (":" in row["source"] or "recommendation" in row["source"]), (family, name)
            if row["initial"] != row["official"]:
                assert row.get("decision") in {"official_extended_preset", "paper_appendix_i4_initial_default", "original_trex_initial_default"}, (family, name)
    assert od.parameters("pxdesign")["num_samples"]["official"] == 500  # extended preset
    assert od.parameters("pxdesign")["return_topk"]["official"] == 5
    assert od.parameters("rfdiffusion3")["num_samples"]["official"] == 8
    assert od.parameters("complexa_best_of_n")["replicas"]["official"] == 2
    assert od.parameters("complexa_mcts", mcts_default="native_generic")["n_simulations"]["official"] == 20
    # Original T-REX values stay initial; the native official is still recorded.
    assert (od.parameters("proteinmpnn_redesign")["num_seq_per_target"]["initial"],
            od.parameters("proteinmpnn_redesign")["sampling_temp"]["initial"]) == (8, 0.1)


def test_modern_mcts_initial_default_is_the_paper_recipe_only_when_selected():
    generic = od.parameters("complexa_mcts", mcts_default="native_generic")
    recipe = od.parameters("complexa_mcts", mcts_default="paper_app_i4_v1")
    assert generic["reward_plddt_weight"]["initial"] == 0.0 and generic["greedy_percentage"]["initial"] == 1
    assert (recipe["reward_plddt_weight"]["initial"], recipe["reward_i_pae_weight"]["initial"],
            recipe["refinement_algorithm"]["initial"], recipe["greedy_percentage"]["initial"]) == (
        1.0, -1.0, "sequence_hallucination", 5)
    assert recipe["greedy_percentage"]["official"] == 1 and recipe["greedy_percentage"]["decision"] == "paper_appendix_i4_initial_default"
    assert od.initial_overrides("complexa_beam", mcts_default="paper_app_i4_v1") == {}


def test_complexa_mcts_recipe_fills_only_omitted_settings_and_needs_confidence_reward(monkeypatch):
    from trex.backends.complexa import build_complexa_overrides
    kwargs = dict(family="complexa_mcts", candidate_id="c", target_id="T", run_name="r",
                  repo=Path("/opt/complexa"), campaign_seed=1)
    monkeypatch.setenv("TREX_COMPLEXA_MCTS_DEFAULT", "paper_app_i4_v1")
    monkeypatch.setenv("TREX_COMPLEXA_REWARD_CONTRACT", "legacy_raw_v1")
    with pytest.raises(ValueError, match="confidence_reward"):
        build_complexa_overrides(config_delta={}, **kwargs)
    monkeypatch.setenv("TREX_COMPLEXA_REWARD_CONTRACT", "confidence_reward")
    overrides = build_complexa_overrides(config_delta={}, **kwargs)
    weights = "++generation.reward_model.reward_models.af2folding.reward_weights."
    # confidence_reward maps reward pLDDT weight +1 to the native pLDDT loss weight -1 (reward = pLDDT - ipAE/31).
    assert weights + "plddt=-1.0" in overrides and weights + "i_pae=-1.0" in overrides
    assert "++generation.refinement.algorithm=sequence_hallucination" in overrides
    assert "++generation.refinement.greedy_percentage=5.0" in overrides
    explicit = build_complexa_overrides(config_delta={"refinement_algorithm": "", "reward_plddt_weight": 0.0},
                                        **kwargs)
    assert "++generation.refinement.algorithm=null" in explicit and weights + "plddt=-0.0" in explicit
    monkeypatch.setenv("TREX_COMPLEXA_MCTS_DEFAULT", "native_generic")
    generic = build_complexa_overrides(config_delta={}, **kwargs)
    assert not any("refinement" in o or "reward_weights" in o for o in generic)
    beam = build_complexa_overrides(config_delta={}, **{**kwargs, "family": "complexa_beam"})
    assert "++generation.reward_model.reward_models.af2folding.model_nums=0" in beam  # initial default: original T-REX value
    ensemble = build_complexa_overrides(config_delta={"reward_af2_model_nums": "0,1,2,3,4"},
                                        **{**kwargs, "family": "complexa_beam"})
    assert "++generation.reward_model.reward_models.af2folding.model_nums=[0,1,2,3,4]" in ensemble
    with pytest.raises(ValueError, match="reward_af2_model_nums"):
        build_complexa_overrides(config_delta={"reward_af2_model_nums": "1"}, **{**kwargs, "family": "complexa_beam"})


def test_execution_config_requires_confidence_reward_for_the_recipe():
    from trex.campaign.execution_policy import ExecutionConfig
    with pytest.raises(ValueError, match="requires complexa_reward_contract confidence_reward"):
        # The default contract is confidence_reward; an explicit ``legacy_raw_v1`` contract is refused.
        ExecutionConfig.parse({**_COMMON_EXECUTION, "complexa_mcts_initial_default": "paper_app_i4_v1",
                               "complexa_reward_contract": "legacy_raw_v1"})
    with pytest.raises(ValueError, match="Unknown"):
        ExecutionConfig.parse({**_COMMON_EXECUTION, "complexa_mcts_initial_default": "other"})
    cfg = ExecutionConfig.parse({**_COMMON_EXECUTION, "complexa_mcts_initial_default": "paper_app_i4_v1",
                                 "complexa_reward_contract": "confidence_reward"})
    assert cfg.environment()["TREX_COMPLEXA_MCTS_DEFAULT"] == "paper_app_i4_v1"
    assert ExecutionConfig().environment()["TREX_COMPLEXA_MCTS_DEFAULT"] == "native_generic"  # target-frame/legacy


def test_containment_rejects_required_counts_narrow_domains_and_missing_officials():
    beam_ok = {"nsamples": _range(1, 8), "batch_size": _range(1, 16), "beam_width": _range(2, 16),
               "n_branch": _range(2, 8), "nsteps": _range(100, 500),
               "reward_i_pae_weight": _range(-2.0, 0.0, False), "reward_af2_model_nums": {"enum": ["0", "0,1,2,3,4"]}}
    assert od.containment_problems("complexa_beam", beam_ok) == []
    assert od.containment_problems("complexa_beam", {k: v for k, v in beam_ok.items()
                                                     if k != "reward_af2_model_nums"})  # official value unreachable
    required = {**beam_ok, "nsamples": {**_range(1, 8), "required": True}}
    assert any("required" in p for p in od.containment_problems("complexa_beam", required))
    narrow = {**beam_ok, "batch_size": _range(1, 4)}
    assert any("batch_size official default 16" in p for p in od.containment_problems("complexa_beam", narrow))
    # Length: the qualified domain must contain the initial [50, 120].
    assert od.containment_problems("complexa_beam", beam_ok, qualified_length=(50, 120),
                                   initial_length=(50, 120)) == []
    assert any("does not contain the initial length range" in p for p in od.containment_problems("complexa_beam", beam_ok, qualified_length=(80, 80),
                                                            initial_length=(50, 120)))


def test_budget_decision_needs_identity_rationale_and_unchanged_evidence(tmp_path):
    narrow = {"nsamples": _range(1, 8), "batch_size": _range(1, 4), "beam_width": _range(2, 16),
              "n_branch": _range(2, 8), "nsteps": _range(100, 500), "reward_i_pae_weight": _range(-2.0, 0.0, False),
              "reward_af2_model_nums": {"enum": ["0", "0,1,2,3,4"]}}
    evidence = _write(tmp_path / "oom.json", {"peak_gpu_memory_MiB": 80000, "oom": True})
    decision = {"parameter": "batch_size", "decision_id": "BD-1", "decided_by": "user", "rationale": "H100 OOM",
                "evidence": [evidence]}
    assert od.containment_problems("complexa_beam", narrow, budget_decisions=[decision]) == []
    assert od.containment_problems("complexa_beam", narrow, budget_decisions=[{**decision, "rationale": ""}])
    (tmp_path / "oom.json").write_text("{}")
    assert any("changed" in p for p in od.containment_problems("complexa_beam", narrow,
                                                                budget_decisions=[decision]))


def _receipt(tmp, family, params, *, definition, length_domain=None, name=None, status="qualified", extra=None):
    runtime = _write(tmp / "runtime" / f"{family}.json", {"runtime": family})
    body = {"schema": "trex.method-qualification.v1", "status": status, "method_family": family,
            "scope": "fixture only", "target_profile_sha256": digest(ce.build_target_profile(definition)),
            "evaluator_profile_sha256": digest(EVALUATOR),
            "native_sources": {"trex/length_policy.py": file_sha256(ROOT / "trex/length_policy.py")},
            "runtime_files": {runtime["path"]: runtime["sha256"]}, "native_parameters": params,
            "output_bound_semantics": {"kind": "bounded_initial_tranche", "initial_unique_limit": 16},
            "control_support": {"stop": True, "extend_current_process_lease": True, "checkpoint_resume": False,
                                "change_running_sample_count": False}, **(extra or {})}
    if length_domain:
        body["length_domain"] = {"minimum": length_domain[0], "maximum": length_domain[1]}
    return _write(tmp / "receipts" / f"{name or family}.json", body)


def test_prepare_selects_only_receipts_containing_official_and_initial_defaults(tmp_path):
    defn = ce.load_definition(_cd45(tmp_path, ["complexa_beam", "complexa_fk_steering", "complexa_best_of_n"]))
    assert defn.campaign.execution.binder_length_request == [50, 120]
    assert defn.campaign.execution.complexa_mcts_initial_default == "native_generic"
    assert defn.campaign.llm.profile == "opus5_32k_medium"
    target = ce.build_target_profile(defn)
    official = {"nsamples": _range(1, 8), "batch_size": _range(1, 16), "beam_width": _range(2, 16),
                "n_branch": _range(2, 8), "nsteps": _range(100, 500), "reward_i_pae_weight": _range(-2.0, 0.0, False),
                "reward_af2_model_nums": {"enum": ["0", "0,1,2,3,4"]}}
    smoke = {k: {"type": "integer", "minimum": n, "maximum": n, "required": True}
             for k, n in {"nsamples": 1, "batch_size": 1, "beam_width": 2, "n_branch": 2}.items()}
    registry = {"methods": {
        "complexa_beam": _receipt(tmp_path, "complexa_beam", official, definition=defn, length_domain=(50, 120)),
        "complexa_fk_steering": _receipt(tmp_path, "complexa_fk_steering", smoke, definition=defn,
                                         length_domain=(80, 80)),
        "complexa_best_of_n": _receipt(tmp_path, "complexa_best_of_n",
                                       {**official, "replicas": _range(1, 8)}, definition=defn,
                                       length_domain=(80, 80))}}
    rows = ce.select_methods(defn, registry, target_profile=target, evaluator={"profile": EVALUATOR}, source_root=ROOT)
    assert rows["complexa_beam"]["status"] == "selected", rows["complexa_beam"]["reason"]
    assert rows["complexa_fk_steering"]["status"] == "unavailable"
    assert "is required, which removes its initial default" in rows["complexa_fk_steering"]["reason"] and "required" in rows["complexa_fk_steering"]["reason"]
    assert rows["complexa_best_of_n"]["status"] == "unavailable" and "does not contain the initial length range" in rows["complexa_best_of_n"]["reason"]


@pytest.mark.slow
def test_method_receipt_refuses_a_qualified_shakedown_domain_and_records_containment(tmp_path, monkeypatch):
    config = _cd45(tmp_path, ["complexa_beam", "pxdesign"])
    monkeypatch.setattr(ce, "check_evaluator", lambda ref, defn, **kw: {"report": ref, "profile": EVALUATOR})
    report = _write(tmp_path / "report.json", {"fixture": True})
    passed = _write(tmp_path / "run_result.json", {"status": "passed"})
    runtime = _write(tmp_path / "runtime.json", {"runtime": 1})
    smoke = _write(tmp_path / "smoke.json", {"num_samples": {"type": "integer", "minimum": 1, "maximum": 2,
                                                             "required": True},
                                             "binder_length": {"type": "integer", "minimum": 80, "maximum": 80,
                                                               "required": True}})
    full = _write(tmp_path / "full.json", {"num_samples": _range(1, 500), "return_topk": {"enum": [1, 2, 3, 4, 5, 8]},
                                           "binder_length": {"type": "integer", "minimum": 10, "maximum": 250,
                                                             "required": True}})
    bound = _write(tmp_path / "bound.json", {"kind": "qualified_exact_parameter_bound", "parameter": "return_topk",
                                             "default": 5})

    def run(**overrides):
        values = dict(config=config, family="pxdesign", evaluator_report=report["path"], status="qualified",
                      native_parameters=full["path"], output_bound=bound["path"], control_support=None,
                      length_domain=None, evidence=[passed["path"]], runtime_file=[runtime["path"]], scope=None,
                      reviewer="fixture-reviewer", rationale="fixture evidence only", budget_decision=None,
                      out=tmp_path / "out" / f"{len(list(tmp_path.glob('out/*')))}.json")
        values.update(overrides)
        assert ce.method_receipt(SimpleNamespace(**values)) == 0
        return json.loads(Path(values["out"]).read_text())
    receipt = run()
    assert receipt["official_default_containment"] == {"status": "contained", "problems": []}
    assert receipt["official_defaults"]["num_samples"]["official"] == 500
    with pytest.raises(ce.PrepareError, match="qualified receipt's domain must contain"):
        run(native_parameters=smoke["path"])
    shakedown = run(native_parameters=smoke["path"], status="qualification_only")
    assert shakedown["official_default_containment"]["status"] == "not_contained"
    evidence = _write(tmp_path / "decision_evidence.json", {"gpu_h_per_500_samples": 9.0})
    decision = _write(tmp_path / "decision.json", [
        {"parameter": "num_samples", "decision_id": "BD-px", "decided_by": "user", "rationale": "budget",
         "evidence": [evidence]},
        {"parameter": "binder_length", "decision_id": "BD-len", "decided_by": "user", "rationale": "budget",
         "evidence": [evidence]}])
    narrowed = _write(tmp_path / "narrowed.json", {"num_samples": _range(1, 16), "return_topk": {"enum": [5]},
                                                   "binder_length": {"type": "integer", "minimum": 80,
                                                                     "maximum": 80, "required": True}})
    decided = run(native_parameters=narrowed["path"], budget_decision=[decision["path"]])
    assert decided["status"] == "qualified" and [d["decision_id"] for d in decided["budget_decisions"]] == [
        "BD-px", "BD-len"]


def test_modern_exact_length_is_chosen_inside_the_search_space_not_the_initial_request(monkeypatch):
    """The declared [50, 120] request is the initial default; an exact-length method's
    LLM-chosen length may lie anywhere in native ∩ qualified ∩ limits (never clipped)."""
    from trex.length_policy import LengthDomain, LengthPolicyError, resolve_request
    monkeypatch.setenv("TREX_BINDER_LENGTH_REQUEST", "[50, 120]")
    layers = dict(native=LengthDomain(10, 250, "native"), qualified=LengthDomain(50, 150, "qualified"),
                  campaign=LengthDomain(10, 250, "execution.binder_length_limits"))
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    chosen = resolve_request("pxdesign", target_id="T", config_delta={"binder_length": 140},
                             **layers)
    assert chosen.requested == (140, 140) and chosen.receipt["exact_choice_rule"] == "search_space"
    with pytest.raises(LengthPolicyError, match="outside_domain"):
        resolve_request("pxdesign", target_id="T", config_delta={"binder_length": 151}, **layers)
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")  # target frame: the request bounds the exact choice
    with pytest.raises(LengthPolicyError, match="outside_domain"):
        resolve_request("pxdesign", target_id="T", config_delta={"binder_length": 140}, **layers)


def test_proteinmpnn_input_receipt_is_written_for_the_modern_profile(tmp_path, monkeypatch):
    from trex.backends.proteinmpnn import prepare_proteinmpnn_launch
    mpnn = tmp_path / "mpnn"
    (mpnn / "vanilla_model_weights").mkdir(parents=True)
    for name in ("protein_mpnn_run.py", "protein_mpnn_utils.py", "vanilla_model_weights/v_48_020.pt"):
        (mpnn / name).write_text("fixture")
    python = tmp_path / "env/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("fixture")
    parent = tmp_path / "parent.pdb"
    parent.write_text("ATOM\n")
    for profile, expected in (("structural_campaign", True), ("target_frame_campaign", True)):
        monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", profile)
        out = tmp_path / profile
        launch = prepare_proteinmpnn_launch(output_dir=out, parent_pdb=parent, binder_chain="D", gpu_id="0",
                                            python=python, proteinmpnn_dir=mpnn, candidate_id="c", campaign_seed=1,
                                            config_delta={})
        assert (out / "proteinmpnn_input_receipt.json").is_file() is expected
        argv = list(launch.argv)
        assert argv[argv.index("--sampling_temp") + 1] == "0.1"  # official/original default
        assert argv[argv.index("--num_seq_per_target") + 1] == "8"  # original T-REX default


def test_capability_view_states_what_omitting_a_parameter_means(monkeypatch):
    from trex.execution.campaign_runtime import omitted_parameter_defaults
    from trex.decision_context import CAPABILITY_KEYS, compact_capability
    monkeypatch.setenv("TREX_COMPLEXA_MCTS_DEFAULT", "paper_app_i4_v1")
    view = omitted_parameter_defaults("complexa_mcts")
    assert view["greedy_percentage"] == {"initial": 5, "official": 1, "source": od.parameters(
        "complexa_mcts")["greedy_percentage"]["source"], "decision": "paper_appendix_i4_initial_default"}
    assert "omitted_parameter_defaults" in CAPABILITY_KEYS
    assert compact_capability({"executable": True, "omitted_parameter_defaults": view})["omitted_parameter_defaults"]
    assert omitted_parameter_defaults("structure_refilter") is None


from trex.tests.fixtures.official_default_parity import _launch_receipt  # noqa: F401


def test_complexa_launch_receipt_states_the_profile_defaults_it_ran(tmp_path, monkeypatch):
    """What a launch ran is recorded where the Planner reads it (effective_config,
    phase_workload); target-frame/legacy (native_generic) receipts keep the generic receipt content."""
    monkeypatch.delenv("TREX_BINDER_LENGTH_LIMITS", raising=False)
    monkeypatch.setenv("TREX_COMPLEXA_REWARD_CONTRACT", "confidence_reward")
    monkeypatch.setenv("TREX_COMPLEXA_MCTS_DEFAULT", "paper_app_i4_v1")
    recipe = _launch_receipt(tmp_path, monkeypatch, "complexa_mcts", {"n_simulations": 20})
    assert recipe["requested_config"] == {"n_simulations": 20}
    assert recipe["effective_config"] == {"n_simulations": 20, "reward_plddt_weight": 1.0,
                                          "reward_i_pae_weight": -1.0,
                                          "refinement_algorithm": "sequence_hallucination", "greedy_percentage": 5}
    assert recipe["phase_workload"]["refinement_enabled"] is True
    assert recipe["initial_default_profile"]["profile"] == "paper_app_i4_v1"
    assert recipe["initial_default_profile"]["decision"] == "paper_appendix_i4_initial_default"
    assert "++generation.refinement.algorithm=sequence_hallucination" in recipe["native_overrides"]
    # An explicit refinement choice disables the recipe's whole refinement unit.
    off = _launch_receipt(tmp_path, monkeypatch, "complexa_mcts", {"refinement_algorithm": ""})
    assert off["effective_config"]["refinement_algorithm"] == "" and "greedy_percentage" not in off["effective_config"]
    assert off["phase_workload"]["refinement_enabled"] is False
    # Other families and the generic profile: the effective config is the explicit request.
    beam = _launch_receipt(tmp_path, monkeypatch, "complexa_beam", {"beam_width": 4})
    monkeypatch.setenv("TREX_COMPLEXA_MCTS_DEFAULT", "native_generic")
    generic = _launch_receipt(tmp_path, monkeypatch, "complexa_mcts", {"n_simulations": 20})
    for receipt, request in ((beam, {"beam_width": 4}), (generic, {"n_simulations": 20})):
        assert receipt["effective_config"] == request and "initial_default_profile" not in receipt
        assert receipt["effective_config_scope"] == ("explicit overrides only; omitted parameters inherit "
                                                     "pinned native config")
        assert receipt["phase_workload"]["refinement_enabled"] is False


def test_required_rule_is_rejected_for_any_setting_except_the_exact_length(tmp_path):
    """A `required` rule removes the omitted-parameter default of any setting, tabled or not."""
    domain = {"num_seq_per_target": _range(1, 32),
              "omit_AAs": {"enum": ["X", "C"], "required": True}}
    problems = od.containment_problems("proteinmpnn_redesign", domain)
    assert len(problems) == 1 and "omit_AAs is required" in problems[0]
    evidence = _write(tmp_path / "e.json", {"why": "fixture"})
    decision = {"parameter": "omit_AAs", "decision_id": "BD-omit", "decided_by": "user", "rationale": "r",
                "evidence": [evidence]}
    assert od.containment_problems("proteinmpnn_redesign", domain, budget_decisions=[decision]) == []
    exact = {"num_samples": _range(1, 500), "binder_length": {**_range(50, 120), "required": True}}
    assert od.containment_problems("pxdesign", exact, qualified_length=(50, 120), initial_length=(50, 120)) == []

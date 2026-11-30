"""Public authoring names preserve frozen execution and raw source identity."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json

import pytest
import yaml

from trex.campaign.execution_policy import ExecutionConfig, require_simple_controller
from trex.campaign.structural_definition import CampaignParts, SCHEMA
from trex.document_formats import document_schema
from trex.llm.profiles import get_profile, qualified_local_profile, resolve_llm
pass
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401


def legacy_execution():
    return {"context_preset": "goals", "campaign_goal_profile": "structural_campaign",
            "information_profile": "structural_task_aware", "canonical_observation_profile": "canonical_af2_binder_aligned",
            "planner_card_profile": "hypothesis_cards", "controller_policy": "llm_adaptive",
            "evaluation_policy": "sequence_evaluation_batches", "structural_diversity_profile": "tm_score_0_6",
            "af2_protocol": "af2_refold", "tranche_config_path": "common.template.json",
            "complexa_reward_contract": "confidence_reward"}


def test_public_execution_names_reparse_to_the_same_runtime_contract():
    old = legacy_execution()
    before = deepcopy(old)
    new = deepcopy(old)
    assert new["campaign_goal_profile"] == "structural_campaign"
    assert new["evaluation_policy"] == "sequence_evaluation_batches"
    assert new["af2_protocol"] == "af2_refold"
    left, right = ExecutionConfig.parse(old), ExecutionConfig.parse(new)
    assert asdict(left) == asdict(right) and left.environment() == right.environment()
    assert ExecutionConfig.parse(right.authored()) == left
    assert old == before
    assert require_simple_controller("sequence_evaluation_batches", "/recorded/config.json") == "/recorded/config.json"


@pytest.mark.parametrize("automatic", [
    {"profile": "new_su_fast_check", "protocol_id": "esmfold2_complex_prediction",
     "model": "esmfold2_fast", "seed": 0, "max_gpu_fraction": .05},
    {"profile": "new_su_cross_model_checks", "max_gpu_fraction": .15,
     "observations": [{"protocol_id": "esmfold2_complex_prediction", "model": "esmfold2_fast", "seed": 0},
                      {"protocol_id": "protenix_complex_prediction", "model": "protenix-v2", "seed": 101}]},
])
def test_automatic_aliases_keep_distinct_policies_and_exact_native_models(automatic):
    old = {**legacy_execution(), "automatic_observation": automatic}
    before = deepcopy(old)
    new = deepcopy(old)
    assert new["automatic_observation"]["profile"] in {"new_su_fast_check", "new_su_cross_model_checks"}
    assert ExecutionConfig.parse(new) == ExecutionConfig.parse(old)
    assert deepcopy(new) == old and old == before


@pytest.mark.parametrize("old", ["opus5_32k_medium", "sonnet55_32k_medium", "qwen_32k"])
def test_llm_aliases_keep_the_exact_profile_object_record_decoding_and_hash(old):
    new = (old)
    profile = get_profile(new)
    assert profile.name == old and get_profile(profile.as_record()["name"]) is profile
    assert get_profile(new).as_record() == get_profile(old).as_record()
    resolved = resolve_llm(model=None, profile=new, campaign=True)
    assert resolved.model == profile.requested_model
    assert resolved.timeout_s == profile.timeout_s and resolved.max_tokens == profile.max_tokens
    assert resolved.max_retries == profile.max_retries and resolved.enable_thinking == profile.enable_thinking
    assert resolve_llm(model=None, profile=new, campaign=True) == resolve_llm(model=None, profile=old, campaign=True)
    assert qualified_local_profile(new) == qualified_local_profile(old)


@pytest.mark.parametrize("schema", [SCHEMA, "trex.structural-campaign-template"])
def test_template_aliases_keep_operational_values_and_raw_source(schema):
    old = {"schema": SCHEMA, "common": {"canonical_evaluation_attempt_cap_s": 180, "evaluator_outage_consecutive_failures": 2}}
    new = {"schema": schema, "common": {"canonical_evaluation_attempt_cap_s": 180, "evaluator_outage_consecutive_failures": 2}}
    before = deepcopy(new)
    assert CampaignParts.parse(old) == CampaignParts.parse(new)
    assert new == before and document_schema(new) == "trex.structural-campaign-template"


def test_optional_protocol_declarations_resolve_before_existing_target_binding_checks():
    raw = {"schema": "trex.structural-campaign-template", "common": {
        "canonical_evaluation_attempt_cap_s": 180, "evaluator_outage_consecutive_failures": 2},
        "optional": {"observations": {"mouse_af2_refold": {"kind": "mouse_refold", "lane": "optional"}}}}
    before = deepcopy(raw)
    parts = CampaignParts.parse(raw)
    assert parts.optional["observations"] == {"mouse_af2_refold": {"kind": 'mouse_refold', "lane": "optional"}}
    assert raw == before


def test_public_cli_json_preserves_source_config_hash_and_raw_runtime_audit(target_campaign, capsys):
    from trex.campaign.config import load_campaign
    from trex.cli import main

    path = target_campaign("PUBLIC_ALIAS_TARGET")
    value = yaml.safe_load(path.read_text())
    value["execution"] = deepcopy(value["execution"])
    if value["llm"].get("profile"):
        value["llm"]["profile"] = (value["llm"]["profile"])
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    raw = path.read_bytes()
    campaign = load_campaign(path)
    record = deepcopy(campaign.as_dict())
    assert main(["campaign", "show", str(path), "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["execution"]["campaign_goal_profile"] == "structural_campaign"
    assert shown["execution"]["canonical_observation_profile"] == "canonical_af2_binder_aligned"
    assert shown["execution"]["af2_protocol"] == "af2_refold"
    assert shown["campaign"]["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert shown["controller_interface"] == record["controller_interface"]
    assert path.read_bytes() == raw and campaign.as_dict() == record


@pytest.mark.parametrize("public", [False, True])
def test_qualification_cli_public_choices_resolve_before_receipt_identity(monkeypatch, public):
    import importlib.util
    from pathlib import Path

    source = Path(__file__).resolve().parents[2] / "scripts/qualify_observation_protocol.py"
    spec = importlib.util.spec_from_file_location("public_observation_qualification_cli", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    frozen = "esmfold2_complex_prediction"
    supplied = (frozen) if public else frozen
    monkeypatch.setattr(module.protocols, "registered", lambda: {frozen})
    received = []
    monkeypatch.setattr(module, "receipt", lambda args: received.append(args.protocol_id))
    argv = ["receipt", "--protocol-id", supplied, "--tranche-config", "/recorded/config.json",
            "--status", "qualified", "--reviewer", "fixture", "--rationale", "Naming only.",
            "--out", "/recorded/receipt.json"]
    before = list(argv)
    assert module.main(argv) == 0
    assert received == [frozen] and argv == before


@pytest.mark.parametrize("old,new,callback,arguments", [
    ("r-policy", "prediction-pose-policy", "r_policy",
     ["--profile-id", "fixture_pose_policy", "--status", "qualified",
      "--reviewer", "fixture", "--rationale", "Naming only.", "--out", "/recorded/policy.json"]),
    ("r-prepare", "prepare-complex-prediction", "r_prepare",
     ["--protocol-id", "esmfold2_complex_prediction", "--target-pdb", "/recorded/target.pdb",
      "--target-id", "fixture", "--design-pdb", "/recorded/design.pdb", "--output", "/recorded/output"]),
    ("r-verify", "verify-complex-prediction", "r_verify",
     ["--output", "/recorded/output", "--design-pdb", "/recorded/design.pdb"]),
])
def test_readable_qualification_commands_keep_the_same_callbacks_and_arguments(monkeypatch, old, new, callback, arguments):
    """Only parse and capture; no predictor, source file or qualification executes."""
    import importlib.util
    from pathlib import Path

    source = Path(__file__).resolve().parents[2] / "scripts/qualify_observation_protocol.py"
    spec = importlib.util.spec_from_file_location("readable_qualification_command", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    received = []
    monkeypatch.setattr(module, callback,
                        lambda args: received.append({key: value for key, value in vars(args).items()
                                                      if key not in {"command", "func"}}))
    before = list(arguments)
    assert module.main([old, *arguments]) == 0
    assert module.main([new, *arguments]) == 0
    assert received[0] == received[1] and arguments == before
    if callback == "r_prepare":
        assert received[0]["protocol_id"] == "esmfold2_complex_prediction"


def test_equivalent_command_display_preserves_raw_args_and_official_native_names():
    from trex.campaign.presentation import public_controller_argv

    raw = ["--llm-profile", "qwen_32k", "--llm-base-url", "http://127.0.0.1:28483/v1",
           "--llm-model", "vllm/Qwen/Qwen3.6-27B-FP8"]
    before = list(raw)
    shown = public_controller_argv(raw)
    assert shown[1] == "qwen_32k"
    assert shown[2:] == raw[2:]
    assert raw == before


def test_real_prepare_accepts_readable_template_and_context_without_rewriting_inputs(target_campaign, monkeypatch):
    from pathlib import Path
    from trex.campaign_entry import load_definition

    path = target_campaign("PUBLIC_PREPARE_TARGET")
    raw = yaml.safe_load(path.read_text())
    raw["execution"] = deepcopy(raw["execution"])
    template_path = path.parent / "common.template.json"
    template_path.write_text(json.dumps({"schema": "trex.structural-campaign-template",
        "common": {"canonical_evaluation_attempt_cap_s": 180, "evaluator_outage_consecutive_failures": 2}}))
    raw["execution"]["tranche_config_path"] = str(template_path)
    context_path = Path(raw["memory"]["target_context_path"])
    context = json.loads(context_path.read_text())
    context["schema"] = "trex.target-context"
    context["objectives"]["allocation"]["profile"] = "su_per_worker_gpu_hour"
    context_path.write_text(json.dumps(context))
    monkeypatch.setenv("TREX_TARGET_CONTEXT_SHA256", hashlib.sha256(context_path.read_bytes()).hexdigest())
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    before = {p: p.read_bytes() for p in (path, template_path, context_path)}
    definition = load_definition(path)
    assert definition.template["tranche_controller"]["canonical_evaluation_attempt_cap_s"] == 180
    assert definition.template["observations"] == {"canonical_af2_binder_aligned": {"kind": "af2_refold", "lane": "core"}}
    assert definition.yaml_sha256 == hashlib.sha256(before[path]).hexdigest()
    assert all(p.read_bytes() == body for p, body in before.items())


@pytest.mark.parametrize("frozen,ceiling,rows", [
    ("structural_campaign", 270000, 24),
    ("structural_campaign", 270000, 24),
    ("target_frame_campaign", 200000, 16),
])
def test_public_goal_names_keep_original_context_limits(frozen, ceiling, rows):
    from trex.llm.context_limits import context_limits, profile_of
    from trex.llm.context_packing import max_request_bytes_for

    readable = (frozen)
    body = {"task_context": {"profile": readable}}
    before = deepcopy(body)
    assert profile_of(body) == frozen
    assert context_limits(readable) == context_limits(frozen)
    assert context_limits(readable)["max_request_bytes"] == ceiling
    assert context_limits(readable)["full_row_cap"] == rows
    assert max_request_bytes_for(body) == ceiling
    assert body == before

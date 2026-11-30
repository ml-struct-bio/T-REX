"""ESMFold2-design takes one exact LLM-chosen length under the campaign goal profiles.

CPU only; no model import (the plugin's prepare hook and length record are exercised directly).
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from trex.backend_extensions import BackendLaunchContext
from trex.length_policy import (LengthDomain, LengthPolicyError, launch_config_delta, request_mode,
                                requires_qualified_domain, resolve_request)
from trex.methods import adapters
from trex.methods.catalog import import_plugin
from trex.schemas import TargetConstraint
from trex.tests.fixtures.evidence_methods import candidate, pdb_file
from trex.tests.fixtures.campaign_entry_prepare_and_approve import (D33_DOMAINS, EVALUATOR, ROOT, _opt, _req,  # noqa: F401
                                                    cd45_with, method_receipt)

LAYERS = dict(native=LengthDomain(25, 250, "native"), qualified=LengthDomain(80, 120, "qualified"),
              campaign=LengthDomain(80, 150, "campaign"))


def test_request_mode_is_exact_only_under_campaign():
    assert request_mode("esmfold2_design") == "exact"  # the advertised campaign contract
    assert request_mode("pxdesign") == request_mode("pxdesign") == "exact"
    assert request_mode("rfdiffusion3") == "native_range_sampling"


def test_campaign_requires_an_exact_binder_length_inside_every_domain(monkeypatch):
    monkeypatch.setenv("TREX_BINDER_LENGTH_REQUEST", json.dumps([80, 150]))
    request = resolve_request("esmfold2_design", target_id="T", config_delta={"num_designs": 2, "binder_length": 95},
                              **LAYERS)
    assert request.requested == (95, 95) and request.mode == "exact"
    assert request.receipt["request_source"] == "candidate_exact"
    # The LLM's own choice, recorded with the effective domain it was checked in
    # (declared request ∩ native ∩ qualified ∩ limits); no controller-side rule.
    assert request.receipt["exact_choice"] == {"rule": "candidate_exact_request", "parameter": "binder_length",
                                               "from": [80, 120], "chosen": 95}
    assert request.receipt["search_request"]["request_source"] == "campaign_declaration"
    assert launch_config_delta({"num_designs": 2, "binder_length": 95}, request) == {"num_designs": 2}
    for value, match in [(130, "never clipped"), (79, "never clipped"), (95.0, "integer"), (True, "integer")]:
        with pytest.raises(LengthPolicyError, match=match):
            resolve_request("esmfold2_design", target_id="T", config_delta={"binder_length": value},
                            **LAYERS)
    with pytest.raises(LengthPolicyError, match="exact_length_required"):
        resolve_request("esmfold2_design", target_id="T", config_delta={"num_designs": 2}, **LAYERS)


def test_esmfold2_design_native_api_carries_the_exact_length(monkeypatch):
    from trex.backend_extensions import clear_backend_adapter_cache
    from trex.methods.registry import MethodRegistry
    clear_backend_adapter_cache()
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", "trex_esmfold2.adapter:design")
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    try:
        spec = MethodRegistry.discover().get("esmfold2_design")
    finally:
        clear_backend_adapter_cache()
    domain = spec.parameters.native_api["binder_length"]
    low, high = json.loads((ROOT / "plugins/trex-esmfold2/src/trex_esmfold2/esmfold2_design.json").read_text())["length_range"]
    assert (domain.kind, domain.low, domain.high, domain.integer) == ("range", low, high, True)


def _launch(tmp_path, monkeypatch, length_range, name):
    runtime = {"python": "/env/python", "repo": "/upstream/esm", "revision": "pinned",
               "hf_hub_cache": "/cache", "ccd_path": "/cache/ccd.pkl"}
    monkeypatch.setattr(adapters, "check_runtime", lambda *a, **k: (runtime, "assets"))
    monkeypatch.setattr(adapters, "environment_hash", lambda _: "fixture")
    target = pdb_file(tmp_path / f"{name}_target.pdb", False)
    context = BackendLaunchContext(candidate("esmfold2_design"), tmp_path / name, TargetConstraint(
        "toy", "protein", chain_ids=["A"], hotspots=["A370"]), target, "0", length_range)
    command = adapters.build_launch(context, qualification_smoke=True)
    return command.output_dir, json.loads((command.output_dir / "launch.json").read_text())


def test_plugin_refuses_a_range_and_records_the_exact_length_under_campaign(tmp_path, monkeypatch):
    native = import_plugin("trex_esmfold2.native")
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    with pytest.raises(ValueError, match="exact binder length"):
        _launch(tmp_path, monkeypatch, (80, 120), "range")
    out, launch = _launch(tmp_path, monkeypatch, (95, 95), "exact")
    record = json.loads((out / launch["input_files"]["length_choice"]).read_text())
    assert record["binder_length"] == 95 and record["binder_length_choice"] == "exact_request"
    assert native.design_length(out, launch) == 95
    with pytest.raises(ValueError, match="differs from the launch length range"):
        native.design_length(out, {**launch, "length_range": [95, 96]})
    # An omitted profile uses the common campaign default and still requires an exact length.
    monkeypatch.delenv("TREX_CAMPAIGN_GOAL_PROFILE")
    with pytest.raises(ValueError, match="exact binder length"):
        _launch(tmp_path, monkeypatch, (80, 120), "default_range")


def test_prepare_requires_declared_length_domains_for_generators(tmp_path):
    from trex import campaign_entry as ce
    from trex.identity import digest
    definition = cd45_with(tmp_path, ["complexa_beam", "esmfold2_design", "proteinmpnn_redesign"])
    target = {"fixture": "target"}
    sha = digest(target)
    # Domains contain the official/initial defaults, so the declared length domain is the only question.
    registry = {"methods": {
        "complexa_beam": method_receipt(tmp_path, "complexa_beam", target_sha=sha, name="silent",
                                        extra={"length_domain": None}, params=D33_DOMAINS["complexa_beam"]),
        "esmfold2_design": method_receipt(tmp_path, "esmfold2_design", target_sha=sha,
                                          params={"num_designs": _opt(1, 4)}),
        "proteinmpnn_redesign": method_receipt(tmp_path, "proteinmpnn_redesign", target_sha=sha,
                                               params=D33_DOMAINS["proteinmpnn_redesign"])}}
    rows = ce.select_methods(definition, registry, target_profile=target, evaluator={"profile": EVALUATOR},
                             source_root=ROOT)
    assert "must declare its qualified length domain" in rows["complexa_beam"]["reason"]
    assert "complexa_beam." not in rows["complexa_beam"]["reason"]
    # Prepare checks the qualified length domain only; dispatch requests one exact length inside it
    # (length_policy), so a receipt with a length_domain and no binder_length rule is selected.
    assert rows["esmfold2_design"]["status"] == "selected", rows["esmfold2_design"]["reason"]
    # Parent-bound redesign has no length domain of its own and needs none.
    assert rows["proteinmpnn_redesign"]["status"] == "selected", rows["proteinmpnn_redesign"]["reason"]
    assert requires_qualified_domain("esmfold2_design") and not requires_qualified_domain("proteinmpnn_redesign")
    registry["methods"]["esmfold2_design"] = method_receipt(
        tmp_path, "esmfold2_design", target_sha=sha, name="exact",
        params={"num_designs": _opt(1, 4), "binder_length": _req(50, 120)})
    rows = ce.select_methods(definition, registry, target_profile=target, evaluator={"profile": EVALUATOR},
                             source_root=ROOT)
    assert rows["esmfold2_design"]["status"] == "selected", rows["esmfold2_design"]["reason"]
    # An exact length domain that misses the initial default [50, 120] is not selected.
    registry["methods"]["esmfold2_design"] = method_receipt(
        tmp_path, "esmfold2_design", target_sha=sha, name="d28_exact",
        params={"num_designs": _opt(1, 4), "binder_length": _req(80, 120)})
    rows = ce.select_methods(definition, registry, target_profile=target, evaluator={"profile": EVALUATOR},
                             source_root=ROOT)
    assert rows["esmfold2_design"]["status"] == "unavailable" and "does not contain the initial length range" in rows["esmfold2_design"]["reason"]
    # A ProteinMPNN domain without num_seq_per_target cannot reach the official 1 sequence.
    registry["methods"]["proteinmpnn_redesign"] = method_receipt(
        tmp_path, "proteinmpnn_redesign", target_sha=sha, name="no_count", params={"sampling_temp": {
            "type": "number", "minimum": 0.05, "maximum": 0.5}})
    rows = ce.select_methods(definition, registry, target_profile=target, evaluator={"profile": EVALUATOR},
                             source_root=ROOT)
    assert rows["proteinmpnn_redesign"]["status"] == "unavailable"
    assert "original_trex_initial_default:" in rows["proteinmpnn_redesign"]["reason"] and "num_seq_per_target" in rows[
        "proteinmpnn_redesign"]["reason"]

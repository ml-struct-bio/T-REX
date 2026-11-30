"""Lightweight metadata and validation; no model import at registration."""
from pathlib import Path
from functools import partial
import json
import os
import re
import math
from trex.methods.catalog import NativeMethod

from .constants import OBJECTIVE_PROFILES
from trex.methods.contracts import sha256

def guideflip_validators(runtime):
    protocol = runtime.get('guideflip_validation_protocol', 'native_af3_v1')
    if protocol == 'native_af3_v1':
        return {'af2', 'af3', 'af2_monomer'}
    if protocol == 'af2_esmfold2_v1':
        return {'af2', 'af2_monomer'}
    raise ValueError('Unknown GuideFlip validation protocol')




def validate_assets(runtime):
    assets = runtime["assets"]
    required = [Path(runtime["prior_checkpoint"])]
    directories = [Path(runtime["af2_params"])]
    if 'af3' in guideflip_validators(runtime):
        required.append(Path(runtime["af3"]["script"]))
        directories.append(Path(runtime["af3"]["model_dir"]))
    for directory in directories:
        files = [p for p in directory.rglob("*") if p.is_file()]
        if not files:
            raise ValueError(f"Empty native checkpoint directory: {directory}")
        required.extend(files)
    if any(str(p.absolute()) not in assets for p in required):
        raise ValueError("GuideFlip native asset coverage is incomplete")

def resources(runtime):
    fraction = runtime.get("jax_memory_fraction", 0.9)
    if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
            or not math.isfinite(fraction) or not 0.1 <= fraction <= 0.95):
        raise ValueError("GuideFlip jax_memory_fraction must be finite and in [0.1, 0.95]")
    return {"XLA_CLIENT_MEM_FRACTION": str(float(fraction)),
            "XLA_PYTHON_CLIENT_MEM_FRACTION": "",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "XLA_PYTHON_CLIENT_ALLOCATOR": "default"}

def protocol(runtime):
    return {"full_critic_ensemble": False, "fold_settings": "upstream_native",
            "guideflip_validation_protocol": runtime.get("guideflip_validation_protocol", "native_af3_v1"),
            "target_conditioning": "structured"}

def validate_dependencies(runtime, require_qualification):
    if runtime.get("guideflip_validation_protocol") == "af2_esmfold2_v1":
        if require_qualification and os.environ.get("TREX_REQUIRE_ESMFOLD2") != "1":
            raise ValueError("GuideFlip af2_esmfold2_v1 requires execution.require_esmfold2=true")
        from trex.methods.adapters import check_runtime
        check_runtime("esmfold2_full", require_qualification=require_qualification)
    if require_qualification:
        # A GPU receipt for native defaults does not validate a different
        # optimization objective. Keep every advertised search choice closed
        # until its own end-to-end route has been qualified.
        receipts = runtime.get("guideflip_profile_qualifications", {})
        if set(receipts) != set(OBJECTIVE_PROFILES):
            raise ValueError("GuideFlip objective profiles require individual GPU qualifications")
        baseline = json.loads(Path(runtime["gpu_qualification"]).read_text())
        identity_keys = ("plugin_source_sha256", "integration_sha256",
                         "environment_sha256", "asset_digest", "adapter_sha256",
                         "worker_sha256")
        for profile, path in receipts.items():
            receipt = json.loads(Path(path).read_text())
            report_path = Path(receipt.get("evidence_report", "/missing"))
            if (not report_path.is_file()
                    or receipt.get("evidence_report_sha256") != sha256(report_path)):
                raise ValueError(f"GuideFlip objective profile report missing/changed: {profile}")
            report = json.loads(report_path.read_text())
            route = report.get("route") or {}
            if (receipt.get("status") != "passed" or receipt.get("family") != "guideflip"
                    or receipt.get("objective_profile") != profile
                    or report.get("status") != "passed"
                    or report.get("config_delta", {}).get("objective_profile") != profile
                    or len(report.get("stages", [])) != 3
                    or not route.get("qualified_lineages") == 1
                    or not report.get("independent_result_ids")
                    or any(receipt.get(key) != baseline.get(key) for key in identity_keys)):
                raise ValueError(f"GuideFlip objective profile lacks matching GPU qualification: {profile}")

def run(root, launch):
    from .native import run_guideflip
    return run_guideflip(root, launch)

def collect(root, launch):
    from .native import collect_guideflip
    return collect_guideflip(root, launch)

def definition():
    return NativeMethod(provider=__name__ + ":definition",
                        manifest=Path(__file__).with_name("guideflip.json"),
                        run=run, collect=collect, validate_assets=validate_assets,
                        protocol=protocol, resources=resources, validate_dependencies=validate_dependencies)

def create_adapter():
    from trex.methods.adapters import create_adapter as build
    return build(definition())

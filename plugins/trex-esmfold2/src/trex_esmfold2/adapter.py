"""Lightweight metadata and validation; no model import at registration."""
from pathlib import Path
from functools import partial
import os
import re
import math
from trex.methods.catalog import NativeMethod

from .constants import *

def validate_assets(runtime, family):
    assets = runtime["assets"]
    overlay = runtime.get("design_source_overlay")
    if overlay is not None:
        from trex.methods.contracts import sha256
        path = Path(overlay).absolute()
        if family != "esmfold2_design" or not path.is_file() or assets.get(str(path)) != sha256(path):
            raise ValueError("Design overlay is not bound to the runtime asset manifest")
    expected_models = (["biohub/" + name for name in HERO_CRITICS + SCALING_CRITICS]
                       + ["biohub/ESMC-6B"] if family == "esmfold2_design"
                       else ["biohub/ESMFold2" + ("-Fast" if family.endswith("fast") else "")])
    models = runtime.get("models", {})
    if not set(expected_models) <= models.keys():
        raise ValueError("Full required model set is missing")
    # Folding also loads an ESM-C backbone and the CCD dictionary. They are scientific assets.
    if 'biohub/ESMC-6B' not in models:
        raise ValueError('Pinned ESMC-6B backbone is required')
    ccd = str(Path(runtime.get('ccd_path', '/missing')).absolute())
    if ccd not in assets or not Path(ccd).is_file():
        raise ValueError('Pinned CCD dictionary is required')
    cache = Path(runtime["hf_hub_cache"])
    for model_id, revision in models.items():
        if not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError("Model revisions must be immutable 40-character commits")
        folder = cache / ("models--" + model_id.replace("/", "--"))
        if (folder / "refs/main").read_text().strip() != revision:
            raise ValueError(f"Offline cache ref changed: {model_id}")
        snapshot = folder / "snapshots" / revision
        files = [p for p in snapshot.rglob("*") if p.is_file()]
        if not files or not any(p.suffix in {".safetensors", ".bin", ".pt"} for p in files):
            raise ValueError(f"Missing checkpoint weights: {model_id}")
        if any(str(p.absolute()) not in assets for p in files):
            raise ValueError(f"Snapshot contains files outside the hash manifest: {model_id}")

def protocol(runtime, family):
    return {"full_critic_ensemble": family == "esmfold2_design",
            **({"critic_contract": "trex.campaign-critic.v1"} if family != "esmfold2_design" else {}),
            "fold_settings": FOLD_PROTOCOL if family != "esmfold2_design" else "upstream_native",
            "guideflip_validation_protocol": None, "target_conditioning": "sequence"}

def launch_environment(root, runtime):
    return {"ESMCFOLD_CCD_PATH": runtime["ccd_path"],
            "HF_HUB_CACHE": runtime["hf_hub_cache"],
            "HUGGINGFACE_HUB_CACHE": runtime["hf_hub_cache"]}

def validate_environment(runtime):
    import esm
    if Path(esm.__file__).resolve().parent != Path(runtime["repo"]).resolve() / "esm":
        raise ValueError("Imported esm package differs from the pinned checkout")

def run(root, launch):
    from .native import run_fold, run_design
    (run_design if launch["family"] == "esmfold2_design" else run_fold)(root, launch)

#: Hotspot policy name, recorded verbatim on every ESMFold2-design assessment.
HOTSPOT_POLICY = "one_copy_per_repeated_target_chain_sequence"


def sequence_only_hotspots(launch):
    """The hotspot subset a sequence-only predictor can actually satisfy.

    ESMFold2-design conditions on sequence alone, so nothing in its input tells the
    interchangeable copies of a homo-oligomeric target apart and it is free to realise
    either handedness of the ring. A hotspot pair that spans two identical copies is
    therefore not one epitope: measured on real output for a homotrimer target
    (``A110`` + ``C70`` -> ``Y110`` + ``L374``), 2 of 4 live and 2 of 5 validation folds
    came out with those two positions 20.3-20.4 A apart in *different* clefts instead of
    the 8.2-8.7 A of the one configured cleft, so about half of the designs were
    optimised toward a non-existent two-cleft epitope.

    Keep the hotspots of the first chain that carries one inside each group of
    sequence-identical target chains and drop the hotspots on its other copies: one
    anchor that is always right beats a pair that is wrong half the time, and a single
    anchor cannot be self-inconsistent. The dropped tokens are returned so the launch
    record states exactly what was and was not conditioned on.

    This is a property of the input, not of a campaign: a target with no repeated chain
    sequence (every hetero-oligomer, every single-chain target) keeps every hotspot
    unchanged. Structure-conditioned families are untouched -- they read the launch
    manifest's ``hotspots_sequence``, which this never modifies.
    """
    mapped = list(launch.get("hotspots_sequence") or ())
    author = [str(token) for token in (launch.get("hotspots_author") or ())]
    target = launch.get("target") or {}
    entries = target.get("chains") or []
    if not mapped or len(author) != len(mapped) or len(entries) < 2:
        return mapped, []
    representative = {}
    group_of = {}
    for entry in entries:
        group_of[entry["chain"]] = representative.setdefault(entry["sequence"], entry["chain"])
    anchor, kept, dropped = {}, [], []
    for token, position in zip(author, mapped):
        group = group_of.get(token[:1])
        if group is None:  # an unmapped chain is a launch error elsewhere; never silently dropped here
            kept.append(position)
            continue
        chosen = anchor.setdefault(group, token[:1])
        if token[:1] == chosen:
            kept.append(position)
        else:
            # ``same_epitope_as_chain: "A"`` alone reads as "residue 70 of chain A",
            # which is a *different* cleft image from the retained A110. What is true
            # is only that chain A anchors this sequence group, and that this residue
            # is not conditioned on at all. The record states both.
            dropped.append({"hotspot_author": token, "hotspot_sequence": position,
                            "anchor_chain_of_sequence_group": chosen,
                            "residue_no_longer_conditioned": token,
                            "same_epitope_as_chain": chosen})
    return kept, dropped


LENGTH_CHOICE_FILE = "esmfold2_design_length.json"

def prepare(root, launch, family):
    """ESMFold2-design takes one exact binder length per launch.

    The controller's length policy resolves the resolved candidate ``binder_length`` inside
    native ∩ qualified ∩ campaign domains and passes it as the range (L, L); a range
    is refused here (never collapsed by a seeded/midpoint rule).
    """
    if family != "esmfold2_design":
        return {}
    from trex.campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on a removed or unknown value
    lower, upper = launch["length_range"]
    if lower != upper:
        raise ValueError(f"ESMFold2-design requires an exact binder length under campaign profiles; "
                         f"got range {lower}..{upper}")
    from trex.methods.contracts import write_json
    write_json(Path(root) / LENGTH_CHOICE_FILE, {
        "schema": "trex.esmfold2-design-length.v1", "binder_length": lower,
        "binder_length_choice": "exact_request", "length_range": [lower, upper],
        "rule": "One resolved candidate length per launch, validated by trex.length_policy"})
    return {"length_choice": LENGTH_CHOICE_FILE}

def _definition(family, provider):
    return NativeMethod(provider=provider, manifest=Path(__file__).with_name(family + ".json"),
                        run=run, validate_assets=partial(validate_assets, family=family),
                        protocol=partial(protocol, family=family), launch_environment=launch_environment,
                        validate_environment=validate_environment, prepare=partial(prepare, family=family))

def full_definition(): return _definition("esmfold2_full", __name__ + ":full_definition")
def fast_definition(): return _definition("esmfold2_fast", __name__ + ":fast_definition")
def design_definition(): return _definition("esmfold2_design", __name__ + ":design_definition")
def full():
    from trex.methods.adapters import create_adapter
    return create_adapter(full_definition())
def fast():
    from trex.methods.adapters import create_adapter
    return create_adapter(fast_definition())
def design():
    from trex.methods.adapters import create_adapter
    return create_adapter(design_definition())

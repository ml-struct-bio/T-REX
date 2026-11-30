"""Cumulative, bounded advisory-observation memory for the EvidenceSummary.

R (``complex_prediction``) and mouse observations run on a few requested designs only, so every
entry states exactly which design it describes: molecule key and binder-sequence hash,
the native final (design) ref, the canonical L row it accompanies (result ref,
evaluation key, L class), the frozen design pose / metric reference, the generating
family, the protocol (id, spec hash, seeds, models) and the receipt.

Two members, one rule:

``advisory_observation_summary``  per kind, per generating family: observation counts by
                                  status and, for R, the per-model aggregate verdicts, the
                                  number of supporting models and per predictor model the
                                  quartiles of the existing raw sample diagnostics. Whole ledger,
                                  bounded by kinds x families x (verdict values | models x fixed
                                  statistics).
``advisory_prediction_designs`` /          per design/protocol the latest result - the newest
``advisory_mouse_designs``        complete observation, else the newest record - with the key
                                  raw diagnostics. Separate windows per kind (16 designs
                                  each, ``DESIGN_WINDOW``), so mouse cannot push R out.

Everything here is advisory evidence for the LLM: never strict/SU, never a selector input,
never a planning barrier. Blinded observations and L receipts are left out exactly as in
``task_context`` (``trex.proton.blinding``). Numbers are copied from the immutable receipts,
never rounded.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

from ..identity import RecordRef, digest

SCHEMA = "trex.advisory-observation-memory.v1"
#: Alternate-pose AF2 observations (``canonical_L`` requests on another pose) are counted too.
KINDS = {"complex_prediction": "complex_prediction", 'mouse_refold': "mouse", "af2_refold": "alternate_pose_L"}
#: Display cap of the per-design windows, per kind.
DESIGN_WINDOW = 16
RULE = ("Advisory observations only (protocol-labelled predictions, counted per status and generating family; "
        "its results are in the newest-first observation view): never strict/SU, "
        "never canonical L, never a selector input; experimental endpoints unmeasured. Each design entry names the "
        "molecule, the design (native final) ref, the canonical L row (ref, evaluation_key, canonical_evaluation_class) it accompanies, "
        "the frozen design pose/metric reference, the generating family and the protocol (id, seeds, models). "
        "R verdicts use the configured r_pose_policy (pose-support rule; AF2 L by the AF2 pose gate); a model's "
        "aggregate is the majority of "
        "its valid seeds, else inconclusive (not counted; the entry then shows every model side by side); "
        "n_supporting_models counts the AF2 L gate plus each R model whose aggregate is support. Per-family counts "
        "cover the whole ledger; "
        "design lists keep the latest result per design and protocol, newest last, at most 16 entries per kind. "
        "R raw_diagnostics_by_model (per generating family x predictor model, over the latest result per design "
        "and protocol; raw diagnostics only, no thresholds, verdicts or support): n_designs = designs with at "
        "least one complete sample of the model; n_complete_samples = its complete samples (each Protenix native "
        "pose of a seed is one sample); for binder_ca_rmsd_after_target_fit_A (binder CA RMSD to the frozen design "
        "pose after the all-target CA fit, Angstrom), binder_plddt (predicted binder mean pLDDT, 0-100), "
        "contact_recovery (fraction of the frozen design pose's binder-target contacts recovered, Fnat; null, and "
        "so not counted in its n, when the prediction has no binder-target contact), binder_target_pair_iptm_max "
        "(largest binder-vs-target-chain pair ipTM over the target chains, from the predictor's pair_chains_iptm) "
        "and native_binder_iptm (the predictor's own binder chain ipTM; recorded by Protenix): n, median, p25 and "
        "p75 (inclusive linear interpolation) over the complete samples whose value is recorded (n 0: the model "
        "does not record that field).")
#: Existing raw R sample diagnostics summarized per generating family x predictor model.
RAW_DIAGNOSTIC_KEYS = ("binder_ca_rmsd_after_target_fit_A", "binder_plddt", "contact_recovery",
                       "binder_target_pair_iptm_max", "native_binder_iptm")
#: Snapshot payload keys of one observation record (ingest.context_entries uses the same row).
PAYLOAD_KEYS = ("observation_id", "kind", "protocol_id", "molecule_key", "status", "barrier_contract", "request_key",
                "input_ref", "evaluation_keys", "failure_reason", "failure_class", "receipt")
SAMPLE_KEYS = ("target_state", "predicted_interface_by_chain", "seed", "model", "mapping_status", "reason", "label", "support_verdict", "contact_recovery",
               "design_agreement_DockQ", "binder_ca_rmsd_after_target_fit_A", "binder_plddt",
               "native_iptm_all_chains", "binder_target_pair_iptm_max", "ca8_jaccard",
               "reference_binder_sequence_differs", "native_sample_index", "native_ptm",
               "native_binder_iptm", "native_binder_ptm", "native_binder_plddt_fraction",
               "native_binder_gpde_A", "native_binder_target_pair_iptm", "native_ranking_score", "native_has_clash")
L_POSE_KEYS = ("mapping_status", "reason", "binder_ca_rmsd_after_target_fit_A", "contact_recovery",
               "design_agreement_DockQ", "ca8_jaccard")


def receipt_body(record) -> dict | None:
    """Verified complete evidence, or explicitly partial target-panel evidence."""
    panel_partial = (record.get('protocol_id') == 'protenix_target_comparison'
                     and bool(record.get('partial_receipt')))
    receipt = record.get("receipt") or (record.get("partial_receipt") if panel_partial else {}) or {}
    if (record.get("status") != "complete" and not panel_partial) or not receipt.get("path"):
        return None
    path = Path(receipt["path"])
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(raw).hexdigest() != receipt.get("sha256"):
        return None
    return json.loads(raw)


def snapshot_row(record, body) -> dict:
    """The evidence-snapshot row of one observation record (one definition with ingest.context_entries)."""
    return {**{k: record.get(k) for k in PAYLOAD_KEYS}, "receipt_body": body,
            **({"partial_receipt": record["partial_receipt"]} if record.get("partial_receipt") else {})}


def snapshot_ref(origin, record, body) -> dict:
    return RecordRef(origin, "receipt", "observation:" + record["observation_id"],
                     digest(snapshot_row(record, body))).to_dict()


def _sequence_sha256(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest() if isinstance(sequence, str) else None


def _binder_sequence(frozen):
    identity = frozen.get("identity") or {}
    chain = (frozen.get("chain_map") or {}).get("binder_chain") or frozen.get("binder_chain")
    return (identity.get("chain_sequences") or {}).get(chain)


def _canonical_L(obligation, results_by_id):
    if obligation is None or not obligation.get("receipt_ref"):
        return {"status": "no_complete_canonical_L_or_withheld"}
    ref = obligation["receipt_ref"]
    row = results_by_id.get(ref.get("local_id"))
    out = {"status": "complete", "result_ref": ref, "evaluation_key": obligation.get("evaluation_key")}
    if row is not None:
        bins, metrics = row.bins or {}, row.metrics or {}
        out.update(canonical_evaluation_class=bins.get("canonical_evaluation_class"), metrics={k: metrics[k] for k in ("pLDDT", "iPAE", "binder_scRMSD",
                                                                                 "iptm") if k in metrics})
    return out


_IPSAE_CACHE: dict = {}


_KEY_CACHE: dict = {}


def _key_contact(artifacts, hotspots, cutoff, target_pdb=None):
    """Key contact of the stored canonical L prediction (verified file; computation cached).

    With the campaign target structure, the campaign hotspots are named in the
    prediction's numbering first (``residue_correspondence.translate_residue_tokens``); an unverifiable
    correspondence makes the key contact unavailable, never a contact read at another residue."""
    from . import r_pose
    if not hotspots:
        return None, None
    try:
        path, sha = Path(artifacts["pdb_path"]), artifacts["pdb_sha256"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("canonical L prediction changed")
        chains = json.loads(artifacts["af2_prediction_chains"])
        key = (sha, tuple(hotspots), cutoff, str(target_pdb or ""))
        if key not in _KEY_CACHE:
            tokens = list(hotspots)
            if target_pdb is not None:
                from ..af2_chain_identity import _numbered_chain_residues
                from ..residue_correspondence import UNRESOLVED_RESIDUE, translate_residue_tokens
                tokens = list(translate_residue_tokens(tokens, _numbered_chain_residues(Path(target_pdb)),
                                                       _numbered_chain_residues(path), chains["target_chains"]))
                unresolved = [t for t in tokens if t.startswith(UNRESOLVED_RESIDUE)]
                if unresolved:
                    raise ValueError(f"hotspot correspondence {', '.join(unresolved)}")
            _KEY_CACHE[key] = r_pose.key_contact(path, chains["target_chains"], chains["binder_chain"], tokens,
                                                 cutoff)
        return _KEY_CACHE[key], None
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"[:200]


def _af2_gate_inputs(L_row, gate, hotspots, target_pdb=None):
    """AF2 pose gate inputs from the stored canonical L artifacts (no new GPU work)."""
    from . import r_pose
    cutoff = gate["ipsae_pae_cutoff_A"]
    bins, metrics, artifacts = L_row.bins or {}, L_row.metrics or {}, L_row.artifacts or {}
    out = {"binder_plddt": metrics.get("pLDDT"), "iptm": metrics.get("iptm")}
    key, key_error = _key_contact(artifacts, list(hotspots or ()), gate["contact_cutoff_A"], target_pdb)
    out.update(key_contact=key, hotspots=list(hotspots or ()))
    if key_error:
        out["key_contact_unavailable"] = key_error
    # The archived binder_scRMSD is the target-frame C3-min value only on rows that also carry the
    # self-aligned diagnostic bin, the evidence the AF2 pose gate uses for the archive frame.
    if bins.get("af2_self_aligned_binder_rmsd_A") is not None:
        out.update(scRMSD_target_c3=metrics.get("binder_scRMSD"), scRMSD_frame="target_c3_min")
    else:
        out.update(scRMSD_target_c3=None, scRMSD_frame="unverified_archive_frame")
    path, sha = artifacts.get("af2_confidence_file"), artifacts.get("af2_confidence_sha256")
    try:
        raw = Path(path).read_bytes()   # verified on every read; only the computation is cached
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("canonical L confidence file changed")
        key = (sha, cutoff)
        if key not in _IPSAE_CACHE:
            import io
            import numpy as np
            with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
                _IPSAE_CACHE[key] = r_pose.ipsae_both(arrays["pae_A"], int(arrays["target_length"]), cutoff)
    except (OSError, TypeError, KeyError, ValueError) as exc:
        out["ipsae_unavailable"] = f"{type(exc).__name__}: {exc}"[:200]
        return out
    b2t, t2b, low = _IPSAE_CACHE[key]
    out.update(ipsae_b2t=b2t, ipsae_t2b=t2b, ipsae_min=low)
    return out


def _af2_support(policy, canonical_L, L_row, hotspots=(), target_pdb=None):
    """AF2 L as one support model: the AF2 pose gate (``r_pose.af2_gate``)."""
    from . import protocols, r_pose
    rule = policy.get("af2_support_rule")
    if rule is None:
        return {"rule": None, "verdict": "rule_not_configured"}
    if rule != r_pose.AF2_GATE_RULE:
        raise ValueError(f"Unknown af2_support_rule: {rule!r}")
    if canonical_L.get("status") != "complete" or L_row is None:
        return {"rule": rule, "verdict": "no_complete_canonical_L"}
    gate = protocols.r_pose_profile(policy["profile_id"])["af2_gate"]
    inputs = _af2_gate_inputs(L_row, gate, hotspots, target_pdb)
    missing = [k for k, ok in (("ipsae", "ipsae_min" in inputs),
                               ("scRMSD_frame", inputs["scRMSD_frame"] == "target_c3_min"),
                               ("key_contact", "key_contact_unavailable" not in inputs)) if not ok]
    if missing:   # an unreadable/unverified stored input is not a measured non-support
        return {"rule": rule, "verdict": "unavailable", "missing_inputs": missing, "inputs": inputs}
    # Gate of an original (kind=parent): pr = r, so parent_key_contact is its own L key contact.
    ok, fail = r_pose.af2_gate(gate, plddt=inputs["binder_plddt"], ipsae=inputs["ipsae_min"], iptm=inputs["iptm"],
                               scrmsd=inputs["scRMSD_target_c3"], key_contact=inputs["key_contact"],
                               parent_key_contact=str(inputs["key_contact"]) == "1")
    return {"rule": rule, "verdict": "support" if ok else "no_support", **({"fail": fail} if fail else {}),
            "canonical_evaluation_class": canonical_L.get("canonical_evaluation_class"), "inputs": inputs}


def _r_view(record, body, canonical_L, L_row=None, hotspots=(), target_pdb=None):
    frozen = record.get("frozen_input") or {}
    policy = frozen.get("r_pose_policy") or {}
    view = {"seeds": list(frozen.get("sample_seeds") or []),
            "models": list(frozen.get("sample_models") or ["esmfold2_full"]),
            "r_pose_policy": {k: policy.get(k) for k in ("profile_id", "per_model_aggregate", "af2_support_rule")}
            if policy else None}
    if body is None:
        return view
    if body.get('target_panel'):
        view.update(target_panel=body['target_panel'], comparison=body['comparison'],
                    state_failures=body.get('state_failures', {}))
    view["pose_support"] = body.get("pose_support")
    if body.get('native_confidence_definition'):
        view['native_confidence_definition'] = body['native_confidence_definition']
    view["samples"] = [{k: s[k] for k in SAMPLE_KEYS if s.get(k) is not None}
                       | ({"vs_canonical_pose": {k: s["vs_canonical_pose"][k] for k in L_POSE_KEYS
                                                   if k in s["vs_canonical_pose"]}}
                          if isinstance(s.get("vs_canonical_pose"), dict) else {})
                       for s in body.get("samples", [])]
    view["invalid_samples"] = sum(s.get("mapping_status") != "complete" for s in body.get("samples", []))
    support = body.get("support")
    if support:
        view["support"] = {"rule": support.get("rule"), "per_model_aggregate_rule": support.get("per_model_aggregate"),
                           "models": {m: {k: v for k, v in entry.items() if k != "samples"}
                                      for m, entry in support.get("models", {}).items()}}
        af2 = _af2_support(policy, canonical_L, L_row, hotspots, target_pdb)
        verdicts = {"canonical_af2": af2["verdict"], **{m: e.get("aggregate") for m, e in support.get("models", {}).items()}}
        view["consistency"] = {
            "models": verdicts, "canonical_af2": af2,
            "n_supporting_models": sum(v == "support" for v in verdicts.values()),
            "n_models_with_verdict": sum(v in {"support", "no_support"} for v in verdicts.values()),
            "boltz2": "observed" if "boltz2" in verdicts else "not_observed_in_this_receipt",
            "min_supporting_models": support.get("min_supporting_models"),
            "meaning": "Agreement of independent predictors with the frozen design pose (pose-support rule); "
                       "advisory, not binding, not strict/SU."}
        inconclusive = sorted(m for m, e in support.get("models", {}).items() if e.get("aggregate") == "inconclusive")
        if inconclusive:
            view["consistency"]["side_by_side"] = _side_by_side(body, support, canonical_L, af2, inconclusive)
    return view


#: Pose metrics shown beside each seed's support values when a model is inconclusive.
SIDE_KEYS = ("binder_ca_rmsd_after_target_fit_A", "contact_recovery", "design_agreement_DockQ")


def _side_by_side(body, support, canonical_L, af2, inconclusive):
    """An inconclusive model (no majority of valid seeds) is shown with every
    other model's result for the same design - AF2 L, ESMFold2 full, ESMFold2 Fast - per seed."""
    samples = {(s.get("model") or "esmfold2_full", s.get("seed")): s for s in body.get("samples", [])}
    models = {"canonical_af2": {"verdict": af2["verdict"], "rule": af2.get("rule"), "fail": af2.get("fail"),
                        "gate_inputs": af2.get("inputs"), "canonical_evaluation_class": canonical_L.get("canonical_evaluation_class"),
                        "metrics": canonical_L.get("metrics"), "result_ref": canonical_L.get("result_ref")}}
    for model, entry in support.get("models", {}).items():
        per_seed = []
        for verdict in entry.get("samples", []):
            sample = samples.get((model, verdict.get("seed")), {})
            row = {"seed": verdict.get("seed"), "verdict": verdict.get("verdict"), **(verdict.get("values") or {}),
                   **{k: sample[k] for k in SIDE_KEYS if sample.get(k) is not None}}
            if verdict.get("verdict") == "invalid":
                row["reason"] = sample.get("reason") or sample.get("mapping_status")
            per_seed.append(row)
        models[model] = {k: entry.get(k) for k in ("aggregate", "inconclusive_reason", "n_support", "n_valid",
                                                   "n_planned") if entry.get(k) is not None} | {"per_seed": per_seed}
    return {"inconclusive_models": inconclusive,
            "meaning": "No majority of valid seeds for these models: not support, not "
                       "non-support, not counted; judge from cross-model consistency of the results below.",
            "models": models}


def _entry(origin, record, body, results_by_id, L_by_source, hotspots=(), target_pdb=None):
    frozen = record.get("frozen_input") or {}
    source = frozen.get("source_ref") or {}
    native = results_by_id.get(source.get("local_id"))
    sequence = _binder_sequence(frozen)
    canonical_L = _canonical_L(L_by_source.get(digest(source)) if source else None, results_by_id)
    reference = frozen.get("reference_identity") or {}
    entry = {"observation_id": record["observation_id"], "kind": record["kind"],
             "protocol_id": record.get("protocol_id"), "protocol_spec_sha256": record.get("protocol_spec_sha256"),
             "status": record.get("status"), "failure_reason": record.get("failure_reason"),
             "molecule_key": record.get("molecule_key"), "binder_sequence_sha256": _sequence_sha256(sequence),
             "binder_length": len(sequence) if isinstance(sequence, str) else None,
             "design_ref": source or None,
             "requested_input": ("design_ref" if record.get("input_ref") == source
                                 else "af2_refold.result_ref" if record.get("input_ref") == canonical_L.get("result_ref")
                                 else record.get("input_ref")),
             "generating_family": native.method_family if native is not None else None,
             "af2_refold": canonical_L,
             "design_pose": {"input_pose_sha256": frozen.get("pose_sha256"),
                             "metric_reference_pose_sha256": reference.get("pose_sha256"),
                             "reference_is_input_pose": (frozen.get("pose_sha256") == reference.get("pose_sha256")
                                                         if reference else None)},
             "requests": [{**{k: q.get(k) for k in ("decision_id", "request_id", "hypothesis_id")},
                           **({"hypothesis_ref": q["hypothesis_ref"]} if "hypothesis_ref" in q else {})}
                          for q in record.get("requests", [])],
             "n_evaluation_keys": len(record.get("evaluation_keys") or []),
             "detail_ref": snapshot_ref(origin, record, body),
             "detail_meaning": "observation receipt (exact evaluation keys, every sample) in task_context.detail_refs"}
    if record["kind"] == "complex_prediction":
        L_row = results_by_id.get((canonical_L.get("result_ref") or {}).get("local_id"))
        entry["complex_prediction"] = _r_view(record, body, canonical_L, L_row, hotspots, target_pdb)
    elif record["kind"] == 'mouse_refold' and body is not None:
        entry["mouse"] = {**mouse_metrics_view(body), "endpoint_pH": body.get("endpoint_pH"),
                          "cross_reactivity": body.get("cross_reactivity")}
    return entry


#: Presentation names of the stored mouse metrics (the receipt keeps its keys). RMSD_A is
#: the canonical axis value, named by the receipt's RMSD definition; target_frame_RMSD_A is the
#: ColabDesign native-aligned binder CA RMSD, an audit diagnostic only.
MOUSE_RMSD_NAMES = {"binder_cofold_self_aligned_CA_RMSD_A": "binder_scRMSD_binder_aligned_A"}
MOUSE_METRIC_NAMES = {"RMSD_A": "binder_scRMSD_C3min_A",
                      "target_frame_RMSD_A": "native_fixed_chain_RMSD_A_diagnostic"}
NATIVE_RMSD_DEFINITION = ("AF2 (ColabDesign) native-aligned frame, binder CA RMSD to the input pose, no C3 "
                          "minimum; audit diagnostic, not an axis")


def mouse_rmsd_definition(body) -> str | None:
    """A mouse receipt's RMSD definition: as recorded, else that of its axes profile or protocol."""
    if body.get("rmsd_definition"):
        return body["rmsd_definition"]
    from ..campaign_profiles import rmsd_definition
    from . import protocols
    profile = body.get("axes_profile")
    try:
        if profile is None and body.get("protocol_id"):
            profile = protocols.spec(body["protocol_id"]).get("axes_profile")
        return rmsd_definition(profile) if profile else None
    except ValueError:
        return None


def mouse_metrics_view(body) -> dict:
    """Mouse metrics under self-describing names, with units and definitions from the stored record."""
    metrics = body.get("metrics") or {}
    units = body.get("metric_units") or {}
    definition = mouse_rmsd_definition(body)
    # Without a recorded definition the stored key stays; a definition is never assumed.
    names = {**MOUSE_METRIC_NAMES, "RMSD_A": MOUSE_RMSD_NAMES.get(definition, "RMSD_A")}
    out = {names.get(k, k): v for k, v in metrics.items()}
    shown_units = {names.get(k, k): v for k, v in units.items() if k in metrics}
    if "target_frame_RMSD_A" in metrics and "RMSD_A" in units:
        shown_units[names["target_frame_RMSD_A"]] = units["RMSD_A"]
    definitions = {}
    if "RMSD_A" in metrics and definition:
        definitions[names["RMSD_A"]] = definition
    if "target_frame_RMSD_A" in metrics:
        definitions[names["target_frame_RMSD_A"]] = NATIVE_RMSD_DEFINITION
    view = {"metrics": out}
    if shown_units:
        view["metric_units"] = shown_units
    if definitions:
        view["metric_definitions"] = definitions
    return view


def _bump(counter, key):
    counter[key] = counter.get(key, 0) + 1


def _quartiles(values) -> dict:
    """n, median, p25, p75 (inclusive linear interpolation) of the recorded finite values; never rounded."""
    vals = sorted(v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v))
    if not vals:
        return {"n": 0}
    if len(vals) == 1:
        return {"n": 1, "median": vals[0], "p25": vals[0], "p75": vals[0]}
    p25, _, p75 = statistics.quantiles(vals, n=4, method="inclusive")
    return {"n": len(vals), "median": statistics.median(vals), "p25": p25, "p75": p75}


def _raw_diagnostics(entries) -> dict:
    """Per predictor model, n_designs, n_complete_samples and quartiles of RAW_DIAGNOSTIC_KEYS."""
    pools = {}
    for entry in entries:
        if (entry.get('complex_prediction') or {}).get('target_panel'):
            continue  # Target states remain separate in their comparison, never pooled with on-target R.
        for sample in (entry.get("complex_prediction") or {}).get("samples") or []:
            if sample.get("mapping_status") != "complete":
                continue
            pool = pools.setdefault(sample.get("model") or "esmfold2_full", {"designs": set(), "samples": []})
            pool["designs"].add(entry.get("molecule_key"))
            pool["samples"].append(sample)
    return {model: {"n_designs": len(pool["designs"]), "n_complete_samples": len(pool["samples"]),
                    **{key: _quartiles(s.get(key) for s in pool["samples"]) for key in RAW_DIAGNOSTIC_KEYS}}
            for model, pool in sorted(pools.items())}


def row_view(entry) -> dict:
    """One design entry in the compact form shown on its input row (``input_rows[*].advisory``).

    Values are copied from the entry; every sample and the side-by-side view stay in the
    receipt, one lookup away under ``detail_ref``.
    """
    if entry.get('kind') == 'goal_diagnostics':
        out = {key: entry[key] for key in ('kind', 'status', 'metrics', 'protocol_sha256', 'pose_source',
               'failure_reason', 'histidine_sidechains_missing') if key in entry}
        if 'propka' in entry:
            out['propka'] = {key: value for key, value in entry['propka'].items() if key != 'groups'}
        out['detail_ref'] = entry.get('detail_ref')
        return out
    out = {"kind": entry["kind"], "protocol_id": entry.get("protocol_id"), "status": entry.get("status")}
    if entry.get("failure_reason"):
        out["failure_reason"] = entry["failure_reason"]
    r = entry.get("complex_prediction")
    if r is not None and r.get('target_panel'):
        out.update(target_panel=r['target_panel'], comparison=r['comparison'],
                   state_failures=r.get('state_failures', {}))
    if r is not None and "pose_support" in r:
        out.update(pose_support=r["pose_support"], invalid_samples=r.get("invalid_samples"))
        consistency = r.get("consistency")
        if consistency:
            out.update(model_verdicts=consistency.get("models"),
                       n_supporting_models=consistency.get("n_supporting_models"),
                       n_models_with_verdict=consistency.get("n_models_with_verdict"))
            if consistency.get("side_by_side"):
                out["inconclusive_models"] = consistency["side_by_side"].get("inconclusive_models")
    mouse = entry.get("mouse")
    if mouse is not None:
        out.update(metrics=mouse.get("metrics"), cross_reactivity=mouse.get("cross_reactivity"))
    out["detail_ref"] = entry.get("detail_ref")
    return out


def build(state, results_by_id, *, origin=None, hotspots=(), rows=False, target_pdb=None) -> dict:
    """``{advisory_observation_summary, advisory_prediction_designs, advisory_mouse_designs}`` (EvidenceSummary fields).

    ``rows=True`` adds ``advisory_by_ref`` (not an EvidenceSummary field): every design's latest
    result per protocol, not windowed, in the ``row_view`` form, keyed by the design (native final)
    and canonical L result ids, for ``campaign_runtime.project`` to put on the input rows.
    """
    from ..proton import blinding
    origin = origin or state.get("archive_id")
    current = blinding.view(state)
    visible = blinding.visible_observation_state(state, current)
    redacted = blinding.redacted_state(state, current)
    L_by_source = {digest(o["source_ref"]): o for o in (redacted.get("obligations") or {}).values()
                   if o.get("status") == "complete" and o.get("receipt_ref") and o.get("source_ref")}
    records = sorted((r for r in (visible.get("advisory_observations") or {}).values() if r.get("kind") in KINDS),
                     key=lambda r: (r.get("queued_at") or 0, r["observation_id"]))
    order = {r["observation_id"]: i for i, r in enumerate(records)}
    summary = {"schema": SCHEMA, "rule": RULE, "window_per_kind": DESIGN_WINDOW, "kinds": {}}
    designs = {kind: {} for kind in KINDS}
    for record in records:
        body = receipt_body(record)
        entry = _entry(origin, record, body, results_by_id, L_by_source, hotspots, target_pdb)
        kind = record["kind"]
        block = summary["kinds"].setdefault(kind, {"observations": 0, "by_status": {}, "by_generating_family": {}})
        block["observations"] += 1
        _bump(block["by_status"], record.get("status"))
        family = entry["generating_family"] or "unrecorded"
        fam = block["by_generating_family"].setdefault(family, {"observations": 0, "by_status": {}, "molecules": []})
        fam["observations"] += 1
        _bump(fam["by_status"], record.get("status"))
        if record.get("molecule_key") not in fam["molecules"]:
            fam["molecules"].append(record.get("molecule_key"))
        design_protocol = (record.get("molecule_key"), record.get("protocol_id"))
        latest = designs[kind].get(design_protocol)
        if latest is None or record.get("status") == "complete" or latest["status"] != "complete":
            designs[kind][design_protocol] = entry
    for kind, by_molecule in designs.items():
        block = summary["kinds"].get(kind)
        if block is None:
            continue
        for fam in block["by_generating_family"].values():
            fam["designs"] = len(fam.pop("molecules"))
        if kind != "complex_prediction":
            continue
        by_family = {}
        for entry in by_molecule.values():
            by_family.setdefault(entry["generating_family"] or "unrecorded", []).append(entry)
        for family, entries in by_family.items():
            raw = _raw_diagnostics(entries)
            if raw:
                block["by_generating_family"][family]["raw_diagnostics_by_model"] = raw
        for entry in by_molecule.values():  # latest result per design/protocol, not independent molecule votes
            fam = block["by_generating_family"][entry["generating_family"] or "unrecorded"]
            consistency = (entry.get("complex_prediction") or {}).get("consistency")
            if consistency is None:
                _bump(fam.setdefault("designs_without_support_verdicts", {}), entry["status"])
                continue
            per_model = fam.setdefault("per_model_aggregate", {})
            for model, verdict in consistency["models"].items():
                _bump(per_model.setdefault(model, {}), verdict)
            _bump(fam.setdefault("n_supporting_models", {}), str(consistency["n_supporting_models"]))
    out = {"advisory_observation_summary": summary}
    for kind, name in (("complex_prediction", "advisory_prediction_designs"), ('mouse_refold', "advisory_mouse_designs")):
        latest = sorted(designs[kind].values(), key=lambda e: order[e["observation_id"]])
        shown = latest[-DESIGN_WINDOW:]
        out[name] = {"items": shown, "shown": len(shown), "total": len(latest), "omitted": len(latest) - len(shown),
                     "order": "oldest_first_newest_last",
                     "selection": f"latest result per design and protocol, newest {DESIGN_WINDOW} entries",
                     "meaning": "Advisory; not strict/SU or canonical L; experimental endpoints unmeasured."}
    if rows:
        by_ref = {}
        for kind in ("complex_prediction", 'mouse_refold'):
            for entry in sorted(designs[kind].values(), key=lambda e: order[e["observation_id"]]):
                view = row_view(entry)
                ids = {(entry.get("design_ref") or {}).get("local_id"),
                       ((entry.get("af2_refold") or {}).get("result_ref") or {}).get("local_id")} - {None}
                for local_id in sorted(ids):
                    by_ref.setdefault(local_id, []).append(view)
        out["advisory_by_ref"] = by_ref
    return out


__all__ = ["DESIGN_WINDOW", "KINDS", "RULE", "SCHEMA", "build", "receipt_body", "snapshot_ref", "snapshot_row"]

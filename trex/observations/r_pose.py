"""R observation pose diagnostics, labels and selector categories.

Each predicted sample (target chains + binder) is compared with the FROZEN design
pose of the molecule (never an L/R prediction). Chain policy
``prepared_chain_identity_v1``: each predicted target chain is matched to the reference
chain of the same prepared label; the binder CA RMSD is measured after the all-target
CA fit. All fits are recorded.

Raw diagnostics (always): contact recovery (Fnat of design contacts at 5 A heavy
atoms), predicted contact count, shared design-interface target residues,
design_agreement_DockQ (Fnat, iRMS on 10 A interface backbone, LRMS on binder
backbone after target backbone fit), binder CA RMSD after all-target CA fit,
binder pLDDT (explicit 0-1 x 100 adapter), binder-vs-target chain-pair ipTM
per target chain (``binder_target_pair_iptm``; the global all-chain ipTM of a
multichain complex includes target-target interfaces and is kept only as
``native_iptm_all_chains``), pTM, fixed-design-interface contact PAE and
predicted-contact PAE with coverage. No contact is ``predicted_contact_count=0``
with null contact metrics, never a good score.

Labels need an explicit pose profile; categories additionally need that profile's
qualification (frozen ``r_pose_policy_id``). Otherwise ``pose_support`` is
``inconclusive_or_unavailable`` and only raw diagnostics are reported.

One definition: :func:`label_category` (unanimous selector category
of all planned samples, independent of qualification) and :func:`r_support`
(category + qualification -> ``pose_support``) are used by ingestion, the receipt,
and the LLM view alike.

Redesign children: the frozen design pose is the pose the child was
designed on (the canonical L metric reference, e.g. the parent backbone of a
ProteinMPNN child). The default reference of a same-backbone redesign is
the parent's frozen design backbone, never the child's own evaluation; contacts,
DockQ, binder RMSD and the CA-8 A Jaccard are all measured against those frozen
coordinates (atoms as frozen), so a variant is measured against its root
parent's design complex. As in the canonical L evaluator (``af2_observation.save_observation``:
positions must correspond, the target sequence must be identical, the binder residue
identities may differ), the reference binder is mapped by residue index and must have
the predicted binder's length; a differing reference binder sequence is recorded
(``reference_binder_sequence_differs``), never a mapping failure. The predicted binder
must still be exactly the requested sequence.

Support policy: ``design_pose_support_v1`` is the ESMFold2 support model
per sample (:func:`support_verdict`,
:func:`support_summary`); it defines no pose labels, so ``pose_support`` keeps its
label/qualification semantics above.
"""
from __future__ import annotations

import numpy as np

from .structure import (BACKBONE, StructureMappingError, kabsch, read_chains, residue_contacts,
                        rmsd, sequence)

CATEGORY = {"design_consistent": "support", "relocated": "pose_disagreement",
            "same_region_pose_disagreement": "pose_disagreement", "no_contacts": "pose_disagreement",
            "low_binder_confidence": "inconclusive", "invalid/mapping_incomplete": "inconclusive"}
SUPPORT_VALUES = {"support": "design_consistent", "pose_disagreement": "pose_disagreement",
                  "inconclusive": "inconclusive_or_unavailable"}
DEFAULT_SUPPORT = "inconclusive_or_unavailable"
NO_PROFILE = "no_r_pose_profile_selected_raw_diagnostics_only"
#: The design-pose support rule (bundle ``r_pose_profiles.design_pose_support_v1``).
SUPPORT_RULE = "design_pose_support_v1"
SUPPORT_POLICY_NO_LABELS = "support_policy_defines_no_pose_labels"
#: Diagnostic key of each support metric.
SUPPORT_METRICS = {"iptm_min": "native_iptm_all_chains", "binder_plddt_min": "binder_plddt",
                   "ca8_jaccard_min": "ca8_jaccard"}
#: Per-model aggregate over the seeds.
PER_MODEL_AGGREGATES = ("majority_of_valid_seeds",)
#: R predictor checkpoints (plugin families of trex_esmfold2; a checkpoint, not an execution mode).
R_MODELS = ("esmfold2_full", "esmfold2_fast")
DEFAULT_R_MODELS = ("esmfold2_full",)
PAIR_IPTM_DEFINITION = ("ESMFold2 pair_chains_iptm[i, j]: mean expected TM term over residue pairs with i the "
                        "aligned chain and j the scored chain (token/asym order A,B,C then binder); per target "
                        "protomer (reference label under the selected chain permutation): binder-aligned, "
                        "target-aligned and their mean; max = largest mean over protomers")


def _complex(path, chain_map, binder_chain, campaign, sequences, *, binder_by_index=False):
    """Target chains must match exactly; the binder too, unless ``binder_by_index`` (frozen design
    pose of a redesign child: residue-index correspondence, equal length required)."""
    chains = read_chains(path)
    targets = {}
    for chain in campaign:
        source = chain_map[chain]
        if source not in chains or sequence(chains[source]) != sequences[chain]:
            raise StructureMappingError(f"Target chain {chain} missing or changed in {path}")
        targets[chain] = chains[source]
    if binder_chain not in chains:
        raise StructureMappingError("Binder chain missing or changed")
    binder = chains[binder_chain]
    if sequence(binder) != sequences["binder"]:
        if not binder_by_index:
            raise StructureMappingError("Binder chain missing or changed")
        if len(binder) != len(sequences["binder"]):
            raise StructureMappingError(
                f"Reference binder length {len(binder)} differs from the predicted binder length "
                f"{len(sequences['binder'])}; residue-index correspondence is impossible")
    return targets, binder


def _atoms(residues, names, partner=None):
    out = []
    for index, residue in enumerate(residues):
        for name in names:
            if name not in residue.atoms or (partner is not None and name not in partner[index].atoms):
                raise StructureMappingError(f"Backbone atom {name} missing")
            out.append(residue.atoms[name])
    return np.asarray(out)


def _ca(residues):
    return np.asarray([r.ca for r in residues])


#: CA-CA cutoff (A) of the ``ca8_jaccard`` target-site Jaccard.
CA_JACCARD_A = 8.0


def ca_site_jaccard(pred_t, pred_b, ref_t, ref_b, perm, campaign, cutoff=CA_JACCARD_A) -> float:
    """CA-8 A target-site Jaccard of a prediction against the frozen design pose.

    Jaccard of the target residues (whole trimer, reference labels under the selected chain
    permutation) whose CA lies within ``cutoff`` (inclusive) of any binder CA, prediction vs
    frozen design pose; 0.0 when both sets are empty. Target chains are sequence-checked, so
    every residue is common to both (residue keys are intersected).
    """
    def site(targets, binder, label):
        b = _ca(binder)
        out = set()
        for chain in campaign:
            d = np.linalg.norm(_ca(targets[chain])[:, None] - b[None], axis=-1)
            out.update((label[chain], int(j)) for j in np.flatnonzero((d <= cutoff).any(1)))
        return out
    a, b = site(pred_t, pred_b, perm), site(ref_t, ref_b, {c: c for c in campaign})
    return len(a & b) / len(a | b) if (a | b) else 0.0


def sample_diagnostics(*, prediction, reference, campaign, prediction_binder, reference_map, reference_binder,
                       sequences, confidence=None, contact_A=5.0, interface_A=10.0,
                       chain_policy="prepared_chain_identity_v1") -> dict:
    """Raw pose diagnostics of one predicted sample against the frozen design pose."""
    ref_t, ref_b = _complex(reference, reference_map, reference_binder, campaign, sequences, binder_by_index=True)
    pred_t, pred_b = _complex(prediction, {c: c for c in campaign}, prediction_binder, campaign, sequences)
    if chain_policy not in {"prepared_chain_identity_v1"}:
        raise StructureMappingError(f"Unknown pose chain policy: {chain_policy}")
    permutations = [{c: c for c in campaign}]
    fits = []
    for perm in permutations:  # predicted chain -> reference chain
        mobile = np.concatenate([_ca(pred_t[p]) for p in campaign])
        fixed = np.concatenate([_ca(ref_t[perm[p]]) for p in campaign])
        rotation, translation, target_rmsd = kabsch(mobile, fixed)
        binder_rmsd = rmsd(_ca(pred_b) @ rotation + translation, _ca(ref_b))
        fits.append({"pred_to_ref": perm, "target_ca_rmsd_A": target_rmsd, "binder_ca_rmsd_A": binder_rmsd,
                     "_r": rotation, "_t": translation})
    best = min(fits, key=lambda f: (f["target_ca_rmsd_A"], [f["pred_to_ref"][c] for c in campaign]))
    assignments = [best["pred_to_ref"]]
    orbit = [tuple(o[c] for c in campaign) for o in assignments]
    candidates = [f for f in fits if tuple(f["pred_to_ref"][c] for c in campaign) in orbit]
    chosen = min(candidates, key=lambda f: (f["binder_ca_rmsd_A"], [f["pred_to_ref"][c] for c in campaign]))
    perm = chosen["pred_to_ref"]
    inverse = {r: p for p, r in perm.items()}
    # Contacts in reference labels: (binder residue index, reference chain, residue index).
    design = {(i, c, j) for c in campaign for i, j in residue_contacts(ref_b, ref_t[c], contact_A)}
    predicted = {(i, perm[p], j) for p in campaign for i, j in residue_contacts(pred_b, pred_t[p], contact_A)}
    if not design:
        raise StructureMappingError("Frozen design pose has no binder-target contact")
    shared = design & predicted
    design_sites, predicted_sites = {(c, j) for _, c, j in design}, {(c, j) for _, c, j in predicted}
    # DockQ-style components against the design pose (backbone atoms).
    ref_tbb = np.concatenate([_atoms(ref_t[c], BACKBONE, pred_t[inverse[c]]) for c in campaign])
    pred_tbb = np.concatenate([_atoms(pred_t[inverse[c]], BACKBONE, ref_t[c]) for c in campaign])
    rotation, translation, _ = kabsch(pred_tbb, ref_tbb)
    lrms = rmsd(_atoms(pred_b, BACKBONE, ref_b) @ rotation + translation, _atoms(ref_b, BACKBONE, pred_b))
    near = {(i, c, j) for c in campaign for i, j in residue_contacts(ref_b, ref_t[c], interface_A)}
    binder_idx = sorted({i for i, _, _ in near})
    target_idx = sorted({(c, j) for _, c, j in near})
    ref_i = np.concatenate([_atoms([ref_b[i] for i in binder_idx], BACKBONE),
                            _atoms([ref_t[c][j] for c, j in target_idx], BACKBONE)])
    pred_i = np.concatenate([_atoms([pred_b[i] for i in binder_idx], BACKBONE),
                             _atoms([pred_t[inverse[c]][j] for c, j in target_idx], BACKBONE)])
    _, _, irms = kabsch(pred_i, ref_i)
    fnat = len(shared) / len(design)
    dockq = (fnat + 1 / (1 + (irms / 1.5) ** 2) + 1 / (1 + (lrms / 8.5) ** 2)) / 3
    out = {"mapping_status": "complete",
           "chain_permutation": {"best_target_fit": {k: best["pred_to_ref"][k] for k in campaign},
                                 "selected": dict(perm), "orbit": [list(o) for o in orbit],
                                 "fits": [{"pred_to_ref": f["pred_to_ref"], "target_ca_rmsd_A": f["target_ca_rmsd_A"],
                                           "binder_ca_rmsd_A": f["binder_ca_rmsd_A"]} for f in fits]},
           "target_ca_rmsd_A": chosen["target_ca_rmsd_A"], "binder_ca_rmsd_after_target_fit_A": chosen["binder_ca_rmsd_A"],
           "design_contact_pairs": len(design), "predicted_contact_count": len(predicted),
           "contact_recovery": fnat, "shared_interface_target_residues": len(design_sites & predicted_sites),
           "design_interface_target_residues": len(design_sites), "predicted_interface_target_residues": len(predicted_sites),
           "design_agreement_DockQ": dockq, "DockQ_components": {"Fnat": fnat, "iRMS_A": irms, "LRMS_A": lrms},
           "definitions": {"contact_heavy_atom_A": contact_A, "interface_residue_A": interface_A,
                           "dockq_reference": "frozen design pose (not a known native complex)",
                           "ca8_jaccard": "CA-CA <= 8 A target sites, Jaccard vs the frozen design pose",
                           "reference_binder": "residue-index correspondence, equal length; design contacts use the "
                                               "frozen design pose atoms"},
           "ca8_jaccard": ca_site_jaccard(pred_t, pred_b, ref_t, ref_b, perm, campaign),
           "reference_binder_sequence_differs": sequence(ref_b) != sequences["binder"]}
    if out["reference_binder_sequence_differs"]:
        out["reference_binder_sequence"] = sequence(ref_b)
    if not predicted:
        out.update(contact_recovery=None, design_agreement_DockQ=None,
                   no_contact_note="predicted_contact_count=0; contact metrics null, not a favorable score")
    if confidence is not None:
        out.update(_confidence(confidence, pred_t, pred_b, campaign, perm, design, predicted))
    if chain_policy == "prepared_chain_identity_v1":
        out["definitions"]["chain_policy"] = chain_policy
        out["definitions"]["symmetry"] = "Prepared chain correspondence; no inferred symmetry or chain permutation"
        if out.get("binder_target_pair_iptm") is not None:
            out["binder_target_pair_iptm_definition"] = (
                "ESMFold2 pair_chains_iptm in prepared target-chain order then binder; "
                "per-target-chain aligned/scored directions and their mean")
    return out


def _confidence(confidence, pred_t, pred_b, campaign, perm, design, predicted):
    plddt = np.asarray(confidence["plddt_fraction"], dtype=np.float64)
    pae = np.asarray(confidence["pae"], dtype=np.float64)
    lengths = [len(pred_t[c]) for c in campaign]
    n = sum(lengths) + len(pred_b)
    if plddt.shape != (n,) or pae.shape != (n, n) or not np.isfinite(plddt).all() or not np.isfinite(pae).all():
        raise StructureMappingError("Confidence arrays do not match the A,B,C,D token order")
    if ((plddt < 0) | (plddt > 1)).any():
        raise StructureMappingError("Predictor pLDDT must be residue fractions (0-1)")
    offsets = dict(zip(campaign, np.cumsum([0, *lengths[:-1]]).tolist()))
    binder0 = sum(lengths)
    inverse = {r: p for p, r in perm.items()}
    symmetric = (pae + pae.T) / 2

    def mean_pae(pairs):
        values = [symmetric[binder0 + i, offsets[inverse[c]] + j] for i, c, j in pairs]
        return (float(np.mean(values)) if values else None), len(values)
    design_pae, design_n = mean_pae(sorted(design))
    predicted_pae, predicted_n = mean_pae(sorted(predicted))
    out = {"binder_plddt": float(plddt[binder0:].mean() * 100.0),
           "plddt_unit_adapter": "boltz2_fraction_x100" if confidence.get("predictor") == "boltz2" else "esmfold2_fraction_x100",
           "design_interface_contact_pae_A": design_pae, "design_interface_contact_pae_coverage": design_n / len(design),
           "predicted_contact_pae_A": predicted_pae, "predicted_contact_pae_pairs": predicted_n}
    if str(confidence.get('predictor', '')).startswith('protenix'):
        out['plddt_unit_adapter'] = 'protenix_atom_to_residue_mean_fraction_x100'
    out.update(_pair_iptm(confidence.get("pair_chains_iptm"), campaign, perm))
    if confidence.get("iptm") is not None:
        # Global ipTM of the whole A,B,C,D complex: max over residues of the mean
        # inter-chain TM term, dominated by the trimer interfaces (not binder-specific).
        out["native_iptm_all_chains"] = float(confidence["iptm"])
    if confidence.get("ptm") is not None:
        out["native_ptm"] = float(confidence["ptm"])
    return out


def _pair_iptm(pair, campaign, perm) -> dict:
    """Binder-vs-target chain-pair ipTM per protomer, from ESMFold2 ``pair_chains_iptm``."""
    if pair is None:
        return {"binder_target_pair_iptm": None, "binder_target_pair_iptm_max": None,
                "binder_target_pair_iptm_status": "unavailable_pair_chains_iptm_not_saved"}
    matrix = np.asarray(pair, dtype=np.float64)
    n = len(campaign) + 1
    if matrix.shape != (n, n) or not np.isfinite(matrix).all() or ((matrix < 0) | (matrix > 1)).any():
        raise StructureMappingError("pair_chains_iptm must be a finite 0-1 matrix over the A,B,C,D chain order")
    binder = len(campaign)
    per = {}
    for index, chain in enumerate(campaign):  # predicted chain at token/asym position ``index``
        binder_rows, target_rows = float(matrix[binder, index]), float(matrix[index, binder])
        per[perm[chain]] = {"binder_aligned": binder_rows, "target_aligned": target_rows,
                            "mean": (binder_rows + target_rows) / 2}
    return {"binder_target_pair_iptm": dict(sorted(per.items())),
            "binder_target_pair_iptm_max": max(v["mean"] for v in per.values()),
            "binder_target_pair_iptm_status": "measured", "binder_target_pair_iptm_definition": PAIR_IPTM_DEFINITION}


def label(diagnostics: dict, profile: dict | None) -> str | None:
    """Pose label under an explicit profile; None without one."""
    if diagnostics.get("mapping_status") != "complete":
        return "invalid/mapping_incomplete"
    if profile is None or profile.get("rule") == SUPPORT_RULE:
        return None
    floor = profile.get("binder_plddt_min")
    if floor is not None and diagnostics.get("binder_plddt") is not None and diagnostics["binder_plddt"] < floor:
        return "low_binder_confidence"
    if diagnostics["predicted_contact_count"] == 0:
        return "no_contacts"
    if (diagnostics["contact_recovery"] >= profile["contact_recovery_min"]
            and diagnostics["design_agreement_DockQ"] >= profile["design_agreement_DockQ_min"]):
        return "design_consistent"
    return "same_region_pose_disagreement" if diagnostics["shared_interface_target_residues"] > 0 else "relocated"


def label_category(labels: list, *, planned: int, complete: int) -> tuple[str, str | None]:
    """``unanimous_all_planned_samples_v1`` category of one R observation, before qualification.

    Every planned sample present and complete, labelled under the frozen pose
    profile, all labels of one selector category -> that category; otherwise
    ``inconclusive`` with the reason. Invalid or missing samples are never a
    biological disagreement. The single rule used at ingestion and
    when the export reads a receipt (:func:`receipt_label_category`).
    """
    if len(labels) != planned or complete != planned:
        return "inconclusive", "missing_or_invalid_samples"
    if any(value is None for value in labels):
        return "inconclusive", NO_PROFILE
    unknown = sorted({value for value in labels if value not in CATEGORY})
    if unknown:
        raise ValueError(f"Unknown R pose label: {unknown[0]!r}")
    categories = {CATEGORY[value] for value in labels}
    if len(categories) != 1:
        return "inconclusive", "conflicting_samples"
    return categories.pop(), None


def r_support(category: str | None, *, qualified: bool) -> str:
    """The one mapping: a qualified ``support``/``pose_disagreement`` category, else inconclusive."""
    if qualified and category in {"support", "pose_disagreement"}:
        return SUPPORT_VALUES[category]
    return DEFAULT_SUPPORT


def receipt_label_category(aggregate: dict) -> str:
    """Category of an ingested R receipt, recomputed from its stored labels by :func:`label_category`.

    A receipt that also stores ``label_category`` must agree with its samples.
    """
    labels = aggregate["labels"]
    if not isinstance(labels, list):
        raise ValueError("R receipt labels must be a list")
    category, _ = label_category(labels, planned=int(aggregate["planned_samples"]),
                                 complete=int(aggregate["complete_samples"]))
    stored = aggregate.get("label_category")
    if stored is not None and stored != category:
        raise ValueError("R receipt label_category disagrees with its samples")
    return category


def aggregate(samples: list[dict], planned: int, profile: dict | None, *, qualified: bool) -> dict:
    """``unanimous_all_planned_samples_v1``: every planned sample, same category; else inconclusive."""
    labels = [s.get("label") for s in samples]
    complete = sum(s.get("mapping_status") == "complete" for s in samples)
    present = len(samples) == planned and complete == planned
    consistent = present and profile is not None and len(set(labels)) == 1 and labels[0] is not None
    if profile is None:
        category, reason = "inconclusive", NO_PROFILE
    elif profile.get("rule") == SUPPORT_RULE:
        category, reason = "inconclusive", SUPPORT_POLICY_NO_LABELS
    else:
        category, reason = label_category(labels, planned=planned, complete=complete)
        if not qualified:
            reason = "r_pose_profile_unqualified"
    effective = qualified and profile is not None
    raw = labels[0] if consistent else ("invalid/mapping_incomplete" if not present else None)
    return {"aggregate_rule": "unanimous_all_planned_samples_v1", "planned_samples": planned,
            "complete_samples": complete, "labels": labels, "samples_consistent": bool(consistent), "raw_label": raw,
            "label_category": category, "category": category if effective else "inconclusive",
            "pose_support": r_support(category, qualified=effective), "inconclusive_reason": reason}


def aggregate_model(models, primary=None) -> str:
    """The planned model whose samples define an R observation's aggregate (and ``pose_support``).

    The protocol's ``primary_model`` when it was planned, otherwise the first planned model: an observation of only a Fast, mini or other checkpoint is
    aggregated over its own samples, never over zero samples of an unplanned model.
    """
    planned = list(models)
    if not planned:
        raise ValueError("An R observation plans at least one model")
    return primary if primary in planned else planned[0]


def planned_model_aggregate(samples: list[dict], models, primary, planned: int, profile: dict | None, *,
                            qualified: bool) -> dict:
    """:func:`aggregate` over the samples of :func:`aggregate_model`, naming that model.

    One definition for ingestion (``observations.ingest``) and the export's re-derivation of archived
    receipts (``observations.export_inputs``); ``planned`` is the planned sample count of one model.
    """
    model = aggregate_model(models, primary)
    rows = [s for s in samples if (s.get("model") or DEFAULT_R_MODELS[0]) == model]
    return {**aggregate(rows, planned, profile, qualified=qualified), "model": model}


def support_verdict(diagnostics: dict, thresholds: dict) -> tuple[str, dict]:
    """Design-pose support of one sample: ``support`` | ``no_support`` | ``invalid`` (+ the compared values).

    Rule: ``(ipTM or 0) >= iptm_min and (pLDDT or 0) >= plddt_min and
    (ca8 Jaccard or 0) >= ca8_jaccard_min`` with ipTM = ESMFold2 ``prediction.iptm`` of the whole complex
    (``native_iptm_all_chains``), pLDDT = binder mean pLDDT x 100
    (``binder_plddt``) and the CA-8 A site Jaccard vs the design pose (:func:`ca_site_jaccard`).
    A missing value fails (``or 0``). A sample whose pose mapping failed is ``invalid``
    (no prediction to judge), never a disagreement.
    """
    if diagnostics.get("mapping_status") != "complete":
        return "invalid", {}
    values = {SUPPORT_METRICS[key]: diagnostics.get(SUPPORT_METRICS[key]) for key in thresholds}
    ok = all((values[SUPPORT_METRICS[key]] or 0) >= minimum for key, minimum in thresholds.items())
    return ("support" if ok else "no_support"), values


def support_summary(samples: list[dict], profile: dict, policy: dict) -> dict:
    """Per model: per-seed verdicts, counts and the configured per-model aggregate.

    ``policy["per_model_aggregate"]``: ``majority_of_valid_seeds``:
    support when more than half of the valid seeds support, no_support when more than half do not.
    Without a majority (valid seeds split evenly, e.g. 1:1, or no valid seed) the model is
    ``inconclusive``: neither support nor non-support and never counted as a supporting model;
    the evidence view then shows the other models side by side. ``None`` keeps per-seed verdicts only.
    """
    rule = policy.get("per_model_aggregate")
    if rule is not None and rule not in PER_MODEL_AGGREGATES:
        raise ValueError(f"Unknown per_model_aggregate: {rule!r}")
    models = {}
    for sample in samples:
        models.setdefault(sample.get("model") or DEFAULT_R_MODELS[0], []).append(sample)
    out = {}
    for model, rows in models.items():
        thresholds = profile["models"][model]
        verdicts = [{"seed": r.get("seed"), "verdict": r.get("support_verdict"),
                     "values": r.get("support_values", {})} for r in rows]
        n_valid = sum(v["verdict"] in {"support", "no_support"} for v in verdicts)
        n_support = sum(v["verdict"] == "support" for v in verdicts)
        aggregate, reason = None, None
        if rule == "majority_of_valid_seeds":
            if 2 * n_support > n_valid:
                aggregate = "support"
            elif 2 * (n_valid - n_support) > n_valid:
                aggregate = "no_support"
            else:
                aggregate = "inconclusive"
                reason = "no_valid_seed" if n_valid == 0 else "valid_seeds_split_without_majority"
        out[model] = {"thresholds": dict(thresholds), "n_planned": len(rows), "n_valid": n_valid,
                      "n_support": n_support, "n_no_support": n_valid - n_support, "n_invalid": len(rows) - n_valid,
                      "aggregate": aggregate, **({"inconclusive_reason": reason} if reason else {}),
                      "samples": verdicts}
    return {"rule": SUPPORT_RULE, "per_model_aggregate": rule,
            "per_model_aggregate_status": "configured_profile_rule" if rule else None,
            "min_supporting_models": profile.get("min_supporting_models"), "models": out}


AF2_GATE_RULE = "design_pose_af2_gate_v1"


def _ipsae_d0(n: int) -> float:
    """ipSAE d0 for ``n`` aligned residues (n floored at 27)."""
    n = max(27, n)
    return max(1.0, 1.24 * (n - 15) ** (1.0 / 3.0) - 1.8)


def _ipsae(pae, rows, cols, cutoff: float) -> float:
    """ipSAE: max over i in rows of the mean ptm term over
    j in cols with PAE_ij < cutoff, d0 from that count; 0.0 when no pair passes."""
    best = 0.0
    for i in rows:
        row = pae[i, cols]
        ok = row < cutoff
        n = int(ok.sum())
        if n == 0:
            continue
        best = max(best, float((1.0 / (1.0 + (row[ok] / _ipsae_d0(n)) ** 2)).mean()))
    return best


def ipsae_both(pae, target_length: int, cutoff: float) -> tuple[float, float, float]:
    """ipSAE (binder->target, target->binder, min) on an L PAE (target first)."""
    pae = np.asarray(pae, dtype=np.float64)
    t_idx, b_idx = np.arange(int(target_length)), np.arange(int(target_length), pae.shape[0])
    b2t, t2b = _ipsae(pae, b_idx, t_idx, cutoff), _ipsae(pae, t_idx, b_idx, cutoff)
    return b2t, t2b, min(b2t, t2b)


def key_contact(path, target_chains, binder_chain, hotspots, cutoff: float) -> int | None:
    """Hotspot key contact on a canonical L prediction.

    1 when every hotspot (e.g. ``A110``, prediction residue numbering) or one cyclic chain image of them all has
    a heavy atom within ``cutoff`` (inclusive) of any binder heavy atom, else 0; ``None`` without hotspots
    (no key contact defined). An image is the residue at the same sequence position of
    the image chain, not the same author number (copies numbered differently keep the right residue).
    """
    if not hotspots:
        return None
    chains = read_chains(path)
    target_chains = list(target_chains)
    binder = np.concatenate([np.asarray(list(r.atoms.values())) for r in chains[binder_chain]])
    contacted = set()
    for index, chain in enumerate(target_chains):
        for ordinal, residue in enumerate(chains[chain]):
            if np.min(np.linalg.norm(binder - residue.ca, axis=1)) > cutoff + 15:   # CA prefilter
                continue
            heavy = np.asarray(list(residue.atoms.values()))
            if (np.sqrt(((heavy[:, None] - binder[None]) ** 2).sum(-1)) <= cutoff).any():
                contacted.add((index, ordinal))
    keys = [(target_chains.index(h[0]), [r.number for r in chains[h[0]]].index(int(h[1:]))) for h in hotspots]
    n = len(target_chains)
    for shift in range(n):   # cyclic chain images
        image = tuple((i + shift) % n for i in range(n))
        if {(image[c], number) for c, number in keys} <= contacted:
            return 1
    return 0


def af2_gate(gate: dict, *, plddt, ipsae, iptm, scrmsd, key_contact=None, parent_key_contact=False) -> tuple[bool, str]:
    """AF2 pose gate for an original design (kind='parent', original floor), in a fixed order of
    checks; returns (ok, first failed criterion or '').

    An original has no parent ipSAE (no fallback), ``parent_key_contact`` = the design's own L key contact
    (``pr = r`` for kind=parent). The recall clause is for variants only and is skipped for kind=parent.
    """
    key_ok = (not parent_key_contact) or str(key_contact) == "1"
    fail = ""
    if plddt is None or plddt < gate["binder_plddt_min"]:
        fail = "plddt"
    elif ipsae is None:
        fail = "ipsae"
    elif not key_ok:
        fail = "key_contact"
    elif not ipsae >= gate["ipsae_min"]:   # no parent ipSAE fallback for originals
        fail = "ipsae"
    elif (iptm or 0) < gate["iptm_min_original"]:
        fail = "iptm_original"
    elif (scrmsd if scrmsd is not None else 99) >= gate["scrmsd_max_original_exclusive"]:
        fail = "scrmsd_original"
    return not fail, fail

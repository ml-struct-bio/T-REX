"""Exact observation identity.

Before execution the controller freezes a *request* identity: molecule, target
sequence/structure/mapping/scope, the actual input pose, the frozen metric
reference pose + atom map, evaluator revision/weights/settings, protocol spec
and seed(s). The request key is its digest; an identical key reuses the existing
observation (never an independent replicate). After execution the exact
``trex.identity.evaluation_key`` adds the prepared features/MSA/template hashes.
Paths are provenance only; identity is content.

The target component of request and evaluation keys is
``trex.identity.evaluation_target`` -- the same definition as canonical L:
the whole frozen target profile, never a field subset.
"""
from __future__ import annotations

from ..identity import af2_evaluation_key as _af2_key, digest, evaluation_key, evaluation_target

REQUEST_SCHEMA = "trex.observation-request.v1"


def target_identity(profile: dict) -> dict:
    """Target component of observation keys: ``trex.identity.evaluation_target`` (one definition)."""
    return evaluation_target(profile)


def request_identity(*, kind, protocol_id, protocol_spec_sha256, molecule_key, target, input_pose, metric_reference,
                     evaluator, seeds, preparation, extra=None) -> dict:
    if seeds is not None and (not isinstance(seeds, list) or not seeds
                              or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds)):
        raise ValueError("Observation seeds must be None (no execution) or a nonempty list of nonnegative integers")
    value = {"schema": REQUEST_SCHEMA, "kind": kind, "protocol_id": protocol_id,
             "protocol_spec_sha256": protocol_spec_sha256, "molecule": molecule_key, "target": target_identity(target),
             "input_pose": input_pose, "metric_reference": metric_reference, "evaluator": evaluator,
             "seeds": None if seeds is None else list(seeds), "preparation": preparation}
    if extra:
        value["extra"] = extra
    return value


def request_key(identity: dict) -> str:
    return digest(identity)


def pose_view(identity: dict) -> dict:
    """The parts of ``trex.identity.pose_identity`` that define a pose (no paths)."""
    return {k: identity[k] for k in ("pose_sha256", "atom_map_sha256", "residue_map_sha256")}


def af2_evaluation_key(*, molecule_key, target, input_pose_sha256, audit, reference_pose_sha256, evaluator,
                       seed: int = 0, evaluation_policy_sha256=None) -> str:
    """Exact key of one AF2 observation: the canonical L rule (``trex.identity.af2_evaluation_key``).

    One definition. ``seed`` is the evaluator seed actually run: 0 for every
    advisory observation and for canonical L under the seed-zero rule; the
    per-candidate hash seed for canonical L under
    ``canonical_af2_structural_target_aligned``; 1/2 only for the tau calibration
    repeats, whose keys therefore differ per seed.
    """
    return _af2_key(molecule=molecule_key, target_profile=target, input_pose_sha256=input_pose_sha256, audit=audit,
                    reference_pose_sha256=reference_pose_sha256, evaluator=evaluator, seed=seed,
                    evaluation_policy_sha256=evaluation_policy_sha256)


def sequence_input(chain_sequences: dict, order) -> dict:
    """Sequence-only predictor input (no coordinates, templates or MSA)."""
    return {"chains": [[chain, chain_sequences[chain]] for chain in order], "msa": "query_only", "templates": "none"}


#: Physical chains of an R predictor input are labelled by position (targets A, B, ... in campaign
#: target order, then the binder), as every R worker and the canonical method PDB label them
#: (``methods.contracts.canonical_pdb``); a campaign chain ID (e.g. target B or E) never names one.
R_INPUT_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def r_sequence_input(campaign_chains, target_sequences, binder_sequence) -> tuple[dict, dict]:
    """(sequence input, chain labels) of an R observation; the one construction used at admission,
    in the qualification smoke and in the qualification input-binding check. ``chain labels`` keeps
    the campaign chain -> input label map."""
    campaign, targets = list(campaign_chains), list(target_sequences)
    if not campaign or len(set(campaign)) != len(campaign) or len(targets) != len(campaign)\
            or len(campaign) >= len(R_INPUT_LABELS):
        raise ValueError("An R input needs one sequence per unique campaign target chain")
    labels, binder = list(R_INPUT_LABELS[:len(campaign)]), R_INPUT_LABELS[len(campaign)]
    spec = sequence_input({**dict(zip(labels, targets)), binder: binder_sequence}, [*labels, binder])
    return spec, {"rule": "positional_campaign_target_order_then_binder_v1", "campaign_target_chains": campaign,
                  "target_labels": labels, "binder_label": binder}


def r_evaluation_key(*, molecule_key, target, sequence_spec: dict, reference: dict, evaluator: dict, seed: int,
                     canonical_L_pose: dict | None = None) -> str:
    """``canonical_L_pose`` (pose/atom-map identity of the frozen canonical L prediction the samples are
    also compared with) is a second metric reference; when absent, the metric reference is the frozen
    reference pose alone."""
    metric_reference = {"pose_sha256": reference["pose_sha256"], "atom_map_sha256": reference["atom_map_sha256"]}
    if canonical_L_pose is not None:
        metric_reference["canonical_L_pose"] = {"pose_sha256": canonical_L_pose["pose_sha256"],
                                                "atom_map_sha256": canonical_L_pose["atom_map_sha256"]}
    return evaluation_key(
        molecule=molecule_key, target=evaluation_target(target),
        prepared_input={"pose_sha256": digest(sequence_spec), "features_sha256": digest({"sequence_input": sequence_spec}),
                        "msa_sha256": digest(sequence_spec.get("msa", "query_only")), "template_sha256": digest("none")},
        metric_reference=metric_reference, evaluator=evaluator, seed=seed)

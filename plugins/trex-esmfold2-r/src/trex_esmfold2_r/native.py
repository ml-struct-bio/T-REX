"""ESMFold2 multichain folding for the R observation; imported only in the GPU worker.

The frozen sample plan is checkpoints x seeds (``sample_models`` default: the full
checkpoint only); each checkpoint is loaded once and runs every frozen seed.

Every physical chain is its own ``ProteinInput`` (target A, B, C then binder D).
The pinned ESMFold2 input builder keeps identical sequences as separate chains
of one entity (sym_id 0..2); ``verify_chain_tokens`` proves the token/chain
order of every sample, so a collapsed or reordered trimer fails instead of
silently changing the PAE partition. Each planned seed is one sample; all are
published, none is selected by score.
"""
from __future__ import annotations

from trex.methods.catalog import import_plugin

CHAIN_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
#: Frozen sample-plan checkpoint keys (the trex_esmfold2 plugin families); a checkpoint, never ``mode=fast``.
CHECKPOINTS = {"esmfold2_full": "biohub/ESMFold2", "esmfold2_fast": "biohub/ESMFold2-Fast"}


def chain_plan(launch):
    target = launch["target"]
    entries = target.get("chains", [target])
    binder = launch["parent"]["binder_sequence"]
    labels = [CHAIN_LABELS[i] for i in range(len(entries) + 1)]
    sequences = [entry["sequence"] for entry in entries] + [binder]
    expected = launch["protocol"]["observation"]["sequence_input"]["chains"]
    if [[label, seq] for label, seq in zip(labels, sequences)] != expected:
        raise ValueError("Launch chains differ from the frozen observation sequence input")
    return labels, sequences


def verify_chain_tokens(complex_value, labels, sequences):
    """Token sequence and per-token chain labels must equal the declared physical chains."""
    from Bio.SeqUtils import seq1
    observed = "".join(seq1(name, undef_code="X") for name in complex_value.sequence)
    chains = [complex_value.metadata.chain_lookup[int(i)] for i in complex_value.chain_id]
    expected = [label for label, seq in zip(labels, sequences) for _ in seq]
    if observed != "".join(sequences) or chains != expected:
        raise ValueError("ESMFold2 token/chain order differs from the declared physical chains (collapsed or reordered)")


def run_r(root, launch):
    # Every planned checkpoint's assets are validated before anything is loaded.
    from .adapter import validate_planned_assets
    validate_planned_assets(launch["runtime"], launch["protocol"]["observation"].get("sample_models")
                            or ["esmfold2_full"])
    import numpy as np
    from esm.models.esmfold2 import EsmFold2Model, ESMFold2InputBuilder, ProteinInput, StructurePredictionInput
    from trex.methods.contracts import complex_identity
    from trex.methods.worker import _array, publish
    constants = import_plugin("trex_esmfold2.constants")
    observation = launch["protocol"]["observation"]
    seeds = observation["sample_seeds"]
    labels, sequences = chain_plan(launch)
    binder = sequences[-1]
    target_sequence = launch["target"]["sequence"]
    import torch
    models = list(observation.get("sample_models") or ["esmfold2_full"])
    if any(m not in CHECKPOINTS for m in models) or len(set(models)) != len(models):
        raise ValueError("Unknown or repeated ESMFold2 checkpoint in the frozen sample plan")
    builder = ESMFold2InputBuilder()
    n = sum(map(len, sequences))
    plan = [(checkpoint, seed_index, seed) for checkpoint in models for seed_index, seed in enumerate(seeds)]
    model, loaded = None, None
    for index, (checkpoint, seed_index, seed) in enumerate(plan):
        if seed != launch["seed"] + seed_index:
            raise ValueError("Sample seed differs from the frozen contiguous seed plan")
        if loaded != checkpoint:
            if model is not None:
                del model
                torch.cuda.empty_cache()
            # Same pinned offline cache and asset manifest as esmfold2_full/esmfold2_fast (trex_esmfold2).
            model = EsmFold2Model.from_pretrained(CHECKPOINTS[checkpoint], device="cuda").eval()
            loaded = checkpoint
        output = builder.fold(model, StructurePredictionInput(sequences=[
            ProteinInput(id=label, sequence=seq) for label, seq in zip(labels, sequences)]),
            **constants.FOLD_PROTOCOL, seed=seed)
        verify_chain_tokens(output.complex, labels, sequences)
        if not 0 <= float(output.iptm) <= 1 or not 0 <= float(output.ptm) <= 1:
            raise ValueError("Invalid ESMFold2 TM confidence scale")
        cif = root / f"sample_{index}.cif"
        cif.write_text(output.complex.to_mmcif())
        complex_identity(cif, target_sequence, binder)
        plddt, pae = _array(output.plddt), _array(output.pae)
        if plddt.shape != (n,) or pae.shape != (n, n) or not np.isfinite(plddt).all() or not np.isfinite(pae).all():
            raise ValueError("Unexpected ESMFold2 confidence shapes for the multichain input")
        if not ((0 <= plddt) & (plddt <= 1)).all() or (pae < 0).any():
            raise ValueError("Unexpected ESMFold2 confidence units (pLDDT must be residue fractions)")
        arrays = {"pae": pae, "plddt_fraction": plddt}
        pair = getattr(output, "pair_chains_iptm", None)
        if pair is not None:
            arrays["pair_chains_iptm"] = _array(pair)
        confidence = root / f"confidence_{index}.npz"
        np.savez_compressed(confidence, **arrays)
        metrics = {"iptm": float(output.iptm), "ptm": float(output.ptm),
                   "binder_plddt_fraction": float(plddt[n - len(binder):].mean())}
        publish(root, launch, index, binder, cif, metrics,
                {"sample_seed": seed, "esmfold2_checkpoint": checkpoint, "model_id": CHECKPOINTS[checkpoint],
                 "confidence_file": confidence.name, "chain_labels": labels,
                 "msa_mode": "query_only", "multichain_input": "one_ProteinInput_per_physical_chain",
                 "token_order": "target chains in launch order, then binder"},
                [confidence])

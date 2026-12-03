"""Small subprocess entry point for ColabDesign AF2-multimer refiltering."""

from __future__ import annotations
from .campaign_profiles import CANONICAL_OBSERVATION_PROFILES, STRUCTURAL_BINDER_PROFILE


import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from .af2_protocol import refilter_protocol, protocol_hash
from .af2_chain_identity import ChainIdentityError, resolve_prediction_chains


def restore_output_chain_boundaries(model: Any, target_chains: str, binder_chain: str) -> list[int] | None:
    """Preserve native AF2 features; restore physical chain segments for PDB output.

    ColabDesign binder mode represents all target protomers as one asymmetry in
    its prediction. Changing asym/entity IDs would change the scoring protocol.
    The ordered source chain index, not sequence matching, defines export
    segments for a symmetric homotrimer.
    """
    targets = [part.strip() for part in target_chains.split(",") if part.strip()]
    if len(targets) <= 1:
        return None
    if len(set(targets)) != len(targets) or binder_chain in targets or "," in binder_chain:
        raise ValueError("Target and binder chain IDs must be distinct single chains")
    import numpy as np

    source = model._pdb["idx"]["chain"]
    names = [*targets, binder_chain]
    lengths = [int(np.count_nonzero(source == chain)) for chain in names]
    if any(length <= 0 for length in lengths):
        raise ValueError("A requested target or binder chain is absent from AF2 input")
    if sum(lengths[:-1]) != model._target_len or lengths[-1] != model._binder_len:
        raise ValueError("AF2 source chain order/length differs from the target-binder contract")
    observed = [str(item) for item in source]
    expected = [chain for chain, length in zip(names, lengths) for _ in range(length)]
    if observed != expected:
        raise ValueError("AF2 source chains are not contiguous in requested target/binder order")
    if model._lengths != [model._target_len, model._binder_len]:
        raise ValueError("Unexpected native binder-mode chain feature grouping")
    # Homotrimer identity is checked by input validation; segment positions are
    # retained even when identical sequences make sequence-only mapping ambiguous.
    return lengths


_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMMUNITY_ROOT = Path(
    os.environ.get(
        "TREX_COMMUNITY_ROOT",
        str(_REPO_ROOT / "external" / "Proteina-Complexa" / "community_models"),
    )
).expanduser()


def main() -> None:
    began = time.monotonic()
    phases = {}
    args = _args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    observation_profile = getattr(args, "observation_profile", "native_af2")
    qualification_policy = None
    if observation_profile in CANONICAL_OBSERVATION_PROFILES:
        from .evaluation_policy import validate_worker_binding, from_document
        policy_file = getattr(args, 'evaluation_policy', None)
        qualification_policy = (from_document(json.loads(Path(policy_file).read_text())) if policy_file else
            validate_worker_binding(observation_profile, os.environ.get('TREX_TRANCHE_CONFIG')))
        if qualification_policy.observation_profile != observation_profile:
            raise ValueError('Worker strict policy and observation profile differ')
    reference = getattr(args, "metric_reference_pdb", None) or args.input_pdb
    if observation_profile in CANONICAL_OBSERVATION_PROFILES:
        from .af2_observation import file_sha256
        # Preserve both poses even when caller files are moved or subsequently reused.
        input_bytes, reference_bytes = args.input_pdb.read_bytes(), reference.read_bytes()
        args.input_pdb = (args.out_dir / "af2_input.pdb").resolve()
        reference = (args.out_dir / "af2_reference.pdb").resolve()
        args.input_pdb.write_bytes(input_bytes)
        reference.write_bytes(reference_bytes)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    sys.path.insert(0, str(args.community_root))

    import colabdesign
    community_origin = Path(colabdesign.__file__).resolve()
    if not community_origin.is_relative_to(args.community_root.resolve() / "colabdesign"):
        raise RuntimeError(f"ColabDesign import escaped requested community root: {community_origin}")
    from colabdesign import mk_af_model  # type: ignore

    model_names = tuple(item.strip() for item in args.model_names.split(",") if item.strip())
    use_ig = bool(args.use_initial_guess)
    protocol = refilter_protocol(args.protocol, model_names=model_names,
        num_recycles=args.num_recycles, use_initial_guess=use_ig, use_multimer=args.use_multimer)
    phases['setup_and_import_s'] = time.monotonic() - began
    phase_start = time.monotonic()
    model = mk_af_model(
        protocol="binder",
        use_multimer=args.use_multimer,
        data_dir=str(args.af2_data_dir),
        model_names=list(model_names) if model_names else None,
        num_seq=1,
        use_bfloat16=protocol["use_bfloat16"],
        use_remat=protocol["use_remat"],
        use_initial_guess=use_ig,
    )
    phases['model_loading_s'] = time.monotonic() - phase_start
    phase_start = time.monotonic()
    # With initial guessing enabled, use the designed binder as a template and
    # remove inter-chain template information, matching the qualification protocol.
    prep_kwargs = dict(
        target_chain=args.target_chain,
        binder_chain=args.binder_chain,
        rm_binder_seq=protocol["rm_binder_seq"],
    )
    if use_ig:
        prep_kwargs["use_binder_template"] = True
        prep_kwargs["rm_template_ic"] = True
    execution_input = {"input_sha256": hashlib.sha256(args.input_pdb.read_bytes()).hexdigest(),
                       "seed": args.seed, "target_chain": args.target_chain, "binder_chain": args.binder_chain}
    if observation_profile in CANONICAL_OBSERVATION_PROFILES:
        execution_input.update(observation_profile=observation_profile,
                               metric_reference_sha256=file_sha256(reference))
        from .evaluation_policy import is_default
        if not is_default(qualification_policy):
            execution_input['evaluation_policy_sha256'] = qualification_policy.document()['sha256']
    model.prep_inputs(str(args.input_pdb), **prep_kwargs)
    # Initialize from the input PDB sequence; predict() otherwise uses a uniform
    # sequence.
    output_lengths = restore_output_chain_boundaries(model, args.target_chain, args.binder_chain)
    model.set_seq(mode="wildtype")
    phases['input_preparation_s'] = time.monotonic() - phase_start
    phase_start = time.monotonic()
    # The named models run, also when the (resident) model holds more parameter sets.
    selected = (dict(models=list(model_names)) if model_names and list(model_names) != list(model._model_names)
                else {})
    aux = model.predict(
        **selected,
        num_models=len(model_names) if model_names else len(model._model_names),
        num_recycles=args.num_recycles,
        sample_models=False,
        dropout=False,
        return_aux=True,
        verbose=False,
        seed=args.seed,
    )
    _synchronize(aux)
    phases['predict_compile_and_execute_s'] = time.monotonic() - phase_start
    phase_start = time.monotonic()
    predicted_pdb = (args.out_dir / "af2_refilter_prediction.pdb").resolve()
    if output_lengths is not None:
        model._lengths = output_lengths
    try:
        model.save_pdb(str(predicted_pdb), get_best=False)
    finally:
        if output_lengths is not None:
            model._lengths = [model._target_len, model._binder_len]
    losses = _float_dict(aux.get("losses", {}))
    metrics = {
        "i_pae": losses.get("i_pae"),
        "plddt": 1.0 - losses["plddt"] if "plddt" in losses else None,
        "binder_scrmsd_ca": losses.get("rmsd"),
        # ColabDesign records interface pTM on aux, not in aux["losses"].
        "iptm": float(aux["i_ptm"]) if aux.get("i_ptm") is not None else None,
        "raw_losses": losses,
        "model_names": list(model_names) if model_names else list(model._model_names),
        "predicted_pdb": str(predicted_pdb),
    }
    protocol["model_names"] = list(model_names) if model_names else list(model._model_names)
    report = {
        "schema_version": "af2_refilter_result.v1",
        "input_pdb": str(args.input_pdb.resolve()),
        "target_chain": args.target_chain,
        "binder_chain": args.binder_chain,
        "metrics": metrics,
        "metric_extraction": "colabdesign_aux_i_ptm_v1",
        "scoring_protocol": protocol,
        "scoring_protocol_sha256": protocol_hash(protocol),
        "community_origin": str(community_origin),
        "execution_input": execution_input,
        "prediction_sha256": hashlib.sha256(predicted_pdb.read_bytes()).hexdigest(),
    }
    phases['prediction_export_and_metrics_s'] = time.monotonic() - phase_start
    phase_start = time.monotonic()
    if observation_profile in CANONICAL_OBSERVATION_PROFILES:
        from .af2_observation import evaluator_provenance, json_sha256, save_observation
        pae_head = model._cfg.model.heads.predicted_aligned_error
        if int(pae_head.num_bins) != 64 or float(pae_head.max_error_bin) != 31.0:
            raise ValueError("Unqualified PAE head/bin profile")
        if model._args.get("realign") is not True:
            raise ValueError("Native aux prediction frame is not target-aligned")
        audit = save_observation(aux=aux, inputs=model._inputs, target_length=model._target_len,
            input_pdb=args.input_pdb, reference_pdb=reference, target_chains=args.target_chain,
            binder_chain=args.binder_chain, out_dir=args.out_dir, native_metrics=metrics,
            prediction_frame="native_target_aligned", observation_profile=observation_profile)
        report["native_metrics"] = dict(metrics)
        metrics.update(audit["metrics"])
        report["metric_audit"] = audit
        report["observation_profile"] = observation_profile
        if not is_default(qualification_policy):
            report['resolved_evaluation_policy'] = qualification_policy.document()
        phases['canonical_metric_audit_s'] = time.monotonic() - phase_start
        phase_start = time.monotonic()
        from .af2_models import evaluator_weight_models
        provenance = evaluator_provenance(args.community_root, args.af2_data_dir, evaluator_weight_models(
            observation_profile, list(model_names) if model_names else list(model._model_names)))
        phases['evaluator_provenance_s'] = time.monotonic() - phase_start
        phase_start = time.monotonic()
        report["evaluator_provenance"] = provenance
        report["evaluator_provenance_sha256"] = json_sha256(provenance)
        report["evaluation_status"] = "complete"
    # Retain input labels as provenance; prediction labels can be different.
    try:
        report["prediction_chains"] = resolve_prediction_chains(
            report, predicted_pdb, report_dir=args.out_dir,
        )
    except ChainIdentityError as exc:
        # Keep measurements, but never guess a chain for diversity credit.
        report["prediction_chain_error"] = str(exc)
    phases['chain_identity_and_report_s'] = time.monotonic() - phase_start
    report['runtime_wall_seconds'] = time.monotonic() - began
    report['runtime_phases'] = phases
    report['compilation_cache'] = {
        'requested_directory': os.environ.get('JAX_COMPILATION_CACHE_DIR'),
        'enabled': getattr(getattr(sys.modules.get('jax'), 'config', None), 'jax_enable_compilation_cache', None),
        'jax_version': getattr(sys.modules.get('jax'), '__version__', None),
        'hit_status': 'not_inferred_from_configuration',
        'meaning': 'Executable compilation cache only; every input is predicted and independently audited. '
                   'Predict timing includes compilation and device execution; JAX logs distinguish cache reuse.'}
    (args.out_dir / "af2_refilter_result.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


def _synchronize(value):
    """Wait for prediction arrays before assigning device work to its phase."""
    if isinstance(value, dict):
        for child in value.values():
            _synchronize(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _synchronize(child)
    elif callable(getattr(value, 'block_until_ready', None)):
        value.block_until_ready()


def _parser() -> argparse.ArgumentParser:
    # Standalone defaults: protocol af2_refold (af2_protocol.selected_protocol), the
    # canonical_af2_binder_aligned observation profile and seed 0. Campaign workers pass every
    # argument explicitly (backends/af2.py prepare_af2_refilter_launch), so these defaults
    # never score them.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("af2_legacy_refold", "af2_refold"), default="af2_refold")
    parser.add_argument("--input-pdb", type=Path, required=True)
    parser.add_argument("--observation-profile", choices=("native_af2", *sorted(CANONICAL_OBSERVATION_PROFILES)),
                        default=STRUCTURAL_BINDER_PROFILE)
    parser.add_argument("--metric-reference-pdb", type=Path)
    parser.add_argument('--evaluation-policy', type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--community-root", type=Path, default=DEFAULT_COMMUNITY_ROOT)
    parser.add_argument("--af2-data-dir", type=Path, default=DEFAULT_COMMUNITY_ROOT / "ckpts" / "AF2")
    parser.add_argument("--target-chain", default="A")
    parser.add_argument("--binder-chain", default="B")
    parser.add_argument("--model-names", default="model_1_multimer_v3")
    parser.add_argument("--num-recycles", type=int, default=3)  # AF2 multimer requires recycling for convergence.
    parser.add_argument("--use-initial-guess", type=int, choices=(0, 1), default=1,
                        help="1=use designed structure as AF2 template/initial guess "
                             "(matches Complexa/BindCraft validation); 0=blind prediction")
    parser.add_argument("--use-multimer", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def _args(argv: list[str] | None = None) -> argparse.Namespace:
    return _parser().parse_args(argv)


def _float_dict(values: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in values.items():
        try:
            out[key] = float(value)
        except (TypeError, ValueError):
            continue
    return out


if __name__ == "__main__":
    main()

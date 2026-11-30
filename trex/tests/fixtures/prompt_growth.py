"""Synthetic large-scale decision context for prompt-size growth tests (fixture only).

Shapes mirror ``campaign_runtime.project`` output for ``structural_campaign``
(a three-chain canonical L row layout, geometry bins, PH admission, episodes with
failures, paired Proton groups, plans, supply signals, rejections, many active
cards and Supervisor candidates). Values are synthetic; nothing here is a
measurement, a long production campaign or a model qualification.
"""
from __future__ import annotations
from trex.candidate_hypotheses import hypothesis_ref
from trex.schemas import CANDIDATE_ID_PREFIX
import copy
import hashlib
import json
import uuid
from dataclasses import replace
ARCHIVE = str(uuid.UUID(int=32752))
GENERATORS = ('rfdiffusion3', 'pxdesign', 'bindcraft2', 'complexa_beam', 'esmfold2_design')
CAMPAIGN_FAMILIES = ('complexa_beam', 'complexa_best_of_n', 'complexa_fk_steering', 'complexa_mcts', 'bindcraft2', 'rfdiffusion3', 'pxdesign', 'esmfold2_design', 'proteinmpnn_redesign', 'proton_pottsmpnn_redesign', 'esmfold2_full', 'structure_refilter')

def h(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()

def ref(kind, local, *salt) -> dict:
    return {'archive_id': ARCHIVE, 'kind': kind, 'local_id': local, 'row_sha256': h(kind, local, *salt)}

def citation(r) -> str:
    return json.dumps([r['archive_id'], r['kind'], r['local_id']])

def _l_row(index, batch_id):
    from trex.structural_progress import progress
    near = index % 7 == 0
    metrics = {'pLDDT': 86.123456789 if near else 71.0 + index % 13 * 1.37, 'iPAE': 0.29 + index % 5 * 0.11, 'iptm': 0.18 + index % 9 * 0.07, 'binder_scRMSD': 0.45 + index % 11 * 0.21, 'af2_hotspot_min_heavy_distance_A': 3.2 + index % 17 * 1.1, 'af2_hotspot_direct_contact_5A': float(index % 2), 'af2_hotspot_near_10A': 1.0}
    bins = {'canonical_evaluation_class': 'valid_nonstrict', 'af2_chain_identity': 'verified', 'af2_residue_numbering': 'verified_runner_segment_order', 'af2_site_hotspot_source': 'campaign_environment', 'af2_site_status': 'direct_contact_5A' if index % 2 else 'near_site_10A', 'af2_site_metric_scope': 'predicted_full_complex; diagnostic_only; not_strict_SU', 'af2_site_distances_A': json.dumps({'A110': 3.2, 'C70': 4.4}), 'af2_target_aligned_binder_rmsd_A': f'{0.5 + index % 23 * 2.7:.2f}', 'af2_strict_basis': 'canonical', 'archive_id': ARCHIVE, 'binder_chain': 'D', 'campaign_scoring_protocol': 'af2_refold', 'canonical_primary': 'true', 'evaluation_key': h('ek', index), 'evaluation_status': 'complete', 'generation_launch_id': batch_id, 'molecule_key': h('mk', index), 'observation_profile': 'canonical_af2_binder_aligned', 'output_chain_identity': 'verified', 'ph_admission_status': 'observed', 'refilter_role': 'canonical_score_conversion', 'refilter_source': h('rs', index)[:16], 'refilter_source_family': GENERATORS[index % len(GENERATORS)], 'scoring_protocol_id': 'af2_refold', 'scoring_protocol_sha256': h('proto'), 'scoring_protocol_status': 'verified', 'target_chains': 'A,B,C', 'tranche_obligation_id': h('obl', index), 'worker_launch_key': h('wl', index)[:24], 'worker_observed_at': '1791257595.7533922', 'geometry_status': 'review_required', 'geometry_scope': 'canonical_L_prediction', 'geometry_configured_cleft_engaged': bool(index % 3), 'geometry_occupied_cleft_index': index % 3, 'geometry_protomers_contacted': 'A,C', 'geometry_overlap_pairs_below_alert': index % 4, 'geometry_overlap_pairs_below_severe': 0, 'geometry_design_configured_cleft_engaged': True, 'binder_length': 50 + index % 71}
    r = ref('result', f"af2_{h('l', index)[:16]}")
    row = {'ref': r, 'citation_key': citation(r), 'metrics': metrics, 'bins': bins, 'family': 'structure_refilter', 'artifacts': {'af2_report_path': f'/data/trex/runs/archive/workers/{batch_id}/{index}/af2_refilter_result.json', 'af2_report_sha256': h('rep', index), 'pdb_path': f'/data/trex/runs/archive/{index}/pred.pdb'}, 'batch_id': batch_id, 'geometry_ref': ref('receipt', f"geometry:{h('obl', index)}:flags_only"), 'ph_admission': {'tier': 'PH-P3', 'status': 'ineligible', 'geometry_review_status': 'review_required', 'reasons': ['no_eligible_tier_PH_P2_requires_enabled_qualified_support'], 'reasons_total': 1, 'source': 'parent_supply.admission_detail_ref'}}
    row['structural_progress'] = progress(row)
    row.update(frozen_parent={'path': f"/data/trex/runs/archive/frozen/{h('fp', index)}.pdb", 'sha256': h('fp', index)}, frozen_metric_reference={'path': f"/data/trex/runs/archive/frozen/{h('fr', index)}.pdb", 'sha256': h('fr', index)}, frozen_parent_basis='measured_design_input_not_prediction')
    return row

def _native_row(index, batch_id):
    from trex.structural_progress import progress
    family = GENERATORS[index % len(GENERATORS)]
    metrics = {f'{family}_{name}': 0.1 * (index % 10) + offset for (offset, name) in enumerate(('plddt', 'i_ptm', 'i_pae', 'rmsd', 'dG', 'dSASA', 'shape_complementarity', 'n_interface_residues'))}
    bins = {'native_stage': 'final', 'native_outcome': 'accepted' if index % 3 else 'rejected', 'native_failed_filters': '' if index % 3 else 'i_pTM,Binder_RMSD', 'archive_id': ARCHIVE, 'molecule_key': h('mk', index), 'evaluation_status': 'native_only', 'generation_launch_id': batch_id, 'worker_launch_key': h('wl', index)[:24], 'length_domain': '[80,150]', 'known_control': 'false', 'binder_length': 50 + index % 71, 'structural_root_cluster_id': f'root_{index % N_ROOTS}'}
    r = ref('result', f"{family}_{h('n', index)[:16]}")
    row = {'ref': r, 'citation_key': citation(r), 'metrics': metrics, 'bins': bins, 'family': family, 'artifacts': {'pdb_path': f'/data/trex/runs/archive/{family}/{index}.pdb'}, 'batch_id': batch_id}
    row['structural_progress'] = progress(row)
    row.update(frozen_parent={'path': f'/data/trex/runs/archive/{family}/{index}.pdb', 'sha256': h('np', index)}, frozen_metric_reference={'path': f'/data/trex/runs/archive/{family}/{index}.pdb', 'sha256': h('np', index)}, frozen_parent_basis='native_design_input')
    return row

def _batch_summary(index, *, open_batch=False, failure=False, paired=False):
    return {'batch_sealed': not open_batch, 'tranche_sealed': not open_batch, 'obligation_closed': not open_batch, 'tranche_evaluation_complete': not open_batch, 'pool_evaluation_complete': False, 'final_rows': 17, 'eligible_final_rows': 16, 'invalid_final_rows': 1 if failure else 0, 'unique_sequences': 16, 'primary_selected': 16, 'valid_canonical_evaluation_complete': 14 if open_batch else 15 if failure else 16, 'incomplete': 1 if failure else 0, 'unselected_tail': 1, 'alternate_poses': 0, 'admission_mode': 'paired_block' if paired else 'sequence_tranche', 'dispatch_state': 'running' if open_batch else 'finished', 'rounds': [{'request_id': 'initial', 'quota': 16, 'admitted': 16, 'sealed': not open_batch, 'seal_reason': None if open_batch else 'quota'}], 'paired_required_arms': 8 if paired else 0, 'paired_missing_design_keys': [h('dk', index, a) for a in range(2)] if paired and open_batch else [], 'paired_inadmissible_design_keys': [], 'paired_canonical_evaluation_complete': paired and (not open_batch)}
N_ROOTS = 300
BC_RUNTIME_EVIDENCE = {'observations': [{'job_id': 'job-0001', 'settings': 'official default_4stage_multimer + default_filters, lengths 80-120, number_of_final_designs 4', 'worker_gpu_h': 6.0, 'outcome': '0 finals: lease reached; 160/160 MPNN sequences failed the native AF2 prefilter'}, {'job_id': 'job-0002', 'settings': 'BindCraft2 core/default.json + modality binder, forced_targeting A110,C70, lengths 80-120', 'worker_gpu_h': 6.0, 'outcome': '0 finals: lease reached; trajectories rejected at native filters'}], 'summary': 'A trimer BindCraft launch needs > 6 h at the official preset; yield unproven.'}
LIMITATION_TEXT = ('The yield at the official preset is unproven: the V2 shakedown is execution-integrity evidence (native ledger, settings hashes, chain restoration), not a yield estimate', 'Runs the binder length range [50,120] by native sampling; the Planner has no length lever beyond the qualified domain of this receipt', 'Measured worker GPU-h come from shakedown launches on the frozen evaluator; size leases to cover the slowest observed launch plus margin')

def _generator_evidence(family):
    if family == 'bindcraft2':
        return copy.deepcopy(BC_RUNTIME_EVIDENCE)
    return {'observations': [{'job_id': f'job-{7900 + i}', 'settings': f'official defaults, binder length {length}, V2 shakedown on the frozen evaluator', 'worker_gpu_h': 1.25 + i, 'outcome': '4 finals, 4 complete canonical L'} for (i, length) in enumerate((50, 120))], 'summary': f'{family}: about 1-3 GPU-h per official launch at L50/L120 (V2 shakedown)'}

def _native_domains(family):
    from trex.capability_registry import default_registry
    special = {'pxdesign': {'num_samples': {'type': 'integer', 'minimum': 1, 'maximum': 500}, 'return_topk': {'enum': [1, 2, 3, 4, 5, 8, 10, 16]}, 'binder_length': {'type': 'integer', 'minimum': 50, 'maximum': 120, 'required': True}}, 'rfdiffusion3': {'num_samples': {'type': 'integer', 'minimum': 1, 'maximum': 64}, 'sampler_preset': {'enum': ['binder_recommended', 'step_2p5', 'step_3p5', 'gamma_0p1', 'gamma_0p3']}}, 'esmfold2_design': {'num_designs': {'type': 'integer', 'minimum': 1, 'maximum': 4}, 'binder_length': {'type': 'integer', 'minimum': 50, 'maximum': 120, 'required': True}}}
    if family in special:
        return special[family]
    registered = default_registry().get(family)
    out = {}
    for (name, value) in (registered.allowed_params or {}).items() if registered is not None else ():
        if isinstance(value, list):
            out[name] = {'enum': value}
            continue
        (lo, hi) = value
        out[name] = {'type': 'integer', 'minimum': int(lo), 'maximum': int(hi)} if float(lo).is_integer() and float(hi).is_integer() and (hi > 1) else {'type': 'number', 'minimum': lo, 'maximum': hi}
    return out

def _capabilities(n_plans=12, notes=True):
    from trex.methods.official_defaults import view as omitted_defaults
    caps = {}
    for family in CAMPAIGN_FAMILIES:
        caps[family] = {'qualification_status': 'qualified', 'executable': family not in ({'esmfold2_full'} if notes else {'complexa_mcts', 'esmfold2_full'}), 'qualification_sha256': h('q', family), 'scope': {'target_profile_sha256': h('tp'), 'observation_profile': 'canonical_af2_binder_aligned', 'site_profile': 'TRIMER_SITE_LOWER'}, 'native_parameters': {'num_designs': {'type': 'integer', 'minimum': 1, 'maximum': 16, 'required': True}, 'length': {'type': 'integer', 'minimum': 80, 'maximum': 150}}, 'output_bound_semantics': {'kind': 'qualified_exact_parameter_bound', 'parameter': 'num_designs', 'default': 2}, 'control_support': {'stop': 'terminate_process_group', 'checkpoint': False, 'resume': False}, 'requires_parent_pdb': family in {'proteinmpnn_redesign', 'proton_pottsmpnn_redesign', 'structure_refilter'}, 'operator_id': f'{family}_default', 'lane_id': 'denovo', 'resource_class': 'high', 'runtime_bucket_id': f'rb_{family}'}
        if not caps[family]['executable']:
            caps[family]['unavailable_reason'] = 'qualification_status=qualification_only is not allowed in this campaign mode'
        if notes and family != 'proton_pottsmpnn_redesign':
            caps[family]['native_parameters'] = _native_domains(family)
        defaults = omitted_defaults(family, mcts_default='paper_app_i4_v1') if notes else None
        if defaults is not None:
            caps[family]['omitted_parameter_defaults'] = defaults
        if notes and family not in {'esmfold2_full', 'structure_refilter'}:
            caps[family]['runtime_evidence'] = _generator_evidence(family)
            caps[family]['limitations'] = list(LIMITATION_TEXT[:2 + len(family) % 2])
    caps['proton_pottsmpnn_redesign']['native_parameters']['center_plan_id'] = {'enum': [f"plan_{h('plan', i)[:40]}" for i in range(n_plans)]}
    return caps
PH_P1_QUALIFICATION = {'status': 'provisionally_qualified_for_bounded_pilot', 'receipt_id': h('ph_p1_receipt'), 'positive_controls': 4, 'positive_controls_PH_P1_numeric_pass': 1, 'limitations': ['1/4 controls pass the PH-P1 numeric gate (VHH 5M2I: pLDDT 93.5, ipTM 0.879, RMSD 0.44 A)', '3/4 controls fail on ipTM 0.11-0.20 (receptor 1AAA fragment 0.199, VHH 2BBB 0.118, VNAR C4 3CCC 0.113)', 'Antibody/receptor formats of 109-141 aa and their epitopes are not comparable to 50-120 aa de novo designs at the A110/C70 site', 'Gate thresholds unchanged (pLDDT >= 80, ipTM >= 0.80, RMSD < 2.5 A)'], 'not_evidence_of': ['calibration', 'specificity', 'pH behaviour', 'campaign yield'], 'applies_to': 'parents admitted at tier PH-P1; PH-P0 parents do not depend on this receipt', 'source': 'parent_supply.admission_detail_ref (field qualification)'}

def _observation_protocols():
    return {'canonical_af2_binder_aligned': {'kind': 'af2_refold', 'qualified': True, 'registered': True, 'role': 'canonical_primary_L'}, 'mouse_af2_refold': {'kind': 'mouse_refold', 'registered': True, 'role': 'advisory', 'lane': 'optional', 'protocol_spec_sha256': h('mouse'), 'execution': 'structure_refilter', 'qualified': True, 'executable': True, 'strict_or_SU': False, 'experimental_endpoints': 'unmeasured', 'unavailable_reason': None, 'qualification_status': 'qualified', 'qualification_sha256': h('mq'), 'attempt_cap_s': 3600}, 'esmfold2_complex_prediction': {'kind': 'complex_prediction', 'registered': True, 'role': 'advisory', 'lane': 'optional', 'protocol_spec_sha256': h('r'), 'execution': 'esmfold2_full', 'qualified': False, 'executable': False, 'strict_or_SU': False, 'experimental_endpoints': 'unmeasured', 'unavailable_reason': 'unqualified: receipt missing'}}

def _paired_group(index, *, complete):
    arms = []
    for lam in (0.0, 0.3, 0.4, 0.5):
        for seed in (0, 1):
            arms.append({'lambda': lam, 'solver_seed': seed, 'native_status': 'complete', 'canonical_evaluation_status': 'complete' if complete or lam < 0.4 else 'queued', 'canonical_evaluation_metrics': {'pLDDT': 82.123456 - lam, 'iPAE': 0.31, 'scRMSD': 1.9, 'ipTM': 0.71}, 'scores': {'H_stab': -12.5 + lam, 'final_potts_energy': -301.2, 'selective_energy': -2.1 - lam, 'S_self': -1.0, 'S_binder_neighbors': -0.7, 'S_target_neighbors': -0.4}, 'canonical_edit_count': 6, 'molecule_key': h('pmk', index, lam, seed), 'actual_mutations': [{'position': p, 'from': 'A', 'to': 'E'} for p in range(4)], 'design_key': h('dk', index, lam, seed), 'canonical_primary': True, 'source_ref': ref('result', f"proton_{h('pa', index, lam, seed)[:16]}"), 'canonical_evaluation_receipt_ref': ref('result', f"af2_{h('pl', index, lam, seed)[:16]}"), 'retention_diagnostic': {'status': 'tau_unfrozen', 'expansion_authorized': False}, 'matched_lambda0_contrast': {'canonical_evaluation_delta': {'pLDDT': -lam, 'scRMSD': 0.1 * lam}}, 'expansion_eligibility': {'status': 'tau_not_frozen'}, 'child_geometry': 'review_required'})
    return {'comparison_group_id': f"pg_{h('g', index)[:24]}", 'center_plan_id': f"pg_{h('g', index)[:24]}", 'parent_ref': ref('result', f"af2_{h('par', index)[:16]}"), 'parent_registration_id': h('reg', index), 'parent_admission': {'tier': 'PH-P1', 'status': 'admissible'}, 'original': {'L': {'pLDDT': 84.0, 'ipTM': 0.82, 'scRMSD': 1.8, 'iPAE': 0.3}, 'full_ecd_geometry': {'status': 'reviewed'}}, 'pinned_baseline': {'status': 'complete', 'scores': {'H_stab': -11.0, 'selective_energy': -1.2}}, 'family': 'H', 'stage': 'A', 'desired_direction': 'low_pH_OFF', 'solver_profile_id': 'proton_v6_low_pH_OFF_binder_v1', 'center': {'binder_position': 34, 'native_res_id': 35, 'placement_gap': -0.83}, 'mask': list(range(20, 52)), 'normalization': {'sdH': 1.2, 'sdSel': 0.4, 'spread_flags': {}}, 'arms': arms, 'pareto_diagnostic': {'status': 'incomplete_native_group', 'expansion_authorized': False}, 'coverage': {'paired_canonical_evaluation_complete': complete, 'missing': 0 if complete else 4}, 'experimental_pH_selectivity': 'unmeasured', 'expansion_enabled': False, 'tau_status': {'status': 'unfrozen', 'expansion_enabled': False}, 'retention_and_Pareto_status': 'unfrozen', 'detail_ref': ref('receipt', f"paired:pg_{h('g', index)[:24]}")}

def _plan(index):
    return {'center_plan_id': f"plan_{h('plan', index)[:40]}", 'parent_ref': ref('result', f"af2_{h('par', index)[:16]}"), 'family': 'HDE'[index % 3], 'stage': 'A', 'reservation_status': 'available', 'origin_parent_key': h('op', index), 'parent_admission': {'tier': 'PH-P1', 'status': 'admissible', 'reasons': [], 'raw_L': {'pLDDT': 84.0}}, 'proton_execution': {'request': {'mode': 'paired_qualification', 'runtime_manifest': '/x/' + h('m', index), 'parent_pdb': '/x/parent.pdb', 'center_plan': '/x/plan.json', 'parent_sha256': h('ps', index)}, 'python': '/x/python', 'parent_ref': ref('result', f"af2_{h('par', index)[:16]}"), 'origin_parent_key': h('op', index), 'root_ref': ref('result', 'root'), 'comparison_group_id': f"pg_{h('g', index)[:24]}", 'design_keys': [h('dk', index, a) for a in range(8)], 'stage': 'A', 'family': 'HDE'[index % 3], 'solver_profile_id': 'proton_v6_low_pH_OFF_binder_v1'}}

def _supply_signals():
    m = lambda v, **x: {'value': v, 'status': 'measured', **x}
    ph = {'PH_admissible_parents': m(3), 'PH_admissible_distinct_roots': m(2), 'pilot_coverage_shortfall': m({'parents': 1, 'root_clusters': 0}), 'cost_gpu_h_per_new_eligible_root': m(41.234567)}
    roots = {'distinct_root_clusters': m(37, complete=True, unclustered_root_designs=0), 'distinct_root_clusters_with_complete_canonical_L': m(29, rows_with_unknown_root=0, complete=True), 'distinct_root_clusters_with_strict': m(0, rows_with_unknown_root=0, complete=True), 'root_designs': m(260), 'records_with_unknown_origin': m(0), 'scope': {'tm_threshold': 0.6, 'pool_scope': 'binder_only_original_parent_backbones', 'receipt_sha256': h('roots')}}
    near = {'n_near_miss_canonical_evaluations': m(12), 'axes': {axis: {'n_failing': m(9), 'n_exclusive_boundary_unmet': m(0), 'min_gap_to_boundary': m(1.234567), 'median_gap_to_boundary': m(3.45678), 'unit': '0-100'} for axis in ('pLDDT', 'iPAE', 'binder_scRMSD')}, 'scope': 'complete canonical primary L near misses'}
    current = {'ph': ph, 'roots': roots, 'near_miss': near}
    from trex.decision_memory import change_vs_previous
    return {'profile': 'always_on_supply_signals_v1', **current, 'change_vs_previous': change_vs_previous(current, current), 'root_receipt': {'sha256': h('roots'), 'path': 'structural_root_receipts/x.json'}, 'ph_source': 'Proton lane admission pass of this snapshot (parent_supply.supply_summary); not recomputed', 'meaning': 'Supply evidence for the next decision; unknown is never zero.'}

def _structural_specification():
    """The structural campaign specification under the configured campaign goal, or a synthetic
    SU-only one when the test binds no target context."""
    import os
    from unittest.mock import patch
    from trex import structural_campaign
    if os.environ.get('TREX_TARGET_CONTEXT'):
        return structural_campaign.specification()
    goal = {'profile': 'su_per_worker_gpu_hour', 'secondary_goals': []}
    with patch('trex.campaign_objective.configured', lambda *args, **kwargs: goal):
        return structural_campaign.specification()

def build_context(*, n_rows=600, n_decisions=40, n_failing=10, n_open=6, n_cards=12, n_groups=6, n_plans=12, n_admitted=3, notes=True):
    """A project()-shaped structural context at realistic campaign scale (hash-bound)."""
    from trex import campaign_contract
    from trex.execution.campaign_runtime import observation_action_schema
    from trex.execution.control_actions import ACTION_SCHEMA
    from trex.identity import digest
    batch_ids = [f"{CANDIDATE_ID_PREFIX}{h('b', d)[:24]}" for d in range(n_decisions)]
    rows = []
    for index in range(n_rows):
        batch = batch_ids[index % n_decisions]
        rows.append(_l_row(index, batch) if index % 2 else _native_row(index, batch))
    l_refs = [r['ref'] for r in rows if r['family'] == 'structure_refilter']
    (capsules, batches) = ([], {})
    for (d, bid) in enumerate(batch_ids):
        open_batch = d >= n_decisions - n_open
        failing = n_decisions - n_open - n_failing <= d < n_decisions - n_open
        batches[bid] = _batch_summary(d, open_batch=open_batch, failure=failing, paired=d % 9 == 4)
        outcome = [r['ref'] for r in rows if r.get('batch_id') == bid and r['family'] == 'structure_refilter'][:16]
        capsules.append({'decision_id': f'tick:{d}', 'detail_ref': ref('receipt', 'episode:' + h('e', d)), 'source_snapshot_id': h('snap', d), 'status': 'unresolved' if open_batch else 'closed_with_execution_or_measurement_failures' if failing else 'admitted_measurements_complete', 'questions': [{'batch_id': bid, 'intent': 'evidence_acquisition', 'decision_question': 'Does this route add PH-admissible distinct roots in the lower groove? ' * 3}], 'actions': [{'action': 'continue', 'subject_ref': {'archive_id': ARCHIVE, 'kind': 'candidate', 'local_id': bid}, 'expected_information': '16 canonical L rows for a new route and per-axis deficits ' * 2}, {'action': 'extend', 'subject_ref': {'archive_id': ARCHIVE, 'kind': 'batch', 'local_id': bid}, 'expected_information': 'finish native outputs'}], 'families': [GENERATORS[d % len(GENERATORS)]], 'batch_coverage': {bid: batches[bid]}, 'dependencies': [l_refs[d * 3 % len(l_refs)], l_refs[(d * 3 + 1) % len(l_refs)]], 'outcome_refs': outcome, 'failure_refs': outcome[:1] if failing else [], 'failure_counts': {'failing_obligations': 1 if failing else 0, 'invalid_final_rows': 1 if failing else 0}, 'unresolved_refs': [], 'has_execution_or_measurement_failure': failing, 'interpretation': 'Committed action and receipt coverage, not hypothesis support or assay success.'})
    questions = [{'detail_ref': ref('hypothesis', f'hyp_{i:04d}_00'), 'hypothesis_id': f'hyp_{i:04d}_00', 'decision_question': 'Does a lower-groove RFD3 wave add PH-admissible distinct roots? ' * 4, 'intent': 'evidence_acquisition', 'recorded_lifecycle_status': 'active', 'recorded_question_status': 'unobserved', 'dependencies': [l_refs[i * 5 % len(l_refs)], l_refs[(i * 5 + 2) % len(l_refs)]], 'unresolved_dependencies': [], 'retention_reason': 'pending_execution' if i < 3 else 'active_question', 'interpretation': 'Recorded question/interpretation, not approval, execution or experimental evidence.'} for i in range(n_cards)]
    caps = _capabilities(n_plans=n_plans, notes=notes)
    groups = [_paired_group(i, complete=i % 3 != 0) for i in range(n_groups)]
    plans = [_plan(i) for i in range(n_plans)]
    rejections = [{'detail_ref': ref('receipt', f"decision_rejection:{h('rej', i)[:24]}"), 'role': 'supervisor', 'stage': 'transaction', 'code': 'missing_resource_lease', 'reason': 'Every selected candidate requires an explicit continue action with a resource lease', 'subject_ref': {'archive_id': ARCHIVE, 'kind': 'candidate', 'local_id': batch_ids[i]}, 'decision_id': f'tick:{i}', 'attempt': 0, 'source_snapshot_id': h('snap', i), 'recorded_at': 1790000000.0 + i, 'next_step': 'choose another supported action'} for i in range(8)]
    entries_refs = [ref('evidence', 'tick-x'), *[r['ref'] for r in rows], *[c['detail_ref'] for c in capsules], *[q['detail_ref'] for q in questions], *[g['detail_ref'] for g in groups], *[r['detail_ref'] for r in rejections]]
    supply_summary = {'PH_admissible_parents': {'value': 3, 'status': 'measured', 'by_tier': {'PH-P0': 0, 'PH-P1': 3, 'PH-P2': 0}, 'canonical_evaluations_assessed': len(l_refs), 'by_admission_status': {'admissible': 3, 'ineligible': len(l_refs) - 9, 'review_required': 6}}, 'PH_admissible_distinct_roots': {'value': 2, 'status': 'measured'}, 'pilot_coverage_shortfall': {'parents': {'value': 1, 'goal': 4, 'status': 'measured'}, 'root_clusters': {'value': 0, 'goal': 2, 'status': 'measured'}, 'status': 'measured', 'rule': 'never filled with PH-P3'}, 'cost_gpu_h_per_new_eligible_root': {'value': 41.234567, 'status': 'measured'}, 'ledger_revision': 900, 'experimental_pH_selectivity': 'unmeasured'}
    spec = _structural_specification()
    open_batches = batch_ids[n_decisions - n_open:]
    barrier = {'blocks_planning': bool(n_open), 'open_round_ids': [f'r_{b}' for b in open_batches], 'active_obligation_ids': [h('obl_active', b, i) for b in open_batches for i in range(16)], 'blocking_observation_ids': [], 'unquarantined_incomplete_ids': [h('inc', i) for i in range(n_failing)], 'evaluator_health': 'healthy', 'resource_violation': None, 'unacknowledged_overruns': []}
    evaluator = {'health': 'healthy', 'infrastructure_failure_streak': 0, 'signature_streak': None, 'degraded': None, 'outage_policy': None, 'canaries': {f'canary_{i}': {'status': 'passed', 'created_at': 1790000000.0 + i, 'finished_at': 1790000000.0 + i, 'outage_since': None} for i in range(max(1, n_failing // 2))}}
    context = {'profile': 'structural_campaign', 'card_profile': campaign_contract.CARD_PROFILE, 'archive_id': ARCHIVE, 'snapshot_id': h('snapshot'), 'ledger_revision': 900, 'ledger_sha256': h('ledger'), 'target': {'target_id': 'TRIMER_SITE_LOWER', 'chains': ['A', 'B', 'C'], 'hotspots': ['A110', 'C70'], 'observed_core_sha256': h('core'), 'residue_mapping': {f'A{i}': f'A{i + 5}' for i in range(152)}}, 'reviewed_priors': {'sha256': h('priors'), 'target': {'name': 'Synthetic soluble trimer', 'chains': 3, 'length_per_chain': 152}, 'objectives': {'panel_review': ['human pH 7.4 ON / pH 6.0 OFF', 'same-sequence mouse binding at pH 7.4']}, 'sources': {f's{i}': {'title': 'reviewed source ' * 4, 'url': 'https://example.org'} for i in range(6)}, 'claims': [{'id': f'c{i}', 'scope': 'prior', 'source_ids': ['s1'], 'text': 'Reviewed prior statement about the receptor-binding groove. ' * 3} for i in range(8)], 'interpretation': 'Reviewed prior information, not observations of these designs.'}, 'generation_conditioning': {'target_constraint': {'target_id': 'TRIMER_SITE_LOWER', 'chain_ids': ['A', 'B', 'C'], 'hotspots': ['A110', 'C70']}, 'meaning': 'Actual frozen generator conditioning.'}, 'goal': spec['campaign_goal'], 'success_hierarchy': spec['success_hierarchy'], 'method_cards': campaign_contract.method_cards(caps), 'capabilities': caps, 'capability_snapshot_sha256': digest(caps), 'observation_protocols': _observation_protocols(), 'advisory_observations': {'status': 'measured', 'rows': 4, 'pending': 1}, 'geometry_reviews': {'status': 'measured', 'rule_profile': None, 'computed': 0, 'existing': len(l_refs), 'failed': [], 'failed_count': 0}, 'summary_ref': ref('evidence', 'tick-x'), 'input_rows': rows, 'active_question_memory': questions, 'decision_episode_memory': capsules, 'previous_rejections': rejections, 'previous_rejections_coverage': {'shown': 8, 'total': 23, 'omitted': 15, 'order': 'newest_first'}, 'subject_watermark': {'ledger_revision': 900, 'ref': ref('receipt', 'ledger_subjects:900')}, 'detail_refs': entries_refs, 'context_indexes': {name: ref('receipt', 'index:' + name) for name in ('input_rows', 'decision_episodes', 'active_questions', 'paired_proton_groups', 'proton_plans')}, 'static_context_refs': {name: ref('receipt', f'{name}:{h(name)}') for name in ('reviewed_priors', 'method_cards', 'capability_notes')}, 'input_row_coverage': {'shown': len(rows), 'total': len(rows)}, 'evaluation_state': {'profile': 'sequence_evaluation_batches', 'archive_id': ARCHIVE, 'revision': 900, 'barrier': barrier, 'evaluator': evaluator, 'spent_gpu_h': 412.5, 'reserved_gpu_h': 31.0, 'total_gpu_h': 2000.0, 'ph_limits': {'max_fraction': 0.1, 'reserved_gpu_h': 200.0}, 'ph_spent_plus_committed': 12.0, 'batches': batches}, 'parent_supply': {'status': 'campaign_canonical_L_auto_admission', 'PH_admissible_parent_count': 3, 'ph_p1_qualification': copy.deepcopy(PH_P1_QUALIFICATION), 'PH_admissible_parent_count_source': 'canonical_L_admission_supply_summary', 'PH_admissible_distinct_roots': 2, 'registered_admissible_parent_count': 3, 'registry_total': 8, 'known_root_clusters': 2, 'unclustered_parents': 0, 'pilot_coverage_shortfall': supply_summary['pilot_coverage_shortfall'], 'pilot_budget': {'status': 'measured', 'pilot_status': 'fits', 'existing_stage_A_blocks_in_ledger': 2, 'new_blocks_to_reserve': 2, 'per_block_commitment': {'native_gpu_h': 4.0, 'L_gpu_h': 8.0}}, 'supply_summary': supply_summary, 'admission_snapshot_id': h('adm'), 'admission_detail_ref': ref('receipt', 'ph_admission:' + h('adm')), 'admission_counts': {'admissible': 3, 'ineligible': len(l_refs) - 9, 'review_required': 6}, 'admissions': [{'parent_key': h('pk', i), 'local_ref': l_refs[i], 'canonical_evaluation_ref': l_refs[i], 'status': 'admissible' if i < n_admitted else 'review_required', 'tier': 'PH-P1', 'geometry': 'review_required', 'reasons': ['full_target_geometry_not_resolved'], 'lineage': 'campaign_denovo', 'root_cluster': f'root_{i}', 'registration_id': h('reg', i)} for i in range(40)], 'lane_status': 'available', 'lane_reasons': [], 'unavailable_registry_items': [{'kind': 'center_plan', 'center_plan_id': h('u', i), 'stale': True, 'reservation_status': 'unreserved', 'reason': 'PlanStale: source changed'} for i in range(6)], 'roots_status': 'available', 'retired_center_plans': [{'center_plan_id': h('ret', i), 'reason': 'stale_source', 'retired_at': 1790000000.0} for i in range(3)], 'stage_A_preparation': {'status': 'enabled', 'jobs': [{'parent_key': h('pk', i), 'status': 'complete'} for i in range(6)]}, 'parents': [{'ref': l_refs[i], 'admission': {'status': 'admissible' if i < 3 else 'review_required', 'tier': 'PH-P1'}, 'root_cluster': f'root_{i}', 'geometry': 'review_required'} for i in range(8)], 'cost_denominator': {'spent_worker_GPU_h': 412.5}, 'measurement_coverage': batches}, 'proton_plans': plans, 'paired_proton_groups': groups, 'utilization': {'status': 'measured', 'allocated_observed_gpu_h': 384.0, 'busy_fraction': 0.61, 'idle_gpu_h_by_cause': {'awaiting_llm': 9.5, 'committed_tranche_barrier': 121.25, 'ready_L_dispatch_delay': 0.75, 'startup': 0.3}, 'scope': 'controller-observed worker GPU allocation (sampled segments)'}, 'action_schema': {**ACTION_SCHEMA, **observation_action_schema(_observation_protocols())}, 'dispatch_slots': 4, 'current_time_unix': 1790000000.0, 'allocation_remaining_wall_s': 320000.0, 'review_scope': 'drained_tranche_planning', 'decision_instruction': 'Launch at most dispatch_slots new candidates: each launch needs a ranked candidate decision AND a continue action with its resource_increment. dispatch_slots is how many launches the controller will accept now; when every worker is busy it is one lookahead launch that starts as soon as the next worker frees.', 'subjects': {'campaign': {'archive_id': ARCHIVE, 'kind': 'campaign', 'local_id': 'TRIMER_SITE_LOWER'}, 'batches': [{'archive_id': ARCHIVE, 'kind': 'batch', 'local_id': b} for b in batch_ids]}, 'leases': {b: {'cap_gpu_h': 4.0, 'charged_gpu_h': 3.2, 'lease_expires_at': 1800000000.0, 'next_review_after_s': 3600, 'lease_revision': 1, 'stop_requested': False, 'dispatch_state': 'running' if batches[b]['dispatch_state'] == 'running' else 'finished'} for b in batch_ids}}
    context['generation_conditioning']['target_constraint_sha256'] = digest(context['generation_conditioning']['target_constraint'])
    context['supply_signals'] = _supply_signals()
    context['decision_focus'] = {'comparison_scope': 'previous archived decision input', 'previous_snapshot_id': h('prev'), 'changes': {'added_count': 40, 'changed_count': 3, 'added_refs': entries_refs[-16:], 'changed_refs': entries_refs[:3], 'refs_shown_limit_per_kind': 16}, 'bottlenecks': ['PH parent eligibility is unassessed; numeric thresholds alone grant no admission.'], 'tail': {'unselected_sequences_per_batch_sum': n_decisions, 'scope': 'Sum over batches.'}, 'resources': {'total_GPU_h': 2000.0, 'spent_GPU_h': 412.5, 'reserved_GPU_h': 31.0, 'remaining_before_protected_ph_GPU_h': 1556.5}, 'affordable_options': {'qualified_families': [f for (f, c) in caps.items() if c['executable']], 'canonical_evaluation_per_attempt_cap_gpu_h': 0.25, 'canonical_evaluation_max_attempts_per_sequence': 2, 'canonical_evaluation_reservation_per_unique_sequence_gpu_h': 0.5, 'initial_tranche_max_unique_sequences': 16, 'canonical_evaluation_initial_batch_reservation_gpu_h': 8.0}, 'portfolio': {'status': 'selector_not_yet_qualified', 'PH_supply': 'task_context.supply_signals.ph'}}
    context['context_sha256'] = digest(context)
    return context

def evidence(context):
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    families = list(GENERATORS)
    base = replace(_empty_evidence(), tick_id='tick-x', target_id='TRIMER_SITE_LOWER', state_label='stalled',  axis_stats={a: {'n': 300, 'p25': 1.1, 'median': 2.2, 'p75': 3.3} for a in ('pLDDT', 'iPAE', 'binder_scRMSD')}, task_context=context)
    return base

def active_cards(n):
    r = ref('result', f"af2_{h('l', 1)[:16]}")
    return [{'hypothesis_id': f'hyp_{i:04d}_00', 'tick_created': i, 'evidence_refs': ['task_context.supply_signals', citation(r)], 'intent': 'evidence_acquisition', 'comparison_refs': [{'ref': r}], 'requested_observations': [{'request_id': 'L_new_1', 'kind': 'af2_refold', 'protocol_id': 'canonical_af2_binder_aligned', 'input_role': 'generated_descendants'}], 'description': 'Lower-groove RFD3 backbones with longer helices may reduce binder self-RMSD deficits ' * 3, 'proposals': [{'method_family': family, 'config_delta': {'rfdiffusion3': {'num_designs': 8}}.get(family, {}), 'execution_parent_ref': None} for family in ['rfdiffusion3']]} for i in range(n)]

def supervisor_inputs(context, n_cards=4, families_per_card=2):
    """This tick's cards and their built candidates (ActionCandidate/HypothesisCard objects)."""
    from trex import campaign_contract
    from trex.planner import _materialize_cards
    from trex.schemas import ActionCandidate, hypothesis_comparison_refs
    cards = []
    for raw in active_cards(n_cards):
        raw = copy.deepcopy(raw)
        for key in ('reasoning_trace', 'decision_question', 'expected_information', 'outcomes', 'target_id', 'card_profile', 'claim', 'rationale', 'primary_comparison_ref', 'assessment_history', 'contradiction_points', 'descendants_evaluated', 'last_evaluated_tick', 'mode_affinity', 'predicted_metric_changes', 'preserve_constraints', 'question_status', 'status', 'support_points', 'ttl_ticks'):
            raw.pop(key, None)
        raw['description'] = 'Would another generation wave add distinct canonical-strict roots? Compare new sequences with the recorded structural baseline. Measure distinct roots and per-axis canonical-L deficits before choosing whether to continue this family or change sampling settings. If structural diversity does not increase, reconsider the route; prediction quality alone does not establish pH selectivity.'
        raw['comparison_refs'] = [{'ref': ref, **({'primary': True} if i == 0 else {})} for (i, ref) in enumerate(hypothesis_comparison_refs(raw))]
        raw['proposals'] = [{'method_family': family, 'config_delta': {'num_designs': 8}} for family in GENERATORS[:families_per_card]]
        for key in ('recommended_action_families', 'config_delta_suggestions', 'execution_parent_ref', 'no_comparison_reason'):
            raw.pop(key, None)
        cards.append(raw)
    hypotheses = _materialize_cards({'cards': cards}, target_id='TRIMER_SITE_LOWER', tick_id=99)
    candidates = []
    for hyp in hypotheses:
        for proposal in hyp.proposals:
            family = proposal['method_family']
            contract = {**campaign_contract.intent_fields(hyp), 'intent': hyp.intent, 'comparison_refs': hyp.comparison_refs, 'primary_comparison_ref': hypothesis_comparison_refs(hyp)[0], 'execution_parent_ref': None, 'requested_observations': hyp.requested_observations, 'snapshot_id': context['snapshot_id'], 'parent_selection_source': 'de_novo', 'frozen_parent': None, 'frozen_metric_reference': None, 'frozen_parent_basis': 'de_novo'}
            candidates.append(ActionCandidate(candidate_id=CANDIDATE_ID_PREFIX + h(hyp.hypothesis_id, family)[:24], hypothesis_refs=[hypothesis_ref(hyp, archive_id=ARCHIVE)], parent_result_id=None, method_family=family, config_delta={'num_designs': 8}, intent_contract=contract))
    return (hypotheses, candidates)
# Test-only forcing allowance for current cards plus fixed lookup guidance.
# Real profile/request/lookup budgets are unchanged.
CURRENT_CARDS_ALLOWANCE = 9216

def forcing_bytes(role):
    """The smallest budget a ladder test forces ``role`` to (default core; Supervisor + cards)."""
    # Use the 150k pressure case: a core-sized fixture ceiling is below the
    # mandatory payload and belongs in rejection tests.
    return 150000 + (CURRENT_CARDS_ALLOWANCE if role == 'supervisor' else 0)

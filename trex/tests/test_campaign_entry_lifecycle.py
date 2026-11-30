"""Campaign parsing, refinement recipes, export gates, tau freeze, Foldseek settings and the restart loop.

One focused test (or a few) per behaviour. Synthetic fixtures only, plus one excerpt of a
real PXDesign frozen pose; no GPU, native method or LLM runs.
"""
from __future__ import annotations
from trex.schemas import ActionCandidate
import copy
import dataclasses
import json
import os
import subprocess
import uuid
from pathlib import Path
from types import SimpleNamespace
import pytest
from trex.identity import digest
ROOT = Path(__file__).resolve().parents[2]

def _profile(monkeypatch, goal=None, observation=None):
    for (key, value) in (('TREX_CAMPAIGN_GOAL_PROFILE', goal), ('TREX_CANONICAL_OBSERVATION_PROFILE', observation)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)

def _candidate(family='structure_refilter'):
    from trex.schemas import ActionCandidate
    return ActionCandidate(candidate_id='c1', parent_result_id='p1', method_family=family, config_delta={}, hypothesis_refs=[])

def test_parser_context_carries_the_campaign_hotspots_on_campaign_profiles(monkeypatch):
    from trex.execution.result_processing import _build_parser_context
    from trex.schemas import TargetConstraint
    target = TargetConstraint('TRIMER_SITE_LOWER', 'protein', chain_ids=['A', 'B', 'C'], hotspots=['A110', 'C70'])
    kwargs = dict(candidate=_candidate(), runtime_bucket_id='rb', target=target, tick_id='t', parent_pdb_path='', parent_result_id='p1', target_chains_csv='A,B,C', binder_chain='D', parent_method_family='pxdesign', artifact_archive_dir='')
    _profile(monkeypatch, 'structural_campaign', 'canonical_af2_binder_aligned')
    assert _build_parser_context(**kwargs).hotspots == ('A110', 'C70')
    _profile(monkeypatch, 'target_frame_campaign', 'canonical_af2_target_aligned')
    assert _build_parser_context(**kwargs).hotspots == ('A110', 'C70')
    _profile(monkeypatch, None, 'canonical_af2_binder_aligned')
    assert _build_parser_context(**kwargs).hotspots == ('A110', 'C70')
    _profile(monkeypatch, None, None)
    assert _build_parser_context(**kwargs).hotspots == ('A110', 'C70')

def _identical_trimer_report(tmp_path):
    """Identical subunits (target numbering 6..19) + a binder, as the runner reports them."""
    from trex.tests.fixtures.observation_structures import binder, trimer, write_pdb
    author = list(range(6, 6 + len('ARNDEQKHILMFST')))
    write_pdb(tmp_path / 'af2_input.pdb', {**trimer(numbers=author), 'D': binder()})
    write_pdb(tmp_path / 'pred.pdb', {**trimer(), 'D': binder()})
    report = {'input_pdb': 'af2_input.pdb', 'target_chain': 'A,B,C', 'binder_chain': 'D', 'metric_scope': {'physical_export_lengths': [14, 14, 14, 8]}, 'metrics': {'plddt': 0.93, 'i_pae': 0.12, 'binder_scrmsd_ca': 0.8, 'iptm': 0.8, 'predicted_pdb': 'pred.pdb'}}
    (tmp_path / 'af2_refilter_result.json').write_text(json.dumps(report))
    return tmp_path

def _parse(directory, hotspots=()):
    from trex.output_parsers.af2_refilter import parse_af2_refilter_output
    from trex.output_parsers.types import ParserContext
    ctx = ParserContext(target_id='t', runtime_bucket_id='rb', candidate_id='c', parent_ids=['c'], method_family='structure_refilter', parent_result_id='p', target_chains_csv='A,B,C', binder_chain='D', hotspots=tuple(hotspots))
    return parse_af2_refilter_output(directory, ctx)[0]

def test_site_diagnostics_never_change_metrics_and_segment_order_is_campaign_only(tmp_path, monkeypatch):
    monkeypatch.delenv('TREX_AF2_HOTSPOTS', raising=False)
    directory = _identical_trimer_report(tmp_path)
    # Hold measurement/protocol identity fixed while varying geometry's profile branch.
    monkeypatch.setenv('TREX_AF2_PROTOCOL', 'af2_refold')
    _profile(monkeypatch, 'structural_campaign', 'canonical_af2_binder_aligned')
    plain = _parse(directory)
    sited = _parse(directory, ('A6', 'C19'))
    assert plain.bins['af2_residue_numbering'] == 'verified_runner_segment_order'
    assert 'af2_site_status' not in plain.bins
    assert sited.bins['af2_site_status'].split('@')[0] in {'direct_contact_5A', 'near_site_10A', 'off_site_gt_10A'}
    extra = {k: v for (k, v) in sited.metrics.items() if not k.startswith('af2_hotspot_')}
    assert extra == plain.metrics
    assert {k: v for (k, v) in sited.bins.items() if not k.startswith('af2_site_')} == {k: v for (k, v) in plain.bins.items() if not k.startswith('af2_site_')}

@pytest.fixture
def paper_mcts(monkeypatch):
    monkeypatch.setenv('TREX_COMPLEXA_MCTS_DEFAULT', 'paper_app_i4_v1')
    monkeypatch.setenv('TREX_COMPLEXA_REWARD_CONTRACT', 'confidence_reward')
    monkeypatch.delenv('TREX_COMPLEXA_MAX_BATCH_SIZE', raising=False)

def _overrides(delta):
    from trex.backends.complexa import build_complexa_overrides
    return build_complexa_overrides(family='complexa_mcts', candidate_id='c', config_delta=delta, target_id='T', run_name='r', repo=Path('/opt/complexa'), campaign_seed=1)

@pytest.mark.parametrize('delta,expected_refinement', [({'n_greedy_iters': 20}, {'n_greedy_iters': 20}), ({'enable_greedy_optimization': True}, {'enable_greedy_optimization': True}), ({'greedy_percentage': 8}, {})])
def test_recipe_fills_every_omitted_refinement_member(paper_mcts, delta, expected_refinement):
    from trex.backends.complexa import effective_complexa_config
    from trex.methods import official_defaults as od
    effective = effective_complexa_config('complexa_mcts', delta)
    assert effective['refinement_algorithm'] == 'sequence_hallucination'
    assert effective['greedy_percentage'] == delta.get('greedy_percentage', 5)
    assert {k: effective[k] for k in expected_refinement} == expected_refinement
    overrides = _overrides(delta)
    assert '++generation.refinement.algorithm=sequence_hallucination' in overrides
    assert f"++generation.refinement.greedy_percentage={float(delta.get('greedy_percentage', 5))}" in overrides
    rows = od.view('complexa_mcts')
    for name in ('refinement_algorithm', 'greedy_percentage'):
        if name not in delta:
            assert od.omitted_refinement_value('complexa_mcts', name, delta, rows[name]) == effective[name]

def test_explicit_disable_still_fills_no_refinement_value_and_legacy_is_unaffected(paper_mcts, monkeypatch):
    from trex.backends.complexa import effective_complexa_config
    from trex.methods import official_defaults as od
    off = effective_complexa_config('complexa_mcts', {'refinement_algorithm': ''})
    assert off['refinement_algorithm'] == '' and 'greedy_percentage' not in off
    assert '++generation.refinement.algorithm=null' in _overrides({'refinement_algorithm': ''})
    rows = od.view('complexa_mcts')
    assert od.omitted_refinement_value('complexa_mcts', 'greedy_percentage', {'refinement_algorithm': ''}, rows['greedy_percentage']) == 1
    assert not od.refinement_explicitly_disabled({'refinement_algorithm': '', 'n_greedy_iters': 3})
    assert od.refinement_explicitly_disabled({'refinement_algorithm': '', 'n_greedy_iters': 0})
    from trex.campaign_contract import native_parameters
    cap = {'native_parameters': {'greedy_percentage': {'minimum': 1.0, 'maximum': 10.0}, 'n_greedy_iters': {'type': 'integer', 'minimum': 0, 'maximum': 30}}}
    with pytest.raises(ValueError, match='Outside qualified native domain'):
        native_parameters(cap, {'greedy_percentage': 12.0})
    monkeypatch.setenv('TREX_COMPLEXA_MCTS_DEFAULT', 'native_generic')
    assert effective_complexa_config('complexa_mcts', {'n_greedy_iters': 20}) == {'n_greedy_iters': 20}
    assert od.fill_initial('complexa_mcts', {'n_greedy_iters': 20}) == {'n_greedy_iters': 20}

ORIGINAL_PUBLIC_DEFAULTS = {'complexa_best_of_n': ({'nsteps': 400, 'nsamples': 4, 'replicas': 4}, 400 * 4 * 4), 'complexa_mcts': ({'nsteps': 400, 'nsamples': 4, 'n_simulations': 8}, 400 * 4 * 8)}

def test_legacy_defaults_equal_the_original_public_table_in_git_if_available():
    try:
        text = subprocess.run(['git', '-C', str(ROOT), 'show', '43afc9e:trex/capability_registry.py'], capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        pytest.skip('original public revision 43afc9e is not in this checkout')
    for (family, (defaults, _)) in ORIGINAL_PUBLIC_DEFAULTS.items():
        assert f'"{family}": {json.dumps(defaults)},' in text

from trex.tests.fixtures.campaign_entry_lifecycle import (  # noqa: F401
    _launch,
    FAKE_CONTROLLER,
    _restart_script,
)


def test_drain_status_reads_the_latest_receipt(tmp_path, capsys):
    from trex import campaign_entry as ce
    run = tmp_path / 'run'
    (run / 'post').mkdir(parents=True)
    args = SimpleNamespace(run=run)
    assert ce.drain_status(args) == 3 and 'no_drain_receipt' in capsys.readouterr().out

    def receipt(name, status, started, schema=ce.DRAIN_SCHEMA):
        (run / 'post' / name).write_text(json.dumps({'schema': schema, 'status': status, 'started_at': started}))
    receipt('drain_1.json', 'drained', 100.0)
    assert ce.drain_status(args) == 0
    receipt('drain_2.json', 'incomplete', 200.0)
    assert ce.drain_status(args) == 3
    receipt('drain_3.json', 'drained', 300.0)
    assert ce.drain_status(args) == 0
    receipt('drain_4.json', 'running', 400.0)
    assert ce.drain_status(args) == 3
    receipt('drain_5.json', 'drained', 500.0, schema='other')
    assert ce.drain_status(args) == 3 and 'invalid_receipt' in capsys.readouterr().out

def test_export_gate_names_both_operator_choices():
    from trex.proton.tau_operator import export_gate
    totals = {'offered': 3, 'L_complete': 2, 'L_pending': 1, 'canonical_evaluation_incomplete': 0, 'not_evaluated': 0}
    view = {'archive': '/a', 'blinding_status': 'blinded_pending_tau_freeze', 'lambda_positive_results': {'totals': totals}}
    message = export_gate(view)
    assert 'tau-freeze --archive /a' in message and 'tau-unblind-forfeit --archive /a' in message
    assert 'post_export' not in message and message.startswith('REFUSED: 3 lambda>0')
    for status in ('not_configured', 'unblinded_by_tau_freeze', 'unblinded_by_operator_forfeit', 'disabled_by_policy'):
        assert export_gate({**view, 'blinding_status': status}) is None
    assert export_gate({**view, 'lambda_positive_results': {'totals': {**totals, 'offered': 0}}}) is None

def _archive_without_proton(tmp_path):
    from trex.execution.tranches import TrancheLedger
    root = tmp_path / 'archive'
    root.mkdir()
    (root / 'archive_identity.json').write_text(json.dumps({'schema': 'trex.archive-identity.v1', 'archive_id': str(uuid.uuid4())}))
    (target, evaluator) = ({'target_id': 'T'}, {'revision_sha256': digest('r')})
    (root / 'tranche_controller_config.json').write_text(json.dumps({'observation_profile': 'canonical_af2_binder_aligned', 'target_profile': target, 'evaluator_profile': evaluator}))
    TrancheLedger(root).initialize(total_gpu_h=10.0, L_cap_gpu_h=0.05, target_profile_sha256=digest(target), evaluator_profile_sha256=digest(evaluator))
    return root

def test_tau_status_on_an_archive_without_a_ph_lane(tmp_path):
    from trex.proton.tau_operator import export_gate, status
    view = status(_archive_without_proton(tmp_path))
    assert view['blinding_status'] == 'not_configured'
    assert view['tau_status']['status'] == 'not_applicable' and view['tau_status']['expansion_enabled'] is False
    assert export_gate(view) is None

def test_tau_freeze_cli_reports_expected_errors_as_json(tmp_path, capsys):
    from trex.proton.tau_operator import _freeze_command
    root = _archive_without_proton(tmp_path)
    args = SimpleNamespace(archive=root, tau='{"pLDDT": 3, "ipTM": 0.05, "scRMSD": 0.5}', reviewer='r', rationale='fixture rationale long enough', receipt=None)
    assert _freeze_command(args) == 2
    out = json.loads(capsys.readouterr().out)
    assert out['status'] == 'error' and out['frozen'] is False and ('calibration receipt' in out['reason'])
    assert _freeze_command(SimpleNamespace(**{**vars(args), 'tau': '[1, 2]'})) == 2
    assert 'JSON object' in json.loads(capsys.readouterr().out)['reason']
    assert _freeze_command(SimpleNamespace(**{**vars(args), 'receipt': tmp_path / 'missing.json'})) == 2
    assert json.loads(capsys.readouterr().out)['error_type'] in {'FileNotFoundError', 'ValueError'}

def test_freeze_refuses_a_receipt_of_another_observation_or_solver_profile_before_writing(tmp_path):
    from trex.proton import calibration as cal
    from trex.proton.profiles import FROZEN_SHA256
    from trex.tests.fixtures.proton_calibration import LOW_PH_OFF_SHA, freeze
    other_solver = next((sha for sha in FROZEN_SHA256.values() if sha != LOW_PH_OFF_SHA))
    for (name, kwargs, match) in (('obs', {'observation_profile': 'canonical_af2_target_aligned'}, 'observation profile'), ('solver', {'solver_profile_sha256': other_solver}, 'solver profile')):
        with pytest.raises(ValueError, match=match):
            freeze(tmp_path / name, **{'observation_profile': 'canonical_af2_binder_aligned', 'solver_profile_sha256': LOW_PH_OFF_SHA, **kwargs})
        assert not (cal.tau_root(tmp_path / name) / 'freeze_manifest.json').exists()
    manifest = freeze(tmp_path / 'ok', observation_profile='canonical_af2_binder_aligned', solver_profile_sha256=LOW_PH_OFF_SHA)
    assert manifest['temporal_status'] == 'prospective'

def test_root_map_uses_the_configured_foldseek(tmp_path, monkeypatch):
    from trex import structural_roots
    monkeypatch.delenv('TREX_FOLDSEEK_BIN', raising=False)
    assert structural_roots.configured_foldseek_binary() == 'foldseek'
    monkeypatch.setenv('TREX_FOLDSEEK_BIN', '/opt/tools/foldseek')
    assert structural_roots.configured_foldseek_binary() == '/opt/tools/foldseek'
    assert structural_roots.configured_foldseek_binary(SimpleNamespace(foldseek_binary='/x/fs')) == '/x/fs'
    seen = {}
    monkeypatch.setattr(structural_roots, 'campaign_root_clusters', lambda archive, **kw: seen.update(kw) or 'map')
    adapter = SimpleNamespace(archive='A', origin='o', target=SimpleNamespace(target_id='T', chain_ids=['A']), target_pdb=None, ledger=SimpleNamespace(read=lambda : {}))
    assert structural_roots.adapter_root_clusters(adapter) == 'map'
    assert seen['foldseek_binary'] == '/opt/tools/foldseek'

def test_runtime_profile_exports_the_installation_foldseek(tmp_path):
    from trex import campaign_entry as ce
    run = tmp_path / 'run'
    run.mkdir()
    source = tmp_path / 'install.env'
    source.write_text('TREX_FOLDSEEK_BIN=/opt/fs/foldseek\n')
    ce.write_installation_profile(run, source, {'TREX_FOLDSEEK_BIN': '/opt/fs/foldseek'})
    ce.write_runtime_profile(run, {'TREX_REPO_ROOT': str(run / 'source')})
    env = {k: v for (k, v) in os.environ.items() if not k.startswith('TREX_')}
    out = subprocess.run(['bash', '-c', f"""source {run / 'runtime.env'}; bash -c 'echo "$TREX_FOLDSEEK_BIN"'"""], env=env, capture_output=True, text=True, timeout=30)
    assert out.stdout.strip() == '/opt/fs/foldseek'
    ce.write_launch_scripts(run, _launch(), python='/opt/py', foldseek='/opt/fs/foldseek', dry_run=True)
    launch = (run / 'launch.sbatch').read_text()
    assert launch.index('source "$RUN/runtime.env"') < launch.index('trex.cli design')

def test_real_pxdesign_pose_with_terminal_oxt_is_backbone_only(tmp_path):
    from trex.proton.encoding import SIDECHAIN_FREE, backbone_only
    from trex.proton.structures import read_parent
    from trex.tests.fixtures.pxdesign_oxt_pose import PDB_TEXT
    pose = tmp_path / 'pxdesign_pose.pdb'
    pose.write_text(PDB_TEXT)
    design = read_parent(pose, 'D', ('A', 'B', 'C'), require_sidechains=False)
    rows = design['chains']['D']
    assert len(rows) == 80 and 'OXT' in rows[-1]['atoms']
    assert not all((set(r['atoms']) <= SIDECHAIN_FREE for r in rows))
    assert backbone_only(design, 'D')
    moved = copy.deepcopy(design)
    moved['chains']['D'][3]['atoms']['OXT'] = rows[-1]['atoms']['OXT']
    assert not backbone_only(moved, 'D')
    side = copy.deepcopy(design)
    side['chains']['D'][5]['atoms']['CG'] = rows[5]['atoms']['CA']
    assert not backbone_only(side, 'D')

def _with_terminal_oxt(module, monkeypatch, *, extra_sidechain=False):
    from trex.tests.fixtures.proton_multichain import atom
    original = module.write

    def write(path, residues, *, backbone_only_chain=None, shift=0.0):
        out = original(path, residues, backbone_only_chain=backbone_only_chain, shift=shift)
        if backbone_only_chain:
            (chain, number, resname, (x, y, z)) = [r for r in residues if r[0] == backbone_only_chain][-1]
            lines = out.read_text().replace('END\n', '').splitlines()
            lines.append(atom(9001, 'OXT', resname, chain, number, x + 1.4, y, z))
            if extra_sidechain:
                lines.append(atom(9002, 'CG', resname, chain, number, x - 1.4, y, z))
            out.write_text('\n'.join(lines) + '\nEND\n')
        return out
    monkeypatch.setattr(module, 'write', write)

def test_pxdesign_parent_with_terminal_oxt_gets_a_tier_and_the_context(tmp_path, monkeypatch):
    from trex.af2_observation import file_sha256
    from trex.proton import encoding
    from trex.proton.registry import admit_campaign_parents
    from trex.proton.structures import child_input, read_parent
    from trex.tests.fixtures import proton_encoding_prediction_context as d40
    _with_terminal_oxt(d40, monkeypatch)
    (controller, frozen, prediction) = d40._parent_with_L(tmp_path / 'px', monkeypatch, family='pxdesign')
    assert 'OXT' in Path(frozen['path']).read_text()
    [entry] = admit_campaign_parents(controller)['entries']
    assert entry['status'] == 'admissible', entry['details']
    assert entry['tier'] and entry['encoding_context'] == {'profile_id': encoding.AF2_PREDICTION, 'pose_sha256': file_sha256(prediction)}
    design = read_parent(Path(frozen['path']), 'D', ('A', 'B', 'C'), require_sidechains=False)
    receipt = child_input(design, 'D', 'GGG', tmp_path / 'child.pdb')
    assert receipt['structure_kind'] == 'sequence_threaded_parent_backbone_not_prediction'
    assert 'OXT' not in ''.join((line for line in (tmp_path / 'child.pdb').read_text().splitlines() if line[21:22] == 'D'))
    monkeypatch.undo()
    (rfd3, _, _) = d40._parent_with_L(tmp_path / 'rfd3', monkeypatch, family='rfdiffusion3')
    assert admit_campaign_parents(rfd3)['entries'][0]['status'] == 'admissible'
    _with_terminal_oxt(d40, monkeypatch, extra_sidechain=True)
    (side, _, _) = d40._parent_with_L(tmp_path / 'side', monkeypatch, family='pxdesign')
    [bad] = admit_campaign_parents(side)['entries']
    assert bad['status'] == 'incomplete' and 'files_verified' in bad['admission']['reasons']
    assert any(('neither full-atom nor backbone-only' in d for d in bad['details']))

def test_one_core_family_drift_leaves_the_others_planning(tmp_path, monkeypatch):
    from trex.execution import campaign_runtime as runtime
    from trex.methods.resolve import RESOLVED_METHODS_FILE
    from trex.tests.fixtures.methods_registry_and_resolver import make_adapter, profile_env
    from trex.backend_extensions import clear_backend_adapter_cache
    profile_env(monkeypatch, False)
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', '')
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    clear_backend_adapter_cache()
    (tmp_path / 'archive').mkdir()
    adapter = make_adapter(tmp_path, monkeypatch=monkeypatch, modern=False, families=['complexa_beam', 'complexa_mcts'], statuses={'complexa_beam': 'qualified', 'complexa_mcts': 'qualified'})
    first = runtime.capabilities(adapter)
    assert first['complexa_beam']['executable'] and first['complexa_mcts']['executable']
    frozen = (tmp_path / 'archive' / RESOLVED_METHODS_FILE).read_text()
    runtime_file = tmp_path / 'complexa_mcts_runtime.bin'
    runtime_file.write_text('replaced on a shared fileset')
    drifted = runtime.capabilities(adapter)
    assert drifted['complexa_beam'] == first['complexa_beam']
    assert drifted['complexa_mcts']['executable'] is False
    assert drifted['complexa_mcts']['unavailable_reason'].startswith('runtime_drift: ValueError: Native runtime differs')
    assert (tmp_path / 'archive' / RESOLVED_METHODS_FILE).read_text() == frozen
    runtime_file.write_text('complexa_mcts')
    assert runtime.capabilities(adapter) == first
    receipt = Path(adapter.config['campaign']['capabilities']['complexa_mcts']['qualification_receipt'])
    saved = receipt.read_bytes()
    receipt.unlink()
    gone = runtime.capabilities(adapter)
    assert gone['complexa_mcts']['unavailable_reason'].startswith('receipt_drift') and gone['complexa_beam']['executable']
    receipt.write_bytes(saved)
    assert runtime.capabilities(adapter) == first
    (tmp_path / 'fresh' / 'archive').mkdir(parents=True)
    fresh = make_adapter(tmp_path / 'fresh', monkeypatch=monkeypatch, modern=False, families=['complexa_beam', 'complexa_mcts'], statuses={'complexa_beam': 'qualified', 'complexa_mcts': 'qualified'})
    (tmp_path / 'fresh' / 'complexa_mcts_runtime.bin').write_text('drifted before the first tick')
    with pytest.raises(ValueError, match='runtime_drift'):
        runtime.capabilities(fresh)

def test_evaluator_closure_drift_still_blocks(tmp_path, monkeypatch):
    from trex.methods.registry import MethodRegistry
    from trex.methods.resolve import CampaignMethods, ReceiptVerifier, resolve
    from trex.tests.fixtures.methods_registry_and_resolver import CONTROLS
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    (target, evaluator) = ({'target_id': 't'}, {'revision_sha256': digest('r')})
    runtime_file = tmp_path / 'evaluator_runtime.bin'
    runtime_file.write_text('af2')
    body = {'schema': 'trex.method-qualification.v1', 'status': 'qualified', 'method_family': 'structure_refilter', 'scope': 'fixture', 'target_profile_sha256': digest(target), 'evaluator_profile_sha256': digest(evaluator), 'native_sources': {}, 'runtime_files': {str(runtime_file): digest('not the file')}, 'native_parameters': {}, 'output_bound_semantics': {}, 'control_support': CONTROLS}
    path = tmp_path / 'evaluator_receipt.json'
    path.write_text(json.dumps(body))
    from trex.af2_observation import file_sha256
    config = {'mode': 'adaptive_qualification', 'campaign': {'capabilities': {'structure_refilter': {'qualification_receipt': str(path), 'qualification_sha256': file_sha256(path)}}}}
    campaign = CampaignMethods.from_tranche_config(config)
    verifier = ReceiptVerifier(digest(target), digest(evaluator), 'adaptive_qualification')
    with pytest.raises(ValueError, match='Native runtime differs'):
        resolve(MethodRegistry.discover(), campaign, verifier=verifier, isolate_drift=True)

def test_resume_and_drain_need_one_executable_core_method_fresh_start_stays_strict(bridge, tmp_path, monkeypatch):
    from trex.archive import Archive
    from trex.execution import campaign_runtime, tranche_controller
    from trex.tests.fixtures.proton_lane_failure_boundaries import production_config
    (adapter, _, _) = bridge
    config = production_config(adapter, tmp_path, monkeypatch)
    ok = {'core_a': {'executable': True}, 'core_b': {'executable': True}}
    monkeypatch.setattr(campaign_runtime, 'capabilities', lambda a: copy.deepcopy(ok))
    archive = Archive(tmp_path / 'prod')
    tranche_controller.TrancheController(archive, target=adapter.target, target_pdb=adapter.target_pdb, config=config)
    one = {'core_a': {'executable': True}, 'core_b': {'executable': False, 'unavailable_reason': 'runtime_drift: fixture'}}
    monkeypatch.setattr(campaign_runtime, 'capabilities', lambda a: copy.deepcopy(one))
    resumed = tranche_controller.TrancheController(Archive(tmp_path / 'prod'), target=adapter.target, target_pdb=adapter.target_pdb, config=config)
    assert resumed.ledger.path.exists()
    with pytest.raises(ValueError, match='non-executable core method'):
        tranche_controller.TrancheController(Archive(tmp_path / 'fresh'), target=adapter.target, target_pdb=adapter.target_pdb, config=config)
    none = {'core_a': {'executable': False}, 'core_b': {'executable': False}}
    monkeypatch.setattr(campaign_runtime, 'capabilities', lambda a: copy.deepcopy(none))
    with pytest.raises(ValueError, match='non-executable core method'):
        tranche_controller.TrancheController(Archive(tmp_path / 'prod'), target=adapter.target, target_pdb=adapter.target_pdb, config=config)
from trex.tests.fixtures.tranche_controller import bridge
def test_generated_launch_runs_the_controller_under_a_bounded_restart_loop(tmp_path):
    from trex import campaign_entry as ce
    run = tmp_path / 'run'
    run.mkdir()
    ce.write_launch_scripts(run, _launch(), python='/opt/py', foldseek=None, dry_run=True)
    launch = (run / 'launch.sbatch').read_text()
    assert ce.RESTART_BEGIN in launch and ce.RESTART_END in launch and ('exec "$PY" -m trex.cli design' not in launch)
    assert 'CONTROLLER_MAX_RESTARTS="${CONTROLLER_MAX_RESTARTS:-5}"' in launch
    assert 'CONTROLLER_RESTART_BACKOFF_S="${CONTROLLER_RESTART_BACKOFF_S:-120}"' in launch
    assert 'CONTROLLER_RESTART_MIN_LEFT_S="${CONTROLLER_RESTART_MIN_LEFT_S:-1200}"' in launch
    assert '+ 172800 ))' in launch
    assert launch.index('verify-run') < launch.index('trex.cli design')
    assert subprocess.run(['bash', '-n', str(run / 'launch.sbatch')]).returncode == 0

def test_crash_is_restarted_once_then_a_normal_exit_ends_the_job(tmp_path):
    (done, calls, log) = _restart_script(tmp_path, '2 0')
    assert done.returncode == 0, done.stderr
    designs = [c for c in calls if 'trex.cli design' in c]
    assert len(designs) == 2 and sum(('verify-run' in c for c in calls)) == 2
    assert designs[0].endswith('DEADLINE=unset') and (not designs[1].endswith('DEADLINE=unset'))
    assert 'restart 1/5' in log and 'intentional end' in log

@pytest.mark.parametrize('exits,code,expected_designs,message', [('auth', 1, 1, 'health stop record'), ('3', 3, 1, 'not a crash code'), ('1', 1, 6, 'restart limit 5 reached'), ('0', 0, 1, 'intentional end')])
def test_no_restart_after_auth_stop_other_codes_or_the_limit(tmp_path, exits, code, expected_designs, message):
    (done, calls, log) = _restart_script(tmp_path, exits)
    assert done.returncode == code
    assert sum(('trex.cli design' in c for c in calls)) == expected_designs
    assert message in log

def test_sigterm_is_forwarded_waited_for_and_never_restarted(tmp_path):
    import signal
    import time
    from trex import campaign_entry as ce
    run = tmp_path / 'run'
    (run / 'logs').mkdir(parents=True)
    (run / 'archive').mkdir()
    fake = run / 'fake_python'
    fake.write_text(FAKE_CONTROLLER)
    fake.chmod(493)
    (run / 'loop.sh').write_text('\n'.join(['#!/bin/bash', 'set -euo pipefail', f'RUN={run}', f'PY={fake}', *ce.controller_restart_lines(48.0)]) + '\n')
    env = {k: v for (k, v) in os.environ.items() if not k.startswith(('TREX_', 'SLURM_', 'CONTROLLER_'))}
    env.update(FAKE_EXITS='sleep', FAKE_RUN=str(run), CONTROLLER_RESTART_BACKOFF_S='0')
    proc = subprocess.Popen(['bash', str(run / 'loop.sh')], env=env)
    deadline = time.monotonic() + 30
    while not (run / 'started').exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=30) == 0
    calls = (run / 'calls.log').read_text()
    assert 'got TERM' in calls and calls.count('trex.cli design') == 1
    assert 'after SIGTERM; not restarted' in (run / 'logs' / 'controller_restarts.log').read_text()

def test_no_restart_when_the_allocation_is_nearly_over(tmp_path, monkeypatch):
    import time
    from trex import campaign_entry as ce
    run = tmp_path / 'run'
    (run / 'logs').mkdir(parents=True)
    (run / 'archive').mkdir()
    fake = run / 'fake_python'
    fake.write_text(FAKE_CONTROLLER)
    fake.chmod(493)
    (run / 'loop.sh').write_text('\n'.join(['#!/bin/bash', 'set -euo pipefail', f'RUN={run}', f'PY={fake}', *ce.controller_restart_lines(48.0)]) + '\n')
    env = {k: v for (k, v) in os.environ.items() if not k.startswith(('TREX_', 'SLURM_', 'CONTROLLER_'))}
    env.update(FAKE_EXITS='2', FAKE_RUN=str(run), SLURM_JOB_END_TIME=str(int(time.time()) + 600))
    done = subprocess.run(['bash', str(run / 'loop.sh')], env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 2
    assert 'of the allocation left; not restarted' in (run / 'logs' / 'controller_restarts.log').read_text()

def test_prepared_worker_script_exports_only_shell_identifiers(tmp_path, monkeypatch):
    from trex.methods import cli
    fake_command = SimpleNamespace(argv=('true',), cwd=tmp_path, env={'GOOD_NAME': '1', 'BASH_FUNC_module%%': '() {  echo x\n}'})
    monkeypatch.setattr(cli, 'build_launch', lambda context, qualification_smoke=False: fake_command)
    out = tmp_path / 'out'
    out.mkdir()
    pdb = tmp_path / 't.pdb'
    pdb.write_text('END\n')
    argv = ['prepare', '--family', 'pxdesign', '--target-id', 'T', '--target-chain', 'A', '--target-pdb', str(pdb), '--output', str(out), '--candidate-id', 'c', '--lengths', '50', '60']
    assert cli.main(argv) == 0
    worker = (out / 'worker.sh').read_text()
    assert 'export GOOD_NAME=1' in worker and 'BASH_FUNC' not in worker
    assert subprocess.run(['bash', '-n', str(out / 'worker.sh')]).returncode == 0

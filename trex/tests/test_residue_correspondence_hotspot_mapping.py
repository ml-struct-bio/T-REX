"""What the LLM is told about cost, progress and the hotspot site.

CPU-only fixtures.
- In-flight worker GPU-h is one helper; a control review sees it like planning.
- ``ticks_since_last_su`` counts from the evidence tick that observed the SU anchor of
  ``gpu_h_since_last_su``, not from the launch tick of the record.
- A hotspot reaches another structure's residue only through a verified sequence
  correspondence (identical sequence, or a crop found exactly once); anything else is an
  explicit ``unresolved`` token, never a label match and never the campaign token again.
- Target diagnostics label positions with the context's declared reference positions.
"""
from trex.schemas import ActionCandidate
import hashlib
import json
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from trex import controller
from trex.archive import Archive
from trex.execution.result_processing import design_frame_hotspots
from trex.live_tick import LiveTickConfig
from trex.tests.fixtures.evidence_quality import _record_evidence_tick as run_live_tick
from trex.schemas import EvidenceSummary, TargetConstraint
from trex.tests.fixtures.live_tick import _canonical_refilter, _planner_ok, _sup_ok, _provided_or_refresh_fixture_clusters, STRUCTURAL_PAIR
from trex.tests.fixtures.tranche_loop_async import VALID, harness
from trex.tests.fixtures.worker_supervision import FakeProcess
AA3 = {'A': 'ALA', 'G': 'GLY', 'L': 'LEU', 'K': 'LYS', 'E': 'GLU', 'S': 'SER', 'V': 'VAL', 'W': 'TRP', 'T': 'THR', 'H': 'HIS', 'D': 'ASP', 'Y': 'TYR'}

def _pdb(path, *chains):
    """Backbone-only chains: (chain, sequence, author numbers, x0, y)."""
    (lines, serial) = ([], 1)
    for (chain, sequence, numbers, x0, y) in chains:
        for (i, (aa, number)) in enumerate(zip(sequence, numbers)):
            for (j, atom) in enumerate(('N', 'CA', 'C', 'O')):
                lines.append('ATOM  %5d  %-3s %3s %1s%4d    %8.3f%8.3f%8.3f  1.00  0.00           %s' % (serial, atom, AA3[aa], chain, number, x0 + 3.8 * i + 0.3 * j, y + 0.5 * j, 0.0, atom[0]))
                serial += 1
        lines.append('TER')
    path.write_text('\n'.join(lines + ['END']) + '\n')
    return path

def test_a_control_review_sees_the_same_in_flight_gpu_h_as_planning(harness, monkeypatch):
    seen = {}

    def tick(_archive, _target, *, tick_id, **kwargs):
        seen[tick_id] = kwargs.get('inflight_gpu_h', 0.0)
        return VALID
    monkeypatch.setattr(controller, 'run_live_tick', tick)
    harness.release.set()
    loop = harness.make('sync')
    slot = loop.pool[0]
    (slot.proc, slot.launched_at) = (FakeProcess(return_code=None), time.time() - 3600.0)
    loop._start_planning(0.5, {})
    loop._collect_decision()
    loop._start_review(['batch'], 0.5, {})
    assert set(seen) == {'tick001', 'tick002_control'}
    assert seen['tick001'] == pytest.approx(1.0, abs=0.01)
    assert seen['tick002_control'] == pytest.approx(seen['tick001'], abs=0.01)

def test_review_and_checkpoint_tick_ids_are_tick_numbers():
    from trex.tick.evidence import _tick_to_int
    assert _tick_to_int('tick012_control') == 12
    assert _tick_to_int('checkpoint007') == 7
    assert _tick_to_int('tick012') == 12 and _tick_to_int('probe003') is None

def _tick(arc, number, tick_id=None):
    with patch('trex.live_tick.call_planner', return_value=_planner_ok()), patch('trex.live_tick.call_supervisor', return_value=_sup_ok()):
        run_live_tick(arc, TargetConstraint(target_id='t1', target_class='test'), tick_id=tick_id or f'tick{number:03d}', tick_id_int=number, elapsed_wall_h=float(number), remaining_wall_h=48.0, cfg=LiveTickConfig())
    return list(arc.iter_records(EvidenceSummary))[-1]

@patch.dict("os.environ", STRUCTURAL_PAIR)
@patch('trex.live_tick.cluster_evidence_results', new=_provided_or_refresh_fixture_clusters)
def test_ticks_since_last_su_counts_from_the_tick_that_observed_it(tmp_path):
    arc = Archive(tmp_path / 'archive')
    arc.append(_canonical_refilter('rf1', su_bin='suA', gpu_h=0.2, tick='tick001'))
    _tick(arc, 1)
    arc.append(_canonical_refilter('rf2', su_bin='suB', gpu_h=0.2, tick='tick001'))
    observed = _tick(arc, 2)
    assert observed.run_su_hwm_delta == 1 and observed.ticks_since_last_su == 0
    assert _tick(arc, 3).ticks_since_last_su == 1

def test_a_recovery_counts_from_the_tick_that_observed_its_founding_record():
    """A 10 -> 9 -> 10 recovery by a newly founded cluster resets the tick count together with
    ``gpu_h_since_last_su``. Both fields use one
    anchor: the last strict record that founded a new structural cluster, counted from the
    evidence tick whose completed worker GPU-h first covered it. A recovery by reclustering
    alone founds nothing and still counts from tick 1."""
    from trex.tick.evidence import _anchor_observed_tick
    history = [SimpleNamespace(tick_id='tick001', recorded_gpu_h_total=2.5), SimpleNamespace(tick_id='tick002', recorded_gpu_h_total=2.5), SimpleNamespace(tick_id='tick003_control', recorded_gpu_h_total=3.0)]

    def observed(anchor):
        return _anchor_observed_tick(history, anchor_gpu_h=anchor, current_tick=5, founder_tick=2)
    assert observed(2.25) == 1
    assert observed(2.5) == 1
    assert observed(3.0) == 3
    history.append(SimpleNamespace(tick_id='tick004_control', recorded_gpu_h_total=3.5))
    assert observed(3.5) == 4
    assert _anchor_observed_tick([], anchor_gpu_h=3.0, current_tick=3, founder_tick=1) == 3
SEQ = 'AGLKESVWAGLKE'

def test_a_renumbered_design_target_maps_hotspots_by_sequence_not_by_label(tmp_path):
    """GLP1R-like renumbering: campaign A29-A41, design A1-A13; campaign A39 is design A11, not design A39."""
    campaign = _pdb(tmp_path / 'target.pdb', ('A', SEQ, range(29, 29 + len(SEQ)), 0.0, 0.0))
    design = _pdb(tmp_path / 'design.pdb', ('A', SEQ, range(1, 1 + len(SEQ)), 0.0, 0.0), ('B', 'WVSEK', range(1, 6), 0.0, 6.0))
    assert design_frame_hotspots(('A39',), target_pdb=campaign, design_pdb=design, design_target_chains=['A']) == (('A11',), {'A39': 'A11'})

def test_unchanged_numbering_and_identical_subunits_keep_their_tokens(tmp_path):
    """Homotrimer: three identical chains under their campaign IDs and numbering are unchanged."""
    chains = [(c, 'AGL', range(108, 111), 30.0 * k, 0.0) for (k, c) in enumerate('ABC')]
    campaign = _pdb(tmp_path / 'target.pdb', *chains)
    design = _pdb(tmp_path / 'design.pdb', *chains, ('D', 'WVS', range(1, 4), 0.0, 6.0))
    assert design_frame_hotspots(('A110', 'C109'), target_pdb=campaign, design_pdb=design, design_target_chains=['A', 'B', 'C']) == (('A110', 'C109'), {})

@pytest.mark.parametrize('campaign_sequence,expected', [('GAAST', ('A1',)), ('GAASTGAAST', ('unresolved:A2',))])
def test_a_cropped_design_target_maps_only_through_a_unique_sequence_match(tmp_path, campaign_sequence, expected):
    campaign = _pdb(tmp_path / 'target.pdb', ('A', campaign_sequence, range(1, 1 + len(campaign_sequence)), 0.0, 0.0))
    design = _pdb(tmp_path / 'design.pdb', ('A', 'AAST', range(1, 5), 0.0, 0.0), ('B', 'WVS', range(1, 4), 0.0, 6.0))
    (tokens, _) = design_frame_hotspots(('A2',), target_pdb=campaign, design_pdb=design, design_target_chains=['A'])
    assert tokens == expected

def _site_parse(tmp_path, monkeypatch, campaign_sequence):
    from trex.execution.result_processing import WorkerOutputRequest, process_worker_output
    from trex.schemas import ActionCandidate
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.setenv('TREX_AF2_HOTSPOTS', 'A2')
    campaign = _pdb(tmp_path / 'target.pdb', ('A', campaign_sequence, range(1, 1 + len(campaign_sequence)), 0.0, 0.0))
    design = _pdb(tmp_path / 'design.pdb', ('A', 'AAST', range(1, 5), 0.0, 0.0), ('B', 'WVS', range(1, 4), 0.0, 4.0))
    out = tmp_path / 'af2_out'
    out.mkdir()
    shutil.copy(design, out / 'pred.pdb')
    (out / 'af2_refilter_result.json').write_text(json.dumps({'input_pdb': str(design), 'target_chain': 'A', 'binder_chain': 'B', 'metrics': {'plddt': 0.9, 'i_pae': 0.2, 'binder_scrmsd_ca': 1.0, 'predicted_pdb': 'pred.pdb'}}))
    candidate = ActionCandidate(candidate_id='c', parent_result_id='p', method_family='structure_refilter', config_delta={}, hypothesis_refs=[])
    request = WorkerOutputRequest(candidate=candidate, requested_output_directory=out, target=TargetConstraint('T', 'receptor', hotspots=['A2'], chain_ids=['A']), tick_id='t', target_pdb_path=str(campaign), parent_pdb_path=str(design), parent_result_id='p', target_chains_csv='A', binder_chain='B', runtime_bucket_id='fixture')
    return process_worker_output(request).result_records[0].bins

def test_an_unresolved_hotspot_is_reported_and_never_replaced_by_the_campaign_token(tmp_path, monkeypatch):
    bins = _site_parse(tmp_path, monkeypatch, 'GAASTGAAST')
    assert bins['af2_site_status'].startswith('unresolved') and 'A2' in bins['af2_site_status']
    assert 'af2_site_distances_A' not in bins
    assert json.loads(bins['af2_site_hotspot_map']) == {'A2': 'unresolved:A2'}

def test_a_resolved_crop_reaches_the_af2_site_diagnostic(tmp_path, monkeypatch):
    bins = _site_parse(tmp_path, monkeypatch, 'GAAST')
    assert not bins['af2_site_status'].startswith('unresolved')
    assert json.loads(bins['af2_site_distances_A']).keys() == {'A1'}

def test_symmetry_images_follow_each_chain_s_own_numbering():
    from trex.output_parsers.af2_refilter import equivalent_cleft_images
    numbering = {chain: tuple((('ALA GLY LEU'.split()[i], str(start + i)) for i in range(3))) for (chain, start) in (('A', 1), ('B', 2), ('C', 3))}
    chain_map = {'target_chains': ['A', 'B', 'C'], 'sequence_sha256': dict.fromkeys('ABC', 'same'), 'binder_chain': 'D'}
    images = equivalent_cleft_images(('A2',), {'target_chain': 'A,B,C'}, chain_map, SimpleNamespace(target_chains_csv='A,B,C'), input_numbering=numbering)
    assert images == [('A2',), ('B3',), ('C4',)]

def test_key_contact_images_use_residue_order_not_the_same_number(tmp_path):
    """Prediction chains A1-3, B2-4, C3-5 (identical); the binder touches B3, the image of A2."""
    from trex.observations import r_pose
    path = _pdb(tmp_path / 'pred.pdb', ('A', 'AGL', range(1, 4), 0.0, 0.0), ('B', 'AGL', range(2, 5), 40.0, 0.0), ('C', 'AGL', range(3, 6), 80.0, 0.0), ('D', 'W', [1], 43.8, 3.0))
    assert r_pose.key_contact(path, ['A', 'B', 'C'], 'D', ['A2'], 2.0) == 1

def test_key_contact_translates_campaign_hotspots_into_the_prediction(tmp_path):
    """The canonical L prediction numbers the target 1..n; the campaign hotspot is A39 (= A11)."""
    from trex.observations import memory
    campaign = _pdb(tmp_path / 'target.pdb', ('A', SEQ, range(29, 29 + len(SEQ)), 0.0, 0.0))
    prediction = _pdb(tmp_path / 'pred.pdb', ('A', SEQ, range(1, 1 + len(SEQ)), 0.0, 0.0), ('B', 'W', [1], 3.8 * 10, 3.0))
    artifacts = {'pdb_path': str(prediction), 'pdb_sha256': hashlib.sha256(prediction.read_bytes()).hexdigest(), 'af2_prediction_chains': json.dumps({'target_chains': ['A'], 'binder_chain': 'B'})}
    assert memory._key_contact(artifacts, ['A39'], 4.0, target_pdb=campaign) == (1, None)
    unmatched = _pdb(tmp_path / 'other.pdb', ('A', 'WWWWW', range(29, 34), 0.0, 0.0))
    (key, error) = memory._key_contact(artifacts, ['A30'], 4.0, target_pdb=unmatched)
    assert key is None and 'unresolved' in error

def _his_complex(path):
    """Target chain A = A,H,H numbered 25, 26, 30 (a gap); binder D next to the H at 30."""
    (rows, serial) = ([], 0)
    for (k, (aa, number)) in enumerate((('ALA', 25), ('HIS', 26), ('HIS', 30))):
        x = 4.0 * k
        atoms = [('CA', (x, 0.0, 0.0), 'C')]
        if aa == 'HIS':
            atoms += [('ND1', (x + 1.0, 1.0, 0.0), 'N'), ('NE2', (x + 1.5, 2.0, 0.0), 'N')]
        for (name, xyz, element) in atoms:
            serial += 1
            rows.append(f'ATOM  {serial:5d} {name:<4s} {aa} A{number:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 90.00          {element:>2s}')
    for (number, (aa, name, xyz, element)) in enumerate((('ASP', 'CA', (9.5, 4.0, 0.0), 'C'), ('ASP', 'OD1', (9.5, 3.5, 0.0), 'O')), start=1):
        serial += 1
        rows.append(f'ATOM  {serial:5d} {name:<4s} {aa} D{1:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 90.00          {element:>2s}')
    path.write_text('\n'.join(rows) + '\nTER\nEND\n')
    return path

def test_target_diagnostics_label_positions_with_the_declared_reference_positions(tmp_path):
    from trex.target_context import load_context
    from trex.target_diagnostics import geometry
    data = {'schema': 'trex.target-context', 'target': {'sequence': 'AHH', 'sequence_sha256': hashlib.sha256(b'AHH').hexdigest(), 'residue_start': 25, 'canonical_positions_by_chain': {'A': [25, 26, 30]}}, 'sources': {'s': {'url': 'https://example.org/s'}}, 'claims': [{'id': 'c', 'scope': 'model_scope', 'source_ids': ['s'], 'text': 'fixture'}], 'diagnostics': {'enabled_groups': ['ph_geometry'], 'histidine_positions': [26, 30], 'ph_values': [6.0, 7.4]}}
    data['objectives'] = {'allocation': {'profile': 'su_per_worker_gpu_hour'},
        'secondary_goals': [{'id': 'condition', 'description': 'Compare the declared pH conditions.'}]}
    path = tmp_path / 'context.json'
    path.write_text(json.dumps(data))
    context = load_context(path)[0]
    (_, metrics, detail) = geometry(_his_complex(tmp_path / 'complex.pdb'), context)
    assert 30 in detail['target_contact_reference_positions_5A']
    assert 27 not in detail['target_contact_reference_positions_5A']
    assert metrics['h30_min_binder_distance_A'] < 4.0

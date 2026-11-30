"""Qualification tranche settings and quota prechecks; a fake GPU env only reaches config construction."""
import json,sys
from types import SimpleNamespace
from pathlib import Path
import pytest
from trex.af2_observation import file_sha256
from trex.tests.fixtures.binder_aligned_report import report

@pytest.mark.parametrize('size,count,tail',[(16,32,False),(16,32,True),(8,32,False),(8,16,True)])
def test_harness_uses_requested_tranche(tmp_path,report,monkeypatch,size,count,tail):
    from scripts import qualify_sequence_tranches as harness
    from trex.execution.tranches import evaluation_tranche_size
    monkeypatch.setattr(harness.os,'environ',harness.os.environ.copy())
    source=Path(report['input_pdb'])
    spec=dict(source_root=str(tmp_path),source_hashes={},input_pdb=str(source),input_sha256=file_sha256(source),
        observation_profile='canonical_af2_binder_aligned',target_chains=['A','B','C'],binder_chain='D',
        backend_python=sys.executable,community_root=str(tmp_path),af2_data_dir=str(tmp_path),
        target_residue_mapping=[],canonical_target_residues=0,target_id='fixture',target_scope='fixture',
        total_gpu_h=10,canonical_evaluation_attempt_cap_s=180,native_output_count=count,tail_probe=tail,evaluation_tranche_size=size)
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(spec))
    monkeypatch.setattr(sys,'argv',['qualify','--manifest',str(manifest)])
    monkeypatch.setenv('SLURM_JOB_ID','cpu_mock_only');monkeypatch.setenv('SLURM_GPUS_ON_NODE','1')
    def launch(**kw):
        kw['output_dir'].mkdir()
        return SimpleNamespace(argv=['mock'],environment={})
    def predictor(*a,**kw):
        (tmp_path/'evaluator_preflight/af2_refilter_result.json').write_text(json.dumps(report))
    monkeypatch.setattr(harness,'prepare_af2_refilter_launch',launch)
    monkeypatch.setattr(harness.subprocess,'run',predictor)
    monkeypatch.setattr(harness,'qualification_target',lambda *a:source)
    class ReachedController(Exception): pass
    def controller(*a,config,**kw):
        assert evaluation_tranche_size(config)==size, {'requested':size,'actual':evaluation_tranche_size(config)}
        raise ReachedController
    monkeypatch.setattr(harness,'TrancheController',controller)
    with pytest.raises(ReachedController): harness.main()


@pytest.mark.parametrize('size,native,total,ok', [(8,900,1,False), (8,120,1,True),
                                               (16,120,1,False), (8,120,2,True)])
def test_cpu_reservation_precheck_matches_ledger(tmp_path,size,native,total,ok):
    from scripts.qualify_sequence_tranches import precheck_reservation
    from trex.execution.tranches import TrancheLedger
    from trex.identity import digest
    import time
    spec={'evaluation_tranche_size':size,'native_output_count':32,'native_cap_s':native,
          'canonical_evaluation_attempt_cap_s':180,'total_gpu_h':total}
    ledger=TrancheLedger(tmp_path/'ledger')
    ledger.initialize(total_gpu_h=total,L_cap_gpu_h=180/3600,
        target_profile_sha256=digest('fixture'),evaluator_profile_sha256=digest('fixture'),
        evaluation_tranche_size=size)
    ledger.qualify_evaluator(receipt_sha256=digest('fixture only'),healthy=True)
    def reserve():
        return ledger.reserve_wave(request_id='q',launches=[{'candidate_id':'q',
            'native_cap_gpu_h':native/3600,'lease_expires_at':time.time()+600,'native_max_outputs':32}])
    if ok:
        precheck=precheck_reservation(spec); reserve()
        assert ledger.summary()['reserved_gpu_h']==pytest.approx(precheck['reserved_upper_gpu_h'])
    else:
        with pytest.raises(ValueError,match='ceiling'): precheck_reservation(spec)
        with pytest.raises(ValueError,match='ceiling'): reserve()


def test_full_tail_is_budgeted_before_gpu():
    from scripts.qualify_sequence_tranches import precheck_reservation
    spec={'evaluation_tranche_size':8,'native_output_count':16,'native_cap_s':120,
          'canonical_evaluation_attempt_cap_s':180,'total_gpu_h':1}
    precheck_reservation(spec)
    with pytest.raises(ValueError,match='ceiling'):
        precheck_reservation({**spec,'tail_probe':True})


@pytest.mark.parametrize('quota', [8, 16, None])
def test_generator_cli_records_quota_before_gpu(tmp_path, monkeypatch, quota):
    from scripts import qualify_generator_runtime as harness
    out = tmp_path / 'run'
    argv = ['qualify', '--family', 'proteinmpnn_redesign', '--canonical-only', '--target-id', 'TARGET_A',
            '--target-pdb', str(tmp_path / 'target'), '--parent-pdb', str(tmp_path / 'parent'),
            '--output', str(out)]
    if quota is not None:
        argv += ['--evaluation-tranche-size', str(quota)]
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    assert harness.main() == 1
    report = json.loads((out / 'report.json').read_text())
    assert report['evaluation_tranche_size'] == (16 if quota is None else quota)
    assert report['status'] == 'failed' and report['stages'] == []


@pytest.mark.parametrize('extra', [['--canonical-only', '--evaluation-tranche-size', '0'],
                                 ['--evaluation-tranche-size', '8']])
def test_generator_cli_rejects_invalid_or_unused_quota_before_output(tmp_path, monkeypatch, extra):
    from scripts import qualify_generator_runtime as harness
    out = tmp_path / 'run'
    monkeypatch.setattr(sys, 'argv', ['qualify', '--family', 'rfdiffusion3', '--target-id', 'TARGET_A',
        '--target-pdb', str(tmp_path / 'target'), '--output', str(out), *extra])
    with pytest.raises(SystemExit) as exc:
        harness.main()
    assert exc.value.code == 2 and not out.exists()


def test_generator_cli_requires_the_target_id(tmp_path, monkeypatch, capsys):
    """No default target ID: a qualification never runs under another target's name."""
    from scripts import qualify_generator_runtime as harness
    out = tmp_path / 'run'
    monkeypatch.setattr(sys, 'argv', ['qualify', '--family', 'rfdiffusion3',
        '--target-pdb', str(tmp_path / 'target'), '--output', str(out)])
    with pytest.raises(SystemExit) as exc:
        harness.main()
    assert exc.value.code == 2 and not out.exists()
    assert 'the following arguments are required: --target-id' in capsys.readouterr().err


def test_denovo_qualification_names_the_frozen_target_from_its_config():
    """The qualification task names the prior run's target and chains, not a fixed target."""
    import importlib.util
    script = Path(__file__).resolve().parents[2] / 'scripts' / 'qualify_denovo_loop.py'
    spec = importlib.util.spec_from_file_location('qualify_denovo_loop', script)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    assert helper.target_description({'target_id': 'pdl1', 'target_chains': ['A']}) == 'pdl1 (chain A)'
    assert helper.target_description({'target_id': 'CD45', 'target_chains': ['A', 'B']}) == 'CD45 (chains A, B)'
    source = script.read_text()
    assert 'Generate from the frozen {frozen_target} target only' in source

"""Real prepare writers on a synthetic target; native/provider evidence is mocked."""
import json
from pathlib import Path
import pytest

from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa:F401


@pytest.mark.parametrize('strict', [None, {'pLDDT': 85., 'iPAE': .3, 'binder_scRMSD': 2.}, {'pLDDT': 95.}])
@pytest.mark.parametrize('with_msa', [False, True])
@pytest.mark.parametrize('with_mouse', [False, True])
def test_neutral_prepare_freezes_parts_without_shared_target_registration(target_campaign,tmp_path,monkeypatch,strict,with_msa,with_mouse):
    from trex import campaign_entry as ce
    from trex.identity import digest
    from trex.tests.fixtures.campaign_entry_prepare_and_approve import method_receipt,EVALUATOR,_prepare_args
    config=target_campaign('SYNTHETIC_NEW_PROTEIN')
    if with_mouse:
        import yaml
        from trex.tests.fixtures.goal_tool_availability import _goal, _with_goal_tools
        _with_goal_tools(config, [_goal('ortholog', ['mouse_af2_refold'])])
        data = yaml.safe_load(config.read_text())
        mouse = config.parent / 'mouse.pdb'
        mouse.write_text((config.parent / 'target.pdb').read_text().replace(' A ', ' X '))
        pairs = config.parent / 'pairs.json'
        pairs.write_text(json.dumps([[f'A{i}', f'X{i}'] for i in range(1, 9)]))
        data['target']['mouse'] = {'pdb': str(mouse), 'correspondence': str(pairs),
            'chain_map': {'A': 'X'}, 'scope': 'fixture_mouse', 'max_superposition_rmsd_A': .5, 'endpoint_pH': 7.4}
        config.write_text(yaml.safe_dump(data))
    if with_msa:
        import yaml
        alignment = config.parent / 'target.a3m'
        alignment.write_text('>query\nAAAAAAAA\n>homolog\nAAAAAAAA\n')
        data = yaml.safe_load(config.read_text())
        data['target']['msa'] = {'A': {'unpaired': str(alignment)}}
        config.write_text(yaml.safe_dump(data))
    if strict is not None:
        import yaml
        data = yaml.safe_load(config.read_text())
        data['execution']['strict_thresholds'] = strict
        config.write_text(yaml.safe_dump(data))
    d=ce.load_definition(config)
    receipt=method_receipt(tmp_path,'complexa_beam',target_sha=digest('previously tested target'))
    report=tmp_path/'evaluator.json';report.write_text('{}')
    registry=tmp_path/'registry.json'
    registry.write_text(json.dumps(dict(schema=ce.REGISTRY_SCHEMA,campaign='previous_qualified_campaign',
        target_structure_sha256=digest('previous target structure'),
        methods={'complexa_beam':receipt},evaluator={'preflight_report':ce._ref(report)})))
    installation=tmp_path/'installation.env'
    native=tmp_path/'native_generator'
    native_registry=native/'configs/targets/targets_dict.yaml'
    native_registry.parent.mkdir(parents=True)
    native_registry.write_text('target_dict_cfg: {}\n')
    installation.write_text('TMPDIR=/tmp/trex_neutral_test\nTREX_CLAUDE_BINARY=/opt/claude\n'
                            + f'TREX_COMPLEXA_REPO={native}\n')
    monkeypatch.setattr(ce,'check_evaluator',lambda ref,defn,**kw:
        dict(report=ref,profile=EVALUATOR,runtime_wall_seconds=40.))
    def fake_verification(run,**kw):
        (run/ce.FILES['resolved_methods']).write_text('{}')
        return {'status':'passed','summary':{'fixture':'native/provider not run'}}
    monkeypatch.setattr(ce,'run_verification',fake_verification)
    run=tmp_path/'prepared_generic'
    args=_prepare_args(run,registry,installation,**{'--config':str(config)})
    assert ce.prepare(args)==3  # missing real provider/acceptance remains a release blocker
    manifest=json.loads((run/ce.FILES['manifest']).read_text())
    assert manifest['status']=='draft_blocked'
    assert manifest['inputs']['receipt_registry']['qualification_input_binding']['tested_campaign']=='previous_qualified_campaign'
    assert set(manifest['files']) >= {'target_context','target_residue_map','resolved_definition'}
    resolved=json.loads((run/ce.FILES['resolved_definition']).read_text())['template']
    assert set(resolved['resolved_parts'])=={'common','target','optional'}
    controller=json.loads((run/ce.FILES['controller_config_draft']).read_text())
    assert controller['observation_profile']=='canonical_af2_binder_aligned'
    from trex.evaluation_policy import validate_binding, validate_worker_binding
    policy = validate_binding(controller, 'canonical_af2_binder_aligned')
    from trex.evaluation_policy import resolve
    assert policy == resolve('canonical_af2_binder_aligned', strict)
    assert controller['evaluator_profile'] == EVALUATOR  # Predictor qualification is unchanged by a numeric gate.
    assert controller['resolved_evaluation_policy'] == policy.document()
    assert validate_worker_binding('canonical_af2_binder_aligned', str(run/ce.FILES['controller_config_draft'])) == policy
    assert controller['evaluation_tranche_size']==1
    assert controller['qualification_target_policy']=='validated_input_v1'
    assert controller['target_profile']==ce.build_target_profile(d)
    assert 'proton' not in controller
    assert not (run/ce.FILES['approval']).exists()
    assert ce._manifest_files_unchanged(run,manifest)==[]
    if with_mouse:
        from trex.target_context import load_context
        context, _ = load_context(run / ce.FILES['target_context'])
        assert context['diagnostics']['mouse_residue_mapping'] == {str(i): i for i in range(8)}
        assert any(key.startswith('target_mouse:') for key in manifest['files'])
        protocol = json.loads((run / ce.FILES['observation_protocols']).read_text())
        assert protocol['status']['mouse_af2_refold']['status'] == 'unavailable'
        assert 'mouse_af2_refold' not in protocol['configured']  # No native qualification from this fixture.
    if with_msa:
        import yaml
        frozen = yaml.safe_load((run / ce.FILES['campaign']).read_text())
        prepared_msa = Path(frozen['target']['msa']['A']['unpaired'])
        assert prepared_msa.is_relative_to(run) and prepared_msa.read_bytes() == alignment.read_bytes()
        assert any(key.startswith('target_msa:') for key in manifest['files'])
    assert native_registry.read_text()=='target_dict_cfg: {}\n'
    import yaml
    generated=run/'native_inputs/complexa/configs/targets/targets_dict.yaml'
    entry=yaml.safe_load(generated.read_text())['target_dict_cfg']['SYNTHETIC_NEW_PROTEIN']
    assert entry['hotspot_residues']==['A3'] and entry['target_input']=='A1-8'
    assert 'TREX_COMPLEXA_CONFIG_DIR=' in (run/'runtime.env').read_text()
    assert any(ref['path']==str(generated) for ref in manifest['files'].values())
    generated.write_text('target_dict_cfg: {}\n')
    assert ce._manifest_files_unchanged(run,manifest)

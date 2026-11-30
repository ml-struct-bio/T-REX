"""Parent-bound extension, diagnostic-only output and frozen input boundaries."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex import arcrefine_adapter as arc
from trex.af2_observation import file_sha256
from trex.backend_extensions import validate_backend_adapter
from trex.identity import atomic_json
from trex.output_parsers import ParserContext
from trex.tests.fixtures.arcrefine_input import parent  # noqa: F401
from trex.tests.fixtures.arcrefine_output import native  # noqa: F401


from trex.tests.fixtures.arcrefine_adapter import context  # noqa: F401


def test_build_preserves_single_sample_native_protocol(parent, tmp_path, monkeypatch):
    monkeypatch.setattr(arc, 'runtime_paths', lambda:(tmp_path, Path(sys.executable)))
    monkeypatch.setattr('trex.native.gpu.physical_gpu', lambda gpu:gpu)
    ctx=context(parent,tmp_path)
    validate_backend_adapter(arc.backend())
    command=arc.build_command(ctx)
    # Real controller creates output_dir before Popen; upstream requires its own
    # native child directory to be absent. Exercise this boundary explicitly.
    command.output_dir.mkdir(parents=True, exist_ok=True)
    assert Path(command.argv[-1]) == command.output_dir/'native'
    assert not Path(command.argv[-1]).exists()
    request=json.loads((command.output_dir/'arcrefine_launch.json').read_text())['request']
    cfg=request['official_config']
    assert cfg['num_samples']==1 and all(t['use_msa'] for t in cfg['targets'])
    assert 'phase_steps' not in cfg and 'carryover' not in cfg  # pinned upstream owns defaults
    assert request['parent_ref']==parent['parent_ref'].to_dict()
    assert command.env['CUDA_VISIBLE_DEVICES']=='0'
    assert '--no-predict' not in command.argv and '--steps' not in command.argv
    with pytest.raises(ValueError,match='fresh launch'):arc.build_command(ctx)


@pytest.mark.parametrize('change', ['parent', 'scope', 'override'])
def test_refuse_substitution_or_unqualified_override(parent,tmp_path,change):
    ctx=context(parent,tmp_path)
    if change=='parent':ctx.candidate.parent_result_id='different'
    elif change=='scope':ctx.target_chains_csv='A'
    else:ctx.candidate.config_delta={'cross_weight':.5}
    with pytest.raises(ValueError):arc.build_command(ctx)


def parsed_context(native):
    out,request,_=native
    out=out.rename(out.parent/'native')
    cfg=out.parent/'official_config.json';atomic_json(cfg,request['official_config'])
    atomic_json(out.parent/'arcrefine_launch.json',{'schema':'trex.arcrefine-launch.v1',
        'candidate_id':'arc_candidate','request':request,'config_sha256':file_sha256(cfg)})
    ctx=ParserContext(target_id='TRIMER',runtime_bucket_id='arc',candidate_id='arc_candidate',
        parent_ids=['arc_candidate',request['parent_ref']['local_id']],
        parent_result_id=request['parent_ref']['local_id'],
        parent_pdb_path=request['official_config']['targets'][0]['template_pdb'])
    return out.parent,ctx


def test_parser_emits_child_for_canonical_evaluation_not_credit(native):
    out,ctx=parsed_context(native)
    row,=arc.parse_output(out,ctx)
    assert row.parent_ids==ctx.parent_ids and not hasattr(row, "panel_ready")
    assert row.bins['needs_canonical_score_conversion']=='1'
    assert row.bins['binder_sequence']
    assert not {'sequence', 'seq', 'binder_sequence'} & row.artifacts.keys()
    assert row.artifacts['metric_reference_pdb']==row.artifacts['pdb_path']
    assert set(row.metrics)=={'arcrefine_parent_binder_target_iptm','arcrefine_fresh_binder_target_iptm'}
    assert arc.parse_output(out,ctx)[0].result_id==row.result_id


def test_parser_rejects_changed_launch(native):
    out,ctx=parsed_context(native)
    (out/'official_config.json').write_text('{}')
    with pytest.raises(ValueError,match='config changed'):arc.parse_output(out,ctx)


@pytest.mark.parametrize('count', [1, 1.0])
def test_controller_lease_is_not_forwarded_as_native_science(parent,tmp_path,monkeypatch,count):
    monkeypatch.setattr(arc, 'runtime_paths', lambda:(tmp_path, Path(sys.executable)))
    monkeypatch.setattr('trex.native.gpu.physical_gpu', lambda gpu:gpu)
    ctx=context(parent,tmp_path)
    ctx.candidate.config_delta={'max_outputs':count, 'resource_lease':{'gpu_slots':1}}
    command=arc.build_command(ctx)
    config=json.loads((command.output_dir/'official_config.json').read_text())
    assert 'resource_lease' not in config and 'max_outputs' not in config
    assert config['num_samples']==1


def test_controller_precreates_only_wrapper_directory(parent,tmp_path,monkeypatch):
    """Actual controller dispatch, synthetic parent and mocked GPU process only."""
    from trex import controller
    from trex.archive import Archive
    from trex.schemas import TargetConstraint
    ctx=context(parent,tmp_path)
    ctx.candidate.config_delta={'max_outputs':1,'resource_lease':{'gpu_slots':1}}
    monkeypatch.setattr(arc, 'runtime_paths', lambda:(tmp_path, Path(sys.executable)))
    monkeypatch.setattr('trex.native.gpu.physical_gpu', lambda gpu:gpu)
    monkeypatch.setattr(controller, '_physical_gpu', lambda gpu:gpu)
    monkeypatch.setattr(controller, 'get_backend_adapter', lambda family:arc.backend())
    monkeypatch.setattr(controller, '_resolve_parent_artifact', lambda *a:(ctx.parent_pdb,ctx.candidate.parent_result_id))
    monkeypatch.setattr(controller, '_resolve_pdb_chains', lambda *a,**kw:('A,B,C','D'))
    monkeypatch.setattr(controller, 'active_tranches', lambda archive:None)
    observed=[]
    def popen(argv,**kwargs):
        output=Path(argv[-1])
        assert output.name=='native' and not output.exists()
        assert output.parent.is_dir()
        assert json.loads((output.parent/'official_config.json').read_text())['num_samples']==1
        observed.append(output)
        return SimpleNamespace()
    monkeypatch.setattr(controller.subprocess,'Popen',popen)
    result=controller._dispatch_candidate_unchecked(ctx.candidate,gpu_id='0',
        archive=Archive(tmp_path/'archive'),target=TargetConstraint(target_id='TRIMER',target_class='protein',chain_ids=['A','B','C']),
        target_pdb=str(ctx.target_pdb),round_id=0,archive_root=tmp_path/'archive')
    assert result is not None and observed==[result[1]/'native']


def test_method_card_is_opt_in_without_changing_existing_cards(monkeypatch):
    from trex import backend_extensions
    from trex.methods.spec import MethodCard, FrozenMap
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE','structural_campaign')
    monkeypatch.setenv('TREX_CANONICAL_OBSERVATION_PROFILE','canonical_af2_binder_aligned')
    monkeypatch.setattr(backend_extensions,'get_backend_adapter',lambda family:None)
    from trex.structural_campaign import method_context
    before=method_context()
    monkeypatch.setattr(backend_extensions,'get_backend_adapter',lambda family:arc.backend() if family=='arcrefine' else None)
    after=method_context()
    assert after['cards'][:-1]==before['cards'] and after['sources']==before['sources']
    card=after['cards'][-1]
    MethodCard(family=arc.FAMILY,body=FrozenMap(card)).verify()
    assert card['method_family']==arc.FAMILY and 'not fixed-backbone' in card['mechanism']
    assert 'not guaranteed' in card['interpretation_limit']


def test_action_effort_overrides_are_bound_to_native_config(parent,tmp_path,monkeypatch):
    monkeypatch.setattr(arc,"runtime_paths",lambda:(tmp_path,Path(sys.executable)))
    monkeypatch.setattr("trex.native.gpu.physical_gpu",lambda gpu:gpu)
    monkeypatch.setenv("TREX_ARCREFINE_PARAMETERS",json.dumps({"sampling_steps":25,"num_samples":4,"carryover":True}))
    ctx = context(parent,tmp_path)
    ctx.candidate.config_delta = {"phase_effort":"light","gradient_samples":8.0}
    command = arc.build_command(ctx)
    record = json.loads((command.output_dir/"arcrefine_launch.json").read_text())
    cfg = record["request"]["official_config"]
    assert cfg["phase_steps"] == [25,25,8]
    assert cfg["num_samples"] == 8 and type(cfg["num_samples"]) is int
    assert cfg["sampling_steps"] == 25 and cfg["carryover"] is True
    assert record["explicit_action_overrides"] == ctx.candidate.config_delta
    with pytest.raises(ValueError):
        arc.action_native_parameters({"gradient_samples":True})

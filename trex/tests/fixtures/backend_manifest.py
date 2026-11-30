"""Fixtures and helpers that ``test_backend_manifest.py`` shares with other test modules."""

import sys
from trex.backend_extensions import BackendCommand, BackendLaunchContext
from trex.schemas import TargetConstraint
from trex.tests.fixtures.evidence_methods import candidate, pdb_file, record


def hooks():
    def preflight(setup):
        return setup['executable'] == 'native-tool', 'fixture setup'
    def target(ctx, setup):
        if ctx.target.hotspots != ['A370','A433'] or ctx.target.chain_ids != ['A']:
            raise ValueError('Unsupported target/hotspot translation')
    def build(ctx, setup):
        assert ctx.candidate.config_delta['num_designs'] == 1
        return BackendCommand(argv=(sys.executable,'--version'), output_dir=ctx.output_root/'results')
    def parse(directory, ctx, setup):
        return [record('stable-result', method_family='demo_method', target_id=ctx.target_id,
                       parent_ids=list(ctx.parent_ids), metrics={'demo_method_score':.7}, gpu_h=0.)]
    return dict(preflight=preflight, validate_target=target, build_command=build, parse_output=parse)


def context(tmp_path):
    target = TargetConstraint('toy','protein',chain_ids=['A'],hotspots=['A370','A433'])
    return BackendLaunchContext(candidate('demo_method'), tmp_path/'job', target,
                                pdb_file(tmp_path/'target.pdb',False),'0',(80,150))

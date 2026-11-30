"""Resolve opt-in campaign-authored settings into existing template consumers.

No expression evaluation, registry, execution authority or scientific defaults.
Templates without ``configuration_authority`` keep their own validation and CLI-only launch semantics.
"""
from copy import deepcopy
from dataclasses import asdict

AUTHORITY = "campaign_yaml_v1"


def resolve_template(template, campaign):
    if 'configuration_authority' not in template:
        return template
    if template['configuration_authority'] != AUTHORITY:
        raise ValueError('Unknown configuration_authority')
    values = asdict(campaign)
    def resolve(value):
        if isinstance(value, list):
            return [resolve(v) for v in value]
        if not isinstance(value, dict):
            return value
        if '$campaign' in value:
            if set(value) != {'$campaign'} or not isinstance(value['$campaign'], str):
                raise ValueError('A campaign binding must contain only a string $campaign path')
            path = value['$campaign'].split('.')
            if path[0] not in {'execution', 'run', 'llm', 'policy'}:
                raise ValueError('Unsupported campaign binding root')
            result = values
            for part in path:
                if not isinstance(result, dict) or part not in result:
                    raise ValueError('Unknown campaign binding: ' + value['$campaign'])
                result = result[part]
            return deepcopy(result)
        return {k:resolve(v) for k,v in value.items()}
    resolved = resolve(template)
    profile = campaign.execution.canonical_observation_profile
    for owner in ('evaluator', 'tranche_controller'):
        if resolved[owner]['observation_profile'] != profile:
            raise ValueError(owner + ' observation profile differs from campaign')
    if resolved['tranche_controller']['provider_limits']['max_output_tokens_per_call'] != campaign.llm.max_tokens:
        raise ValueError('Provider output ceiling differs from campaign llm.max_tokens')
    if resolved['tranche_controller'].get('evaluation_tranche_size') != campaign.execution.evaluation_tranche_size:
        raise ValueError('Tranche size differs from campaign execution.evaluation_tranche_size')
    selected = set(campaign.run.enabled_families)
    if 'structure_refilter' not in selected:
        raise ValueError('Campaigns require structure_refilter (the canonical evaluator) in run.enabled_families')
    selected.remove('structure_refilter')
    unknown = selected - set(resolved['methods'])
    if unknown:
        raise ValueError('Methods absent from template capability catalog: ' + ', '.join(sorted(unknown)))
    # Derived inventory lets a shared receipt registry retain disabled methods.
    # Only the filtered methods below are candidates for selection/dispatch.
    resolved['method_catalog'] = sorted(resolved['methods'])
    resolved['methods'] = {k:v for k,v in resolved['methods'].items() if k in selected}
    observations = resolved['observations']
    canonical = observations.pop('$af2_refold')
    if profile in observations:
        raise ValueError('Duplicate canonical observation definition')
    resolved['observations'] = {profile:canonical, **observations}
    return resolved


def launch_values(defn, args):
    """Explicit CLI overrides; opted-in YAML supplies run shape, never API spend."""
    names = ('worker_gpus','max_wall_h','worker_budget_gpu_h','provider_max_attempts','seed',
             'cpus_per_task','mem_gb','account','partition','gpu_type','llm_gpu')
    result = {k:getattr(args,k,None) for k in names}
    origins = {k:('cli_or_parser_default' if k == 'gpu_type' else 'cli')
               for k,v in result.items() if v is not None}
    if defn.template.get('configuration_authority') == AUTHORITY:
        run = defn.campaign.run
        for key,value,origin in (
            ('worker_gpus',','.join(run.worker_gpus),'campaign.run.worker_gpus'),
            ('max_wall_h',run.max_wall_hours,'campaign.run.max_wall_hours'),
            ('seed',run.seed,'campaign.run.seed'),('llm_gpu',run.llm_gpu,'campaign.run.llm_gpu')):
            if result[key] is None:
                result[key]=value
                origins[key]=('default:run.seed' if key == 'seed' and
                              'seed' not in defn.raw.get('run', {}) else origin)
        if result['worker_budget_gpu_h'] is None:
            # Physical ceiling; spending still needs prepare/approval. Explicit CLI
            # can choose a smaller budget, checked by parse_launch.
            workers = [g.strip() for g in str(result['worker_gpus']).split(',') if g.strip()]
            result['worker_budget_gpu_h']=len(workers)*result['max_wall_h']
            origins['worker_budget_gpu_h']='derived: worker_count * resolved max_wall_h'
    return result, origins

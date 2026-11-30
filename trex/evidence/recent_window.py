"""One snapshot-bound collection-time window; no execution or filtering policy."""
from math import isfinite


def bounds(now, hours):
    if (type(now) not in (int,float) or not isfinite(now)
            or type(hours) not in (int,float) or not isfinite(hours) or hours <= 0):
        raise ValueError("Recent window needs finite time and positive hours")
    return {"start": float(now)-float(hours)*3600., "end": float(now)}


from .window import validate  # noqa: E402,F401 - re-export; the leaf module keeps qualification closures small


def collected_at(record):
    value=(record.bins or {}).get('worker_observed_at')
    if isinstance(value,bool) or not isinstance(value,(str,int,float)):
        return None
    try:
        value=float(value)
        return value if isfinite(value) and value>=0 else None
    except ValueError:
        return None


def contains(record,window):
    stamp=collected_at(record)
    return None if stamp is None else window['start']<=stamp<=window['end']


def unique_records(results):
    seen=set()
    for record in results:
        if record.result_id not in seen:
            seen.add(record.result_id)
            yield record


def canonical_evaluation(record,spawning):
    from .route_ledger import _is_L_row
    from .attribution import structural_label_conflict
    from ..campaign_profiles import CANONICAL_OBSERVATION_PROFILES
    from ..success_criteria import canonical_metrics_valid
    bins=record.bins or {}
    return (record.exit_status=='ok' and _is_L_row(record,spawning)
            and bins.get('observation_profile') in CANONICAL_OBSERVATION_PROFILES
            and bins.get('evaluation_status')=='complete' and bins.get('canonical_primary')=='true'
            and canonical_metrics_valid(record.metrics) and structural_label_conflict(record) is None)


def evaluation_identity(record):
    bins=record.bins or {}
    value=bins.get('evaluation_key')
    # The verified canonical receipt owns this identity; an obligation alone is not its substitute.
    return ('evaluation_key',value) if isinstance(value,str) and value else None


def first_observations(results,spawning):
    """Archive order owns collection identity; replay never renews the clock."""
    seen=set()
    for record in unique_records(results):
        if canonical_evaluation(record,spawning):
            key=evaluation_identity(record)
            if key is not None:
                if key in seen:
                    continue
                seen.add(key)
        yield record


def select(results,window,spawning):
    validate(window)
    return [r for r in first_observations(results,spawning) if contains(r,window) is True]


def su_owners(results,spawning):
    from .attribution import _strict_su_owned, _su_key
    records=list(first_observations(results,spawning));by_id={r.result_id:r for r in records}
    seen=set();owners=[]
    for record,_ in _strict_su_owned(records,by_id,spawning):
        key=_su_key(record)
        if key is not None and key not in seen:
            seen.add(key);owners.append(record)
    return owners


def trusted_su(results,spawning,status):
    from .attribution import _su_key,is_canonical_su_record
    strict=[r for r in unique_records(results) if is_canonical_su_record(r,spawning)]
    return not strict or (status in {'ok','cached_ok','trusted'} and all(_su_key(r) is not None for r in strict))


def new_su(results,window,spawning,*,su_status):
    from .attribution import is_canonical_su_record
    records=list(unique_records(results))
    recent_strict=[r for r in records if is_canonical_su_record(r,spawning) and contains(r,window) is not False]
    if not recent_strict:
        return 0
    if not trusted_su(records,spawning,su_status):
        return None
    members=[contains(r,window) for r in su_owners(records,spawning)]
    return None if None in members else sum(members)


RECENT_ROUTE_KEYS=('evaluated','strict','new_su','route_gpu_h','new_su_per_route_gpu_h')


def route_counts(results,spawning,route_by_result,window,*,su_status):
    """Observed counts per existing route, with unknowns kept as null.

    route_gpu_h is the GPU-h recorded on that route's result records
    (generation, canonical L and failure rows) first collected in the window, so it pairs with
    new_su by collection time, not by launch; new_su_per_route_gpu_h divides the two (null when
    either is unknown or the cost is zero)."""
    from .attribution import is_canonical_su_record
    records=list(unique_records(results))
    out={rid:{'evaluated':0,'strict':0,'new_su':0,'route_gpu_h':0.0} for rid in route_by_result.values()}
    if window is None:
        return {rid:{k:None for k in RECENT_ROUTE_KEYS} for rid in out}
    validate(window)
    for record in first_observations(records,spawning):
        rid=route_by_result.get(record.result_id)
        if rid is None:
            continue
        member=contains(record,window)
        if member is not False:
            value=out[rid];gpu_h=record.gpu_h
            if (member is None or isinstance(gpu_h,bool) or not isinstance(gpu_h,(int,float))
                    or not isfinite(gpu_h) or gpu_h<0):
                value['route_gpu_h']=None
            elif value['route_gpu_h'] is not None:
                value['route_gpu_h']+=float(gpu_h)
        if not canonical_evaluation(record,spawning) or member is False:
            continue
        value=out[rid];known=member is True and evaluation_identity(record) is not None
        strict=is_canonical_su_record(record,spawning)
        for key,eligible in (('evaluated',True),('strict',strict)):
            if eligible:
                value[key]=None if not known or value[key] is None else value[key]+1
    trusted=trusted_su(records,spawning,su_status)
    for record in su_owners(records,spawning):
        if not canonical_evaluation(record,spawning):
            continue
        rid=route_by_result.get(record.result_id)
        if rid is None:
            continue
        member=contains(record,window)
        if member is None:
            out[rid]['new_su']=None
        elif member and out[rid]['new_su'] is not None:
            out[rid]['new_su']+=1
    for value in out.values():
        if value['strict'] is None or (value['strict'] and not trusted):
            value['new_su']=None
        cost=value['route_gpu_h']
        value['route_gpu_h']=None if cost is None else round(cost,4)
        value['new_su_per_route_gpu_h']=(round(value['new_su']/cost,3)
                                         if value['new_su'] is not None and cost is not None and cost>0 else None)
    return out

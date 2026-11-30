"""Operator-selected observations of canonical SU representatives.

Uses the existing transaction/outbox and exact observation identity. This is not
a success gate, a new reward or a model-written hypothesis. Cluster names are
ephemeral: retain the selected record and test its current cluster membership.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass

from ..identity import RecordRef, digest
from . import ledger, protocols, requests


@dataclass(frozen=True)
class AutomaticObservationPolicy:
    profile: str
    protocol_id: str
    model: str
    seed: int
    max_gpu_fraction: float

    @classmethod
    def parse(cls, value):
        if value is None:
            return None
        if isinstance(value, dict) and value.get('profile') == 'new_su_cross_model_checks':
            return AutomaticObservationPlan.parse(value)
        if not isinstance(value, dict) or set(value) != set(cls.__dataclass_fields__):
            raise ValueError('automatic_observation requires profile, protocol_id, model, seed, max_gpu_fraction')
        result = cls(**value)
        if result.profile != 'new_su_fast_check':
            raise ValueError('Unknown automatic observation profile')
        if result.protocol_id not in {'esmfold2_complex_prediction'} or result.model != 'esmfold2_fast':
            raise ValueError('Automatic observation currently supports only the ESMFold2-Fast adapter')
        if type(result.seed) is not int or result.seed < 0:
            raise ValueError('Automatic observation seed must be a nonnegative integer')
        if (type(result.max_gpu_fraction) not in (int, float)
                or not math.isfinite(result.max_gpu_fraction) or not 0 < result.max_gpu_fraction <= 1):
            raise ValueError('Automatic observation max_gpu_fraction must be in (0, 1]')
        return result


@dataclass(frozen=True)
class ObservationSample:
    protocol_id: str
    model: str
    seed: int


@dataclass(frozen=True)
class AutomaticObservationPlan:
    """Explicit samples, with an optional sub-cap; canonical credit is unchanged."""
    profile: str
    observations: tuple[ObservationSample, ...]
    max_gpu_fraction: float | None

    @classmethod
    def parse(cls, value):
        if not isinstance(value, dict) or set(value) != set(cls.__dataclass_fields__):
            raise ValueError('Automatic v2 requires profile, observations, max_gpu_fraction')
        if value['profile'] != 'new_su_cross_model_checks':
            raise ValueError('Unknown automatic observation profile')
        rows = value['observations']
        if not isinstance(rows, list) or not rows:
            raise ValueError('Automatic v2 observations must be a nonempty list')
        samples = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != set(ObservationSample.__dataclass_fields__):
                raise ValueError('Each automatic sample requires protocol_id, model, seed')
            pid, model, seed = row['protocol_id'], row['model'], row['seed']
            if not isinstance(pid, str) or not isinstance(model, str):
                raise ValueError('Automatic protocol and model must be strings')
            spec = protocols.spec(pid)
            # Validate the explicit model against the protocol's model domain,
            # not its default sample (e.g. an ESM protocol whose default is Full alone).
            _, supported_models = requests._r_sample_plan(spec, {'sample_models': [model]})
            if (spec.get('kind') != 'complex_prediction'
                    or spec.get('execution_family') not in {'observation_esmfold2_r', 'observation_boltz2', 'observation_protenix'}
                    or model not in supported_models):
                raise ValueError('Automatic sample requires a registered cross-predictor model')
            if type(seed) is not int or seed < 0:
                raise ValueError('Automatic observation seed must be a nonnegative integer')
            samples.append(ObservationSample(**row))
        if len(set(samples)) != len(samples):
            raise ValueError('Duplicate automatic observation samples')
        fraction = value['max_gpu_fraction']
        if fraction is not None and (type(fraction) not in (int, float)
                or not math.isfinite(fraction) or not 0 < fraction <= 1):
            raise ValueError('Automatic max_gpu_fraction must be null or in (0, 1]')
        return cls(value['profile'], tuple(samples), fraction)


def _samples(policy):
    if isinstance(policy, AutomaticObservationPlan):
        return policy.observations
    return (ObservationSample(policy.protocol_id, policy.model, policy.seed),)


def _document(policy):
    value = asdict(policy)
    if isinstance(policy, AutomaticObservationPlan):
        value['observations'] = [asdict(sample) for sample in policy.observations]
    return value


def _coverage_entries(state):
    for value in state.get('automatic_observation', {}).get('representatives', {}).values():
        if 'observations' in value:
            yield from value['observations'].values()
        else:
            yield value


def usage(state):
    ids = {v['observation_id'] for v in _coverage_entries(state) if v.get('created')}
    rows = [o for oid, o in ledger.records(state).items() if oid in ids]
    return {'spent_gpu_h': sum(a.get('charged_gpu_h', 0.) for o in rows for a in o['attempts']),
            'reserved_gpu_h': sum(o['reserved_gpu_h'] for o in rows)}


def gpu_h_accounting(state, policy) -> dict:
    """GPU-h of the observations this policy created, reported as its own total.

    Charged = measured GPU-h of their attempts; reserved = their open retry envelope. Observations
    the policy only reused (e.g. an LLM request) are not counted here. The denominator is the
    allocated worker GPU-h of the campaign (ledger ``total_gpu_h`` = ``--worker-budget-gpu-h``).
    """
    default = asdict(_samples(policy)[0])
    records = ledger.records(state)
    seen, by_sample = set(), {}
    for entry in _coverage_entries(state):
        record = records.get(entry['observation_id'])
        if not entry.get('created') or record is None or entry['observation_id'] in seen:
            continue
        seen.add(entry['observation_id'])
        sample = entry.get('sample') or default
        row = by_sample.setdefault(f"{sample['protocol_id']}:{sample['model']}:{sample['seed']}",
                                   {'observations': 0, 'charged_gpu_h': 0., 'reserved_gpu_h': 0.})
        row['observations'] += 1
        row['charged_gpu_h'] += sum(a.get('charged_gpu_h', 0.) for a in record['attempts'])
        row['reserved_gpu_h'] += record['reserved_gpu_h']
    cost = usage(state)
    allocated = state['total_gpu_h']
    return {'charged_gpu_h': cost['spent_gpu_h'], 'reserved_gpu_h': cost['reserved_gpu_h'],
            'allocated_worker_gpu_h': allocated,
            'charged_fraction_of_allocated': cost['spent_gpu_h'] / allocated if allocated else None,
            'cap_gpu_h': None if policy.max_gpu_fraction is None else allocated * policy.max_gpu_fraction,
            'by_sample': dict(sorted(by_sample.items())),
            'basis': 'Observations this policy created (reused ones excluded); the cap bounds charged + reserved; '
                     'allocated = campaign allocated worker GPU-h. Reported apart from generation and canonical L.'}


def validate_binding(value, configured):
    policy = AutomaticObservationPolicy.parse(value)
    if policy is None:
        return
    for sample in _samples(policy):
        config = configured.get(sample.protocol_id)
        if config is None:
            raise ValueError('Automatic observation requires its qualified protocol in the prepared configuration')
        seeds, models = requests._r_sample_plan(protocols.spec(sample.protocol_id), config)
        if sample.seed not in seeds or sample.model not in models:
            raise ValueError('Automatic observation sample is outside the frozen protocol plan')


def summary(state, value):
    policy = AutomaticObservationPolicy.parse(value)
    if policy is None:
        return None
    memory = state.get('automatic_observation', {})
    if isinstance(policy, AutomaticObservationPlan):
        return {**_document(policy), **usage(state),
                'max_gpu_h': (None if policy.max_gpu_fraction is None
                              else state['total_gpu_h'] * policy.max_gpu_fraction),
                'gpu_h_accounting': gpu_h_accounting(state, policy),
                'representatives': len(memory.get('representatives', {})),
                'last_review': memory.get('last_review', {'status': 'not_reviewed'}),
                'meaning': 'Operator-selected advisory samples; no strict/SU credit or extra LLM call. '
                           'Overall campaign resource/time limits and exact-work reuse still apply; '
                           'max_gpu_h = max_gpu_fraction x allocated worker GPU-h; '
                           'a null sub-cap removes only the separate automatic fraction.'}
    return {'profile': policy.profile, 'protocol_id': policy.protocol_id,
            'model': policy.model, 'seed': policy.seed,
            'max_gpu_h': state['total_gpu_h'] * policy.max_gpu_fraction, **usage(state),
            'gpu_h_accounting': gpu_h_accounting(state, policy),
            'representatives': len(memory.get('representatives', {})),
            'last_review': memory.get('last_review', {'status': 'not_reviewed'}),
            'meaning': 'Operator-selected advisory observation; no strict/SU credit or LLM-call requirement. '
                       'The sub-budget is inside the campaign budget; exhaustion defers only automatic observations.'}


def _sample_independent_identity(value):
    value = copy.deepcopy(value)
    value.pop('seeds', None)
    extra = value.pop('extra', {})
    extra.pop('sample_models', None)
    if extra:
        value['extra'] = extra
    return value


#: Refusals recorded per review with their subject (bounded) and the bounded history of earlier reviews.
MAX_REFUSALS = 8
REVIEW_HISTORY = 8
#: Refusals that do not depend on the elected member end that sample's member search.
SAMPLE_WIDE_REFUSALS = frozenset({'deadline', 'automatic_budget', 'campaign_budget', 'observation_unavailable',
                                  'observation_protocol_unknown', 'campaign_stopped', 'evaluator_unavailable'})


def _coverage(memory, rid, sample_key, is_v2):
    """The coverage entry of member ``rid`` for one sample, else None."""
    value = memory['representatives'].get(rid)
    if value is None:
        return None
    return value.get('observations', {}).get(sample_key) if is_v2 else value


def _failed(state, coverage) -> bool:
    """An automatic observation that ended incomplete does not cover its cluster."""
    record = ledger.records(state).get(coverage['observation_id'])
    return record is not None and record['status'] == 'incomplete'


def ensure(adapter, evidence, results, *, spawning_actions=None, remaining_wall_h):
    """Review once per scientific tick; never run from a read-only context projection.

Unknown clustering yields no automatic admission. A current strict cluster is
covered once an elected member has an admitted/reused observation that has not
ended incomplete: a failed observation leaves the cluster to the next
eligible member, never to a retry of the same input (its exact key would reuse
the failed record). A member refused for a member-specific reason (e.g. a
pH-lane refusal of a paired-block member) never blocks the next eligible member;
a sample-wide refusal (deadline, budgets, protocol) ends that sample's search.
Existing transient retry rules own retries; relabeling a cluster does not create
a fresh retry. Explicit LLM observations remain independent. Each review records
one status per cluster and sample, its refusals with their subject (bounded)
and keeps a bounded history of earlier, different reviews.
"""
    policy = AutomaticObservationPolicy.parse(adapter.config.get('automatic_observation'))
    if policy is None:
        return False
    from ..evidence.attribution import is_canonical_su_record
    from ..execution.campaign_runtime import load_snapshot
    from ..execution.tranches import ReservationRejected, _check_budget, _budget_view

    context = evidence.task_context
    snapshot = load_snapshot(adapter, context['snapshot_id'])
    is_v2 = isinstance(policy, AutomaticObservationPlan)
    grouped = {}
    if evidence.foldseek_su_status == 'ok':
        for result in results:
            cluster = (result.bins or {}).get('foldseek_su')
            if (result.target_id == adapter.target.target_id and cluster
                    and is_canonical_su_record(result, spawning_actions)):
                grouped.setdefault(str(cluster), []).append(result.result_id)

    def attempt(state, rid, obligation, cluster, sample, sample_key):
        """(status, detail, trial) of one elected member; ``trial`` is None when refused."""
        ref = obligation['receipt_ref']
        identity = [policy.profile, ref, asdict(sample)] if is_v2 else [policy.profile, ref]
        item = {'request_id': 'auto:' + digest(identity), 'kind': 'complex_prediction',
                'protocol_id': sample.protocol_id, 'input_ref': ref,
                'sample_models': [sample.model], 'sample_seeds': [sample.seed]}
        trial = copy.deepcopy(state)
        try:
            snapshot.resolve(RecordRef(**ref))
            entry = protocols.require_executable(adapter, sample.protocol_id, 'complex_prediction')
            # Reuse a matching already requested superset (e.g. Full+Fast, seeds 0..2).
            # Pending stays pending; an incomplete one is not coverage.
            batch = trial['batches'][obligation['batch_id']]
            native = requests._resolve_input(trial, batch, snapshot, ref)
            prepared = requests._full_ecd(adapter, trial, batch, native, item, entry, snapshot)
            reusable = next((o for o in ledger.records(trial).values()
                if o['status'] != 'incomplete'
                and sample.model in o['frozen_input'].get('sample_models', [])
                and sample.seed in o['frozen_input'].get('sample_seeds', [])
                and _sample_independent_identity(o['request_identity'])
                    == _sample_independent_identity(prepared['identity'])), None)
            exact = ledger.records(trial).get(ledger.observation_id(trial, prepared['key']))
            if reusable is None and exact is not None and exact['status'] == 'incomplete':
                return 'prior_observation_incomplete', None, None
            # Reserve the existing attempt cap/retry envelope, not an optimistic prediction.
            if reusable is None and remaining_wall_h * 3600 < entry['attempt_cap_s']:
                return 'deadline', None, None
            action = {'subject_ref': {'local_id': obligation['batch_id']}, 'observation_requests': [item]}
            response = ({'observation_id': reusable['observation_id'], 'created': False} if reusable else
                        requests.admit(adapter, trial, context, snapshot, action,
                                      decision_id='operator:' + item['request_id'],
                                      cost_lane='core')['observation_requests'][0])
            if response['created']:
                ledger.records(trial)[response['observation_id']]['requests'][-1]['authority'] = 'operator_policy'
            coverage = {
                'input_ref': ref, 'cluster_at_admission': cluster,
                'observation_id': response['observation_id'], 'created': response['created'],
                'authority': 'operator_policy', 'snapshot_id': context['snapshot_id']}
            representatives = trial['automatic_observation']['representatives']
            if is_v2:
                representative = representatives.setdefault(rid, {'input_ref': ref, 'observations': {}})
                representative['observations'][sample_key] = {**coverage, 'sample': asdict(sample)}
            else:
                representatives[rid] = coverage
            cost = usage(trial)
            if (policy.max_gpu_fraction is not None
                    and sum(cost.values()) > trial['total_gpu_h'] * policy.max_gpu_fraction + 1e-10):
                return 'automatic_budget', None, None
            try:
                _check_budget(trial, _budget_view(state))
            except ValueError as exc:
                # Typed for v1 and v2 policies. Automatic observations are core-lane work,
                # so this is the campaign budget.
                return 'campaign_budget', str(exc)[:160], None
        except (requests.ObservationRejected, protocols.ProtocolUnavailable) as exc:
            return exc.code, str(exc)[:160], None
        except (ValueError, KeyError, TypeError, OSError) as exc:
            # One bad input/receipt cannot discard other proposals or canonical work.
            return 'unavailable:' + type(exc).__name__, str(exc)[:160], None
        return ('admitted' if response['created'] else 'reused'), None, trial

    def update(state):
        previous = state.get('automatic_observation', {})
        if previous and previous['policy'] != _document(policy):
            raise ValueError('Automatic observation policy changed on resume')
        state.setdefault('automatic_observation', {'policy': _document(policy), 'representatives': {}})
        counts, refusals, omitted = {}, [], [0]
        def count(reason):
            counts[reason] = counts.get(reason, 0) + 1
        def refuse(reason, detail=None, **subject):
            if len(refusals) >= MAX_REFUSALS:
                omitted[0] += 1
                return
            refusals.append({'reason': reason, **subject, **({'detail': detail} if detail else {})})
        if state.get('scientific_stop_requested'):
            counts['campaign_stopped'] = 1
        elif evidence.foldseek_su_status != 'ok':
            counts['clustering_unavailable'] = 1
        else:
            completed = {o['receipt_ref']['local_id']: o for o in state['obligations'].values()
                         if o.get('status') == 'complete' and o.get('receipt_ref')}
            for cluster, members in grouped.items():
              for sample in _samples(policy):
                memory = state['automatic_observation']
                sample_key = digest(asdict(sample))
                label = f'{sample.protocol_id}:{sample.model}:{sample.seed}'
                elected = {rid: value for rid in members
                           if (value := _coverage(memory, rid, sample_key, is_v2)) is not None}
                if any(not _failed(state, value) for value in elected.values()):
                    count('covered')
                    continue
                # Reuse the elected representative across samples and later ticks; otherwise archive
                # order (no confidence ranking). Members whose observation of this sample failed are skipped.
                prior = [rid for rid in members if rid in memory['representatives']]
                eligible = [rid for rid in prior + [m for m in members if m not in prior]
                            if rid in completed and rid not in elected]
                if not eligible:
                    status = 'failed_observations_only' if elected else 'canonical_receipt_unavailable'
                    refuse(status, cluster=cluster, sample=label)
                    count(status)
                    continue
                for rid in eligible:
                    status, detail, trial = attempt(state, rid, completed[rid], cluster, sample, sample_key)
                    if trial is not None:
                        state.clear()
                        state.update(trial)
                        break
                    refuse(status, detail, cluster=cluster, result_id=rid, sample=label)
                    if status in SAMPLE_WIDE_REFUSALS:
                        break
                count(status)
        review = {'cluster_count': len(grouped), 'status_counts': counts}
        if refusals:
            review['refusals'] = refusals
        if omitted[0]:
            review['refusals_omitted'] = omitted[0]
        memory = state['automatic_observation']
        last = memory.get('last_review')
        if last is not None and last != review:
            memory['review_history'] = [*memory.get('review_history', []), last][-REVIEW_HISTORY:]
        memory['last_review'] = review

    before = adapter.ledger.read()
    try:
        adapter.ledger._mutate('automatic_observation_review', {'snapshot_id': context['snapshot_id']}, update)
    except ReservationRejected:
        return False  # concurrent resource admission; next tick can retry, no partial commitment
    return adapter.ledger.read()['revision'] != before['revision']

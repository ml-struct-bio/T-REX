"""Read-only existing stop/error evidence, without inferring current liveness."""
import json

OPERATIONAL_JSON_NAMES = frozenset({
    'context_integrity_stop.json', 'decision_rejections.json',
    'tranche_wait_state.json', 'operator_interruptions.json',
})


def is_operational_json(name):
    return name in OPERATIONAL_JSON_NAMES or (
        name.endswith('.json') and name.startswith(('llm_auth_stop_', 'llm_context_stop_')))


def read_operational_health(root):
    names = set(OPERATIONAL_JSON_NAMES) | {'controller_errors.jsonl'}
    names.update(p.name for pattern in ('llm_auth_stop_*.json', 'llm_context_stop_*.json')
                 for p in root.glob(pattern))
    data, errors = {}, []
    for name in sorted(names):
        path = root / name
        try:
            if path.is_file():
                data[name] = path.read_bytes()
        except OSError as exc:
            errors.append({'file': name, 'read_error': str(exc)})
    result = operational_health(data)
    result['events'].extend(errors)
    return result


def operational_health(data):
    out = []
    for name, raw in sorted(data.items()):
        if is_operational_json(name) or name == 'controller_errors.jsonl':
            try:
                if name.endswith('.jsonl'):
                    rows, errors = [], []
                    for line_no, line in enumerate(raw.splitlines(), 1):
                        if not line.strip():
                            continue
                        try:
                            value = json.loads(line)
                            if not isinstance(value, dict):
                                raise ValueError('expected object')
                            rows.append(value)
                        except (ValueError, UnicodeError) as exc:
                            errors.append(f'{name}:{line_no}: {exc}')
                    out.append({'file': name, 'records': rows, 'parse_errors': errors})
                else:
                    value = json.loads(raw)
                    if not isinstance(value, dict):
                        raise ValueError('expected object')
                    out.append({'file': name, 'record': value})
            except (ValueError, UnicodeError) as exc:
                out.append({'file': name, 'parse_error': str(exc)})
    return {'scope': 'Recorded operational events, not scheduler liveness or proof that a stop is still active.',
            'events': out}

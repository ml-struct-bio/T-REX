"""Reusable card authoring, separate from target and execution permission.

MethodRegistry consumes these descriptions. This is not a second registry, a
skill loader, a parameter validator or a target-policy resolver. Each read returns
independent data because compatibility renderers derive profile-specific card
hashes and text in place.
"""
from importlib.resources import files
import json
import re
import math
from functools import lru_cache

from .spec import FrozenMap, MethodCard

ROOT = 'data/config/methods'


@lru_cache(maxsize=64)
def _raw(name):
    return files('trex').joinpath(ROOT, name).read_text()


def _read(name):
    return json.loads(_raw(name))


def _index():
    doc = _read('index.json')
    if (not isinstance(doc, dict) or set(doc) != {'schema', 'families', 'profiles'}
            or doc['schema'] != 'trex.method-card-index.v1'
            or not isinstance(doc['families'], dict) or not isinstance(doc['profiles'], dict)):
        raise ValueError('Invalid method-card ownership index')
    for family, path in doc['families'].items():
        if not re.fullmatch(r'[a-z][a-z0-9_]*', family) or path != family + '.json':
            raise ValueError('Method card must belong to its named packaged family')
    return doc


def definition(family):
    index = _index()
    doc = _read(index['families'][family])
    if (not isinstance(doc, dict) or set(doc) - {'schema', 'family', 'variants', 'controller_domains', 'controller_budget'}
            or doc['schema'] != 'trex.method-card-variants.v1' or doc['family'] != family
            or not isinstance(doc['variants'], dict)):
        raise ValueError('Invalid per-method card definition')
    return doc


def card(family, variant):
    doc = definition(family)
    body = doc['variants'][variant]
    if body.get('method_family') != family:
        raise ValueError('Method card family differs from its owner')
    MethodCard(family=family, body=FrozenMap(body)).verify()
    return body


def domain(family, profile='base'):
    """Enforced controller domain; not advisory or native API validity."""
    source = definition(family)['controller_domains'][profile]
    if not isinstance(source, dict):
        raise ValueError('Invalid controller parameter domain')
    result = {}
    for name, rule in source.items():
        if not isinstance(rule, dict):
            raise ValueError('Controller parameter rule must name range or choices')
        if set(rule) == {'range'}:
            values = rule['range']
            if (not isinstance(values, list) or len(values) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                    or values[0] > values[1]):
                raise ValueError('Invalid controller numeric range')
            result[name] = tuple(values)
        elif set(rule) == {'choices'} and isinstance(rule['choices'], list) and rule['choices']:
            result[name] = rule['choices']
        else:
            raise ValueError('Invalid controller parameter rule')
    return result


def domains_for(families):
    return {family: domain(family) for family in families}


def budget_table(field, families):
    if field not in {'cap', 'defaults', 'display_formula'}:
        raise ValueError('Unknown controller budget field')
    return {family: definition(family)['controller_budget'][field] for family in families}


def context(profile):
    definition = _index()['profiles'][profile]
    if (not isinstance(definition, dict) or set(definition) != {'metadata', 'families'}
            or not isinstance(definition['metadata'], dict)
            or not isinstance(definition['families'], list)
            or any(not isinstance(f, str) for f in definition['families'])
            or len(set(definition['families'])) != len(definition['families'])
            or 'cards' in definition['metadata']):
        raise ValueError('Invalid method-card profile')
    return {**definition['metadata'],
            'cards': [card(family, profile) for family in definition['families']]}

"""Pinned author-example settings and explicit campaign-native choices.

The source is ProtonPottsMPNN09682ab inference/design_ph.py. Target direction
and independently identified output seeds are explicit T-REX adaptations.
The content-frozen profiles in ``profiles`` do not import these defaults.
"""
from copy import deepcopy
import math

OFFICIAL_ON_PROFILE_ID = 'proton_v6_official_example_low_pH_ON_v1'
OFFICIAL_OFF_PROFILE_ID = 'proton_v6_official_example_low_pH_OFF_v1'
OFFICIAL_IDS = (OFFICIAL_ON_PROFILE_ID, OFFICIAL_OFF_PROFILE_ID)


def composition(value):
    """A native exact multiset: repeated types are legal, positions stay distinct."""
    letters = value.split('+') if isinstance(value, str) else value
    if (not isinstance(letters, (list, tuple)) or not letters
            or any(type(x) is not str or x not in {'H', 'D', 'E'} for x in letters)):
        raise ValueError('Proton center composition must contain H, D or E')
    return tuple(letters)


def native_settings(parameters=None):
    """Validate exposed native block-descent settings without invented upper caps."""
    parameters = {} if parameters is None else parameters
    if not isinstance(parameters, dict):
        raise ValueError('Proton native_parameters must be a mapping')
    integers = {'max_mutations': 0, 'neighbour_k': 0, 'samples_per_site': 1,
                'block_size': 1, 'block_max_rounds': 1, 'repetitive_window_radius': 0}
    numbers = {'temperature': 0., 'repetitive_window_weight': 0., 'combined_lambda': 0.}
    allowed = set(integers) | set(numbers) | {'placement_region', 'sweep_order'}
    if set(parameters) - allowed:
        raise ValueError('Unsupported Proton native parameter: ' + ', '.join(sorted(set(parameters) - allowed)))
    for key, floor in integers.items():
        if key in parameters and (type(parameters[key]) is not int or parameters[key] < floor):
            raise ValueError(f'Proton {key} must be an integer >= {floor}')
    for key, floor in numbers.items():
        if key in parameters and (type(parameters[key]) not in (int, float)
                or not math.isfinite(parameters[key]) or parameters[key] < floor):
            raise ValueError(f'Proton {key} must be finite and >= {floor}')
    if parameters.get('samples_per_site', 2) > 2**31:
        raise ValueError('Proton independent output count exceeds distinct 32-bit solver seed range')
    if parameters.get('combined_lambda', .3) > 1:
        raise ValueError('Proton combined_lambda must be <= 1')
    if 'placement_region' in parameters:
        regions = parameters['placement_region']
        if (not isinstance(regions, list) or not regions
                or any(type(r) is not str or r not in {'all', 'interface', 'core', 'surface'} for r in regions)
                or len(set(regions)) != len(regions)):
            raise ValueError('Proton placement_region must list native region names')
    if parameters.get('sweep_order', 'position') not in ('position', 'knn', 'energy'):
        raise ValueError('Invalid Proton sweep_order')
    return deepcopy(parameters)


def criteria(direction, parameters=None):
    if direction not in {'low_pH_ON', 'low_pH_OFF'}:
        raise ValueError('Explicit Proton pH direction required')
    protonated = {'H': 'HIS-P', 'D': 'ASP-P', 'E': 'GLU-P'}
    neutral = {'H': 'HIS-S', 'D': 'ASP-D', 'E': 'GLU-D'}
    target, alternative = (protonated, neutral) if direction == 'low_pH_ON' else (neutral, protonated)
    values = dict(method='block_descent', backend='potts', temperature=.05,
                  samples_per_site=2, block_size=3, combined_lambda=.3, seed_source='native',
                  center_types=[target[x] for x in ('H', 'D', 'E')],
                  dep_map={target[x]: [alternative[x]] for x in ('H', 'D', 'E')},
                  forbidden_tokens=['HIS-A', 'ASP-A', 'GLU-A', 'UNK'],
                  placement_by='scan_potts', placement_region=['all'],
                  repetitive_window_parents=['ARG', 'LYS', 'HIS', 'ASP', 'GLU'],
                  repetitive_window_radius=2, repetitive_window_weight=1.,
                  neighbour_k=16, max_mutations=20, record_trajectory=True)
    values.update(native_settings(parameters))
    return values

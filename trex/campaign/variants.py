"""One SU-only / target-goals switch per campaign (the ``variant`` section of campaign.yaml).

The campaign YAML is the SU-only definition of its target. It may carry::

    variant:
      selected: su_only            # or target_goals -- the one switch
      target_goals:
        secondary_goals: goals.json                           # goal list, relative to the YAML
        optimizers: [arcrefine, proton_pottsmpnn_redesign]    # explicit optional availability selection

``prepare`` (``campaign_entry.load_definition``) materializes the selected variant beside the
YAML and reads it like any definition:

* ``su_only``: the definition as written, without the goal optimizers in ``run.enabled_families``
  (SU-only campaigns run no ArcRefine and no Proton-Potts).
* ``target_goals``: the goal list and its explicitly bound tools form a shared available pool.
  A separate explicit ``optimizers`` selection is also available. Exact execution contracts
  and target inputs are still required; qualification is optional with ``--certify``. Structural definitions use their existing optional
  protocol settings.

Derived files are deterministic (content-addressed names), carry a derivation record with the base
hashes and the selection, and never replace the base files. Goals describe outcomes, not tool
permission: available methods still need their explicit execution contracts.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import yaml

VARIANTS = ("su_only", "target_goals")
OPTIMIZERS = ("arcrefine", "proton_pottsmpnn_redesign")
DERIVATION_SCHEMA = "trex.secondary-definition-derivation.v1"
#: The campaign-name token of each variant (``<target>-<model>-suonly`` / ``-goals``).
NAME_TOKENS = {"su_only": "suonly", "target_goals": "goals"}
#: The code a derivation runs (this module and the modules it delegates to, relative to
#: the ``trex`` package); its bytes are part of the materialization key.
DERIVATION_CODE = ("campaign/variants.py", "campaign/structural_definition.py", "campaign_objective.py",
                   "campaign/target_assets.py", "proton/geometry_admission.py", "proton/profiles.py", "identity.py",
                   "observations/protocols.py", "methods/observation_specs.py",
                   "data/config/trex/observation_protocols_v2.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _derivation_code_sha256() -> str:
    root = Path(__file__).resolve().parents[1]
    return hashlib.sha256(json.dumps({name: _sha256(root / name) for name in DERIVATION_CODE},
                                     sort_keys=True).encode()).hexdigest()


def variant_name(name: str, selected: str) -> str:
    """``name`` for the selected variant: the other variant's token replaced, else appended."""
    tokens = name.split("-")
    other = {NAME_TOKENS[v] for v in VARIANTS if v != selected}
    if other & set(tokens):
        return "-".join(NAME_TOKENS[selected] if t in other else t for t in tokens)
    return name if NAME_TOKENS[selected] in tokens else f"{name}-{NAME_TOKENS[selected]}"


def parse(section) -> dict | None:
    """Validate a ``variant`` section (structure only; files are read at materialization)."""
    if section is None:
        return None
    if not isinstance(section, dict) or set(section) - {"selected", "target_goals"}:
        raise ValueError("variant accepts only selected and target_goals")
    if section.get("selected") not in VARIANTS:
        raise ValueError(f"variant.selected must be one of {list(VARIANTS)}")
    goals = section.get("target_goals") or {}
    if not isinstance(goals, dict) or set(goals) - {"secondary_goals", "optimizers", "diagnostics"}:
        raise ValueError("variant.target_goals accepts only secondary_goals, optimizers and diagnostics")
    optimizers = goals.get("optimizers", [])
    if (not isinstance(optimizers, list) or any(o not in OPTIMIZERS for o in optimizers)
            or len(set(optimizers)) != len(optimizers)):
        raise ValueError(f"variant.target_goals.optimizers must be distinct entries of {list(OPTIMIZERS)}")
    path = goals.get("secondary_goals")
    if section['selected'] == 'target_goals':
        if isinstance(path, list):
            from ..campaign_objective import secondary_goals
            secondary_goals({'objectives': {'secondary_goals': path}})
            if not path:
                raise ValueError('variant target_goals requires a nonempty secondary-goal list')
        elif not isinstance(path, str) or not path.strip():
            raise ValueError('variant target_goals needs secondary_goals as a goal-list file or inline list')
    diagnostics = _diagnostic_selection(goals.get("diagnostics"))
    return {"selected": section["selected"],
            "target_goals": {"secondary_goals": copy.deepcopy(path), "optimizers": list(optimizers),
                             **({"diagnostics": diagnostics} if "diagnostics" in goals else {})}}


def _diagnostic_selection(value):
    """An optional variant override of the existing target diagnostic selection."""
    if value is None:
        return {}
    if not isinstance(value, dict) or set(value) - {"enabled_groups"}:
        raise ValueError("variant.target_goals.diagnostics accepts only enabled_groups")
    if "enabled_groups" not in value:
        return {}
    from ..campaign_objective import validate_diagnostic_groups
    return {"enabled_groups": validate_diagnostic_groups(value["enabled_groups"])}


def _check_selection(optimizers, goals):
    if (not isinstance(optimizers, (list, tuple))
            or any(not isinstance(x, str) or x not in OPTIMIZERS for x in optimizers)
            or len(set(optimizers)) != len(optimizers)):
        raise ValueError('optimizers must be distinct supported optional method IDs')
    from ..campaign_objective import secondary_goals
    secondary_goals({'objectives': {'secondary_goals': goals}})
    if 'proton_pottsmpnn_redesign' in optimizers and not goals:
        raise ValueError('Proton requires explicit secondary goals')


def unknown_goal_tools(goals) -> list[str]:
    """Goal tool IDs that are neither a supported optional method nor a registered protocol."""
    from ..campaign_objective import goal_tools
    tools = goal_tools(goals)
    if tools is None:
        return []
    from ..observations import protocols
    return sorted(tools - set(OPTIMIZERS) - protocols.registered())


def _selected_tools(goals, optimizers):
    """Resolve authored tool availability without assigning tools to individual calls."""
    from ..campaign_objective import goal_tools
    tools = goal_tools(goals)
    if tools is None:
        return tuple(optimizers), None
    unknown = unknown_goal_tools(goals)
    if unknown:
        raise ValueError(f'Goal tools are not supported optional methods/protocols: {unknown}')
    methods = tuple(f for f in OPTIMIZERS if f in tools)
    if optimizers and set(optimizers) != set(methods):
        raise ValueError('Goal tools and the explicit optimizers selection disagree; author tools in one place')
    return methods, tools - set(OPTIMIZERS)


def derive(base: Path, output: Path, *, optimizers=None, goals=None, diagnostics=None, stem: str = "secondary",
           in_place: bool = False, name: str | None = None) -> Path:
    """Derive the goals definition of an SU-only base.

    ``in_place=False`` (the authoring script) writes ``secondary.*`` into a new ``output``
    directory. ``in_place=True`` (``materialize``) writes ``{stem}.*`` beside the base YAML, so
    every relative path of the base keeps resolving. ``name`` is the derived campaign name
    (default: the base name + ``-secondary``, the authoring script's).
    """
    from ..campaign_objective import normalize_secondary_goals, diagnostic_groups
    # Custom goal lists never acquire diagnostics from their names or descriptions.
    if goals is None:
        raise ValueError('Derive needs an explicit secondary-goal list ([] for SU-only)')
    goals = normalize_secondary_goals(goals)
    diagnostic_override = _diagnostic_selection(diagnostics)
    if optimizers is None:
        optimizers = ()
    _check_selection(optimizers, goals)
    optimizers, observation_tools = _selected_tools(goals, optimizers)
    optimizers = tuple(x for x in OPTIMIZERS if x in optimizers)
    base = Path(base).resolve()
    output = Path(output).resolve()
    raw = yaml.safe_load(base.read_text())
    raw.pop('variant', None)
    template_path = (base.parent / raw['execution']['tranche_config_path']).resolve()
    template = json.loads(template_path.read_text())
    context_path = (base.parent / raw['memory']['target_context_path']).resolve()
    context = json.loads(context_path.read_text())
    from .structural_definition import SCHEMA as STRUCTURAL_SCHEMA
    from ..document_formats import document_schema
    structural = document_schema(template) == document_schema({'schema': STRUCTURAL_SCHEMA})
    if context['objectives'].get('secondary_goals') != []:
        raise ValueError('Derive a goals variant only from the SU-only definition (secondary_goals: [])')
    if not isinstance(context.get('diagnostics', {}), dict):
        raise ValueError('diagnostics must be an object')
    # A custom goal variant explicitly selects its diagnostics; no unrelated base inheritance.
    if 'enabled_groups' in diagnostic_override:
        groups = set(diagnostic_override['enabled_groups'])
    else:
        groups = set()
    context.setdefault('diagnostics', {})['enabled_groups'] = sorted(groups)
    if not structural:
        raise ValueError('Derive this secondary option only from a structural SU-only definition')
    names = {k: f"{stem}.{suffix}" for k, suffix in
             (("yaml", "yaml"), ("template", "template.json"), ("context", "context.json"),
              ("derivation", "derivation.json"))}
    if in_place:
        output = base.parent
    else:
        output.mkdir(parents=True, exist_ok=False)
    sources = {str(p): _sha256(p) for p in (base, template_path, context_path)}
    raw['name'] = raw['name'] + '-secondary' if name is None else name
    raw['target']['constraint'] = str((base.parent / raw['target']['constraint']).resolve())
    if not in_place:
        # Written to another directory: the base's relative target structure and residue map
        # must still name the base's files. In place, relative paths keep resolving as written.
        for key in ('pdb', 'residue_map'):
            if raw['target'].get(key):
                raw['target'][key] = str((base.parent / raw['target'][key]).resolve())
    if raw['target'].get('geometry'):
        from .target_assets import parse_geometry
        raw['target']['geometry'] = parse_geometry(raw['target']['geometry'], base.parent)
    raw['execution']['tranche_config_path'] = names["template"]
    raw['memory']['target_context_path'] = names["context"]
    raw['run']['enabled_families'] = [family for family in raw['run']['enabled_families']
                                      if family not in OPTIMIZERS or family in optimizers]
    for family in optimizers:
        if family not in raw['run']['enabled_families']:
            raw['run']['enabled_families'].append(family)
    if observation_tools is not None:
        observations = template.setdefault('optional', {}).setdefault('observations', {})
        if 'mouse_af2_refold' in observation_tools:
            observations['mouse_af2_refold'] = {
                'kind': 'mouse_refold', 'lane': 'optional', 'provider': 'trex.observations.backends:af2_observation'}
            from .target_assets import parse_mouse
            raw['target']['mouse'] = parse_mouse(raw['target'].get('mouse'), base.parent)
        missing = observation_tools - set(observations)
        if missing:
            raise ValueError(f'Goal observation tools need their existing protocol configuration: {sorted(missing)}')
    context['objectives']['secondary_goals'] = goals
    if raw['target'].get('ph'):
        from .target_assets import bind_ph_context
        bind_ph_context(context, raw['target']['ph'])
    from ..identity import atomic_json
    files = {"yaml": output / names["yaml"], "template": output / names["template"],
             "context": output / names["context"]}
    _write_text(files["yaml"], yaml.safe_dump(raw, sort_keys=False))
    atomic_json(files["context"], context)
    atomic_json(files["template"], template)
    atomic_json(output / names["derivation"], {
        'schema': DERIVATION_SCHEMA, 'base_files': sources, 'builder_sha256': _sha256(Path(__file__)),
        'outputs': {p.name: _sha256(p) for p in files.values()},
        'selection': {'optimizers': list(optimizers), 'secondary_goal_ids': [g['id'] for g in goals],
                      'diagnostics': {'enabled_groups': sorted(groups)}},
        'scope': 'Explicit optional tools/goals; no qualification or launch authority',
        'primary_unchanged': 'SU per live worker-wall GPU-hour'})
    if sources != {p: _sha256(Path(p)) for p in sources}:
        raise ValueError('A base file changed during the derivation')
    return files["yaml"]


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def materialize(yaml_path: Path) -> Path:
    """The YAML to load for ``yaml_path``'s selected variant (itself when nothing is derived).

    Content-addressed: the same base files and selection always give the same derived names
    and bytes, so draft, approval and launch read one definition.
    """
    yaml_path = Path(yaml_path).resolve()
    raw = yaml.safe_load(yaml_path.read_bytes())
    selection = parse(raw.get('variant')) if isinstance(raw, dict) else None
    if selection is None:
        return yaml_path
    families = list((raw.get('run') or {}).get('enabled_families') or [])
    if selection["selected"] == "su_only":
        _require_su_only_context(yaml_path, raw)  # also when the YAML is used as written
        if not set(families) & set(OPTIMIZERS):
            return yaml_path
        goals, optimizers = [], []
    else:
        selected_goals = selection['target_goals']['secondary_goals']
        goals_path = yaml_path
        if isinstance(selected_goals, list):
            goals = copy.deepcopy(selected_goals)
        else:
            goals_path = (yaml_path.parent / selected_goals).resolve()
            goals = yaml.safe_load(goals_path.read_text())
        if not isinstance(goals, list) or not goals:
            raise ValueError(f"{goals_path} must hold a non-empty secondary-goal list for target_goals")
        optimizers = selection["target_goals"]["optimizers"]
    # Derived files inside the checkout would fail prepare's checkout check as "uncommitted
    # changes"; refuse first, against the same source root prepare checks and snapshots.
    from ..campaign_entry import REPO_ROOT
    if yaml_path.is_relative_to(REPO_ROOT):
        raise ValueError(f"{yaml_path} lies inside the source checkout {REPO_ROOT}; the selected variant "
                         "writes derived definition files beside it. Copy the campaign YAML (and its relative "
                         "inputs) outside the checkout and prepare from the copy")
    inputs = {"base": _sha256(yaml_path), "selection": selection, "goals": goals,
              "code": _derivation_code_sha256()}  # changed derivation code never reuses earlier derived files
    for name, section, key in (("template", "execution", "tranche_config_path"),
                               ("context", "memory", "target_context_path")):
        inputs[name] = _sha256((yaml_path.parent / raw[section][key]).resolve())
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12]
    stem = f"{yaml_path.stem}.{selection['selected']}-{key}"
    derived = yaml_path.with_name(f"{stem}.yaml")
    record = yaml_path.with_name(f"{stem}.derivation.json")
    if derived.is_file() and record.is_file():
        outputs = json.loads(record.read_text()).get("outputs") or {}
        if outputs and all(yaml_path.with_name(n).is_file() and _sha256(yaml_path.with_name(n)) == h
                           for n, h in outputs.items()):
            return derived
    if selection["selected"] == "su_only":
        return _su_only(yaml_path, raw, stem)
    return derive(yaml_path, yaml_path.parent, optimizers=optimizers, goals=goals,
                  diagnostics=selection['target_goals'].get('diagnostics'), stem=stem, in_place=True,
                  name=variant_name(raw.get('name', yaml_path.stem), 'target_goals'))


def check_claim_goal_ids(yaml_path: Path) -> None:
    """Reject target-context claims whose ``goal_ids`` name a goal this campaign never defines.

    A campaign defines the secondary goals of its target context and, when the YAML has a
    ``variant`` section, those of ``variant.target_goals`` (whichever variant is selected:
    a claim of a defined but inactive goal stays hidden in an SU-only run). A goal ID that
    neither defines is an authoring error, not a hidden claim.
    """
    yaml_path = Path(yaml_path).resolve()
    raw = yaml.safe_load(yaml_path.read_bytes())
    memory = raw.get('memory') if isinstance(raw, dict) else None
    context_ref = memory.get('target_context_path') if isinstance(memory, dict) else None
    if not isinstance(context_ref, str):
        return
    context = json.loads((yaml_path.parent / context_ref).resolve().read_text())
    claims = [c for c in context.get('claims') or [] if isinstance(c, dict) and isinstance(c.get('goal_ids'), list)]
    if not claims:
        return
    from .goals import normalize_secondary_goals, secondary_goals
    defined = {goal['id'] for goal in secondary_goals(context) or []}
    named = {goal_id for claim in claims for goal_id in claim['goal_ids']}
    selection = parse(raw.get('variant'))
    if named - defined and selection is not None:
        goals = selection['target_goals']['secondary_goals']
        if isinstance(goals, str):
            goals = yaml.safe_load((yaml_path.parent / goals).resolve().read_text())
        if goals is not None:
            defined |= {goal['id'] for goal in normalize_secondary_goals(goals)}
    unknown = {str(claim.get('id')): sorted(set(claim['goal_ids']) - defined)
               for claim in claims if set(claim['goal_ids']) - defined}
    if unknown:
        listed = '; '.join(f"claim {cid!r}: {ids}" for cid, ids in unknown.items())
        raise ValueError(
            f"target context claims name goal_ids that no secondary goal of this campaign defines ({listed}); "
            f"defined goals: {sorted(defined) or 'none'}. Correct the claim's goal_ids or define the goal "
            "(target context objectives.secondary_goals or variant.target_goals.secondary_goals)")


def _require_su_only_context(yaml_path: Path, raw: dict) -> None:
    context_path = (yaml_path.parent / raw['memory']['target_context_path']).resolve()
    if json.loads(context_path.read_text())['objectives'].get('secondary_goals') != []:
        raise ValueError('variant su_only needs an SU-only target context (secondary_goals: [])')


def _su_only(yaml_path: Path, raw: dict, stem: str) -> Path:
    """SU-only from a base that lists goal optimizers: the same definition without them."""
    from ..identity import atomic_json
    out = copy.deepcopy(raw)
    out.pop('variant', None)
    out['name'] = variant_name(raw.get('name', yaml_path.stem), 'su_only')
    removed = [f for f in out['run']['enabled_families'] if f in OPTIMIZERS]
    out['run']['enabled_families'] = [f for f in out['run']['enabled_families'] if f not in OPTIMIZERS]
    template_path = (yaml_path.parent / raw['execution']['tranche_config_path']).resolve()
    template = json.loads(template_path.read_text())
    derived = yaml_path.with_name(f"{stem}.yaml")
    if template.get('campaign_config') == yaml_path.name:  # a template that names its campaign file
        template['campaign_config'] = derived.name
        context = template.get('context') or {}
        if context.get('path') and not Path(context['path']).is_absolute():
            # The copy lies beside the YAML; its relative context path must name the same file.
            context['path'] = os.path.relpath((template_path.parent / context['path']).resolve(), yaml_path.parent)
        template_out = yaml_path.with_name(f"{stem}.template.json")
        out['execution']['tranche_config_path'] = template_out.name
        atomic_json(template_out, template)
    _write_text(derived, yaml.safe_dump(out, sort_keys=False))
    outputs = {p.name: _sha256(p) for p in (derived, yaml_path.with_name(f"{stem}.template.json"))
               if p.is_file()}
    atomic_json(yaml_path.with_name(f"{stem}.derivation.json"), {
        'schema': DERIVATION_SCHEMA, 'base_files': {str(yaml_path): _sha256(yaml_path)},
        'builder_sha256': _sha256(Path(__file__)), 'outputs': outputs,
        'selection': {'variant': 'su_only', 'removed_optional_methods': removed},
        'scope': 'SU-only: no ArcRefine and no Proton-Potts; target goals empty',
        'primary_unchanged': 'SU per live worker-wall GPU-hour'})
    return derived


__all__ = ["DERIVATION_SCHEMA", "OPTIMIZERS", "VARIANTS", "check_claim_goal_ids",
           "derive", "materialize", "parse"]

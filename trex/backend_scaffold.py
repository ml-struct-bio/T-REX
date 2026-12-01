"""Write an opt-in declarative plugin skeleton without changing existing methods."""
import json
from pathlib import Path

HOOKS = '''"""Implement native I/O and runtime checks before enabling this method."""
from pathlib import Path
from trex.backend_manifest import adapter_from_manifest


def preflight(setup):
    return False, "Native setup/checkpoints and GPU qualification have not been implemented"


def validate_target(context, setup):
    # Return None on success; raise ValueError on unsupported target inputs.
    # Validate full target identity, selected chains, hotspot numbering and
    # native conditioning semantics. Refuse unsupported inputs explicitly.
    raise NotImplementedError("Implement target/chain/hotspot validation")


def build_command(context, setup):
    # Return BackendCommand with direct argv, isolated env and a private output dir.
    # context.candidate.config_delta contains validated declared defaults/overrides.
    raise NotImplementedError("Implement native input translation and command")


def parse_output(directory, context, setup):
    # Verify exact target/binder sequences and residue mapping; emit stable IDs,
    # native namespaced metrics and lineage. Host records actual worker GPU costs.
    raise NotImplementedError("Implement complete native output validation")


ADAPTER = adapter_from_manifest(
    Path(__file__).with_name("method.json"), preflight=preflight,
    validate_target=validate_target, build_command=build_command, parse_output=parse_output,
)
'''


def scaffold(root: Path, *, family: str, module: str, executable: str):
    definition = {
        'schema': 'trex.backend-manifest.v1', 'family': family, 'role': 'generator',
        'runtime_bucket_id': 'rb_' + family + '_unqualified', 'cost_class': 'diagnostic',
        'notes': 'Operator plugin; native outputs require canonical AF2 evaluation.',
        'setup': {'executable': executable},
        'parameters': {'num_designs': {'type': 'integer', 'min': 1, 'max': 4, 'default': 1}},
        'work_budget': {'parameters': ['num_designs'], 'cap': 4},
        'advisory_scores': {'native_quality': 'increase'},
        'execution': {'hard_ceiling_seconds': 7200, 'incremental_parse_interval_seconds': 60},
    }
    (root/'method.json').write_text(json.dumps(definition, indent=2)+'\n')
    (root/(module+'.py')).write_text(HOOKS)
    (root/'README.txt').write_text(
        'T-REX method plugin: '+family+'\n\n'
        '1. Set reviewed native setup paths/pins and parameter types/ranges/defaults in method.json.\n'
        '   Example count/time limits are placeholders, not benchmark recommendations.\n'
        '   Declare actual advisory score names/directions; keep completion counts out of quality.\n'
        '2. Implement the four native hooks in '+module+'.py. Setup alone cannot specify\n'
        '   another tool\'s target/hotspot indexing or validate its output chain identity.\n'
        '3. Keep credentials outside the manifest. Pin weights, source, Python and native protocol\n'
        '   in preflight and archive native effective inputs/outputs in the private output dir.\n'
        '4. Register through PYTHONPATH plus TREX_BACKEND_PLUGINS='+module+':ADAPTER\n'
        '   and add '+family+' to run.enabled_families in the campaign YAML.\n'
        '5. Test target/chain/hotspot translations, parameter rejection, output/lineage identity,\n'
        '   repeated parsing and measured costs, then run a bounded GPU qualification.\n'
        '   Newly generated stubs deliberately fail preflight. Registration does not mean ready.\n\n'
        'The existing host owns scheduling, LLM schemas, archive, worker costs and canonical SU.\n'
        'No native diagnostic metric may be renamed to a canonical AF2 strict-score key.\n'
    )
    return root


def _repository_license() -> str:
    """The T-REX LICENSE text: the source checkout's file, else the installed distribution's copy."""
    checkout = Path(__file__).resolve().parents[1] / "LICENSE"
    if checkout.is_file():
        return checkout.read_text()
    from importlib import metadata
    try:
        distribution = metadata.distribution("trex-binder-design")
    except metadata.PackageNotFoundError:
        distribution = None
    for entry in (distribution.files or []) if distribution is not None else []:
        if entry.name == "LICENSE":
            return entry.read_text()
    raise FileNotFoundError("T-REX LICENSE not found in the checkout or the installed distribution")


def scaffold_package(root: Path, *, family: str, executable: str, qualified: bool = False):
    """Create a separately installable, intentionally unimplemented method package.

    The default manifest is ``trex.backend-manifest.v1``: it needs no qualification
    receipt, so the method runs in an ordinary (uncertified) campaign once its hooks
    are implemented. ``qualified=True`` writes the strict ``trex.backend-manifest.v2``
    manifest, which binds every launch to a GPU qualification receipt and requires a
    ``runtime_identity`` hook.
    """
    package = "trex_" + family
    module_root = root / "src" / package
    module_root.mkdir(parents=True, exist_ok=True)
    scaffold(module_root, family=family, module="adapter", executable=executable)
    manifest = module_root / "method.json"
    data = json.loads(manifest.read_text())
    data.update(target_support={"min_chains": 1, "max_chains": 1,
                                "conditioning": "structure", "hotspots": "optional",
                                "forbidden_surfaces": False},
                evidence_kind="native_diagnostic")
    if qualified:
        data.update(schema="trex.backend-manifest.v2",
                    qualification={"receipt_env": "TREX_" + family.upper() + "_QUALIFICATION"})
    manifest.write_text(json.dumps(data, indent=2) + "\n")
    (root / "LICENSE").write_text(_repository_license())
    hooks = HOOKS if not qualified else HOOKS.replace(
        "ADAPTER = adapter_from_manifest(",
        'def runtime_identity(setup):\n'
        '    # Verify and return immutable source, environment, assets and protocol pins.\n'
        '    # Include external helper scripts and libraries used by native hooks.\n'
        '    raise NotImplementedError("Implement runtime identity verification")\n\n\n'
        'ADAPTER = adapter_from_manifest(').replace(
        "validate_target=validate_target, build_command=build_command, parse_output=parse_output,",
        "validate_target=validate_target, build_command=build_command, parse_output=parse_output,\n"
        "    runtime_identity=runtime_identity,")
    (module_root / "adapter.py").write_text(hooks)
    (module_root / "__init__.py").write_text('"""Optional operator-installed T-REX method."""\n')
    project = (
        '[build-system]\nrequires = ["setuptools>=77", "wheel"]\nbuild-backend = "setuptools.build_meta"\n\n'
        '[project]\nname = ' + json.dumps("trex-" + family.replace("_", "-")) + '\n'
        'version = "0.1.0"\nrequires-python = ">=3.10"\ndependencies = ["trex-binder-design>=1.1.0"]\n\n'
        '[project.entry-points."trex.backends"]\n' + family + ' = "' + package + '.adapter:ADAPTER"\n\n'
        '[tool.setuptools.packages.find]\nwhere = ["src"]\n\n'
        '[tool.setuptools.package-data]\n' + package + ' = ["*.json"]\n')
    (root / "pyproject.toml").write_text(project)
    (root / "README.txt").write_text(
        ("Qualified (trex.backend-manifest.v2) T-REX method package: every launch needs a GPU\n"
         "qualification receipt and a runtime_identity hook.\n" if qualified else
         "T-REX method package (trex.backend-manifest.v1, no qualification receipt).\n") +
        "Implement all native hooks before use.\n"
        "Install this directory in the controller environment (pip install -e PATH).\n"
        "Native dependencies/checkpoints are operator-managed and are not installed here.\n"
        "Keep qualification receipts and outputs OUTSIDE the plugin source directory.\n"
        "See docs/adding_methods.md for the complete acceptance contract.\n")
    return root

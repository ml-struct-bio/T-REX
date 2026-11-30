"""Read the real pinned upstream constructors; GPU inference is not required."""
import ast
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from trex import runtime_overlays


@pytest.fixture(autouse=True)
def patched_upstream(tmp_path, monkeypatch):
    """Apply the shipped patch to the exact two Apache-licensed upstream files."""
    global ROOT
    ROOT = tmp_path / 'backend'
    shutil.copytree(Path(__file__).parent / 'fixtures/pxdesignbench_gpu', ROOT)
    spec = runtime_overlays.manifest()['overlays']['pxdesignbench_gpu']
    real_check_output = subprocess.check_output

    def revision(command, *args, **kwargs):
        if command[:3] == ['git', '-C', str(ROOT)] and command[3:] == ['rev-parse', 'HEAD']:
            return spec['base_commit'] + '\n'
        return real_check_output(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, 'check_output', revision)
    assert runtime_overlays.apply_overlay('pxdesignbench_gpu', ROOT) == 'applied'
    assert runtime_overlays.apply_overlay('pxdesignbench_gpu', ROOT) == 'already_applied'


def namespace(relative):
    path = ROOT / relative
    tree = ast.parse(path.read_text(), filename=str(path))
    # These constructors only need the stdlib plus the checkpoint existence hook.
    # Keep the actual classes/functions, avoiding unrelated native framework imports.
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    scope = {'os': os, 'subprocess': subprocess, 'sys': sys,
             'ABC': __import__('abc').ABC, 'abstractmethod': __import__('abc').abstractmethod,
             '_require': lambda *args: None, 'MPNN_CKPT_PATH': {'vanilla': '/not-used'},
             '__file__': str(path), 'Any': object, 'Dict': dict, 'List': list}
    if relative.endswith('vanilla_mpnn_predictor.py'):
        base = namespace('pxdbench/tools/base.py')
        if 'subprocess_environment' in base:
            scope['subprocess_environment'] = base['subprocess_environment']
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return scope


@pytest.mark.parametrize('relative,name', [
    ('pxdbench/tools/base.py', 'BasePredictor'),
    ('pxdbench/tools/protmpnn/vanilla_mpnn_predictor.py', 'VanillaMPNNPredictor'),
])
@pytest.mark.parametrize('mask,index,expected', [('1', 0, '1'), ('3,1', 0, '3'), ('3,1', 1, '1'),
    ('GPU-first,GPU-second', 1, 'GPU-second'), ('MIG-GPU-first/1/0', 0, 'MIG-GPU-first/1/0'),
    ('0', 0, '0')])
def test_native_child_keeps_allocated_device(monkeypatch, relative, name, mask, index, expected):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    obj = namespace(relative)[name]({'model_type': 'vanilla', 'model_name': 'v_48_020'}, device_id=index)
    # A real child receives exactly the environment used by upstream Popen.
    got = subprocess.check_output([sys.executable, '-c', 'import os; print(os.environ["CUDA_VISIBLE_DEVICES"])'],
                                  env=obj.env, text=True).strip()
    assert got == expected
    assert os.environ['CUDA_VISIBLE_DEVICES'] == mask


@pytest.mark.parametrize('mask,index', [('1', 1), ('3,1', 2), ('', 0), ('-1', 0)])
def test_outside_visible_allocation_is_rejected(monkeypatch, mask, index):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    with pytest.raises(ValueError):
        namespace('pxdbench/tools/base.py')['BasePredictor']({}, device_id=index)


def test_unmasked_standalone_and_explicit_cpu(monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    constructor = namespace('pxdbench/tools/base.py')['BasePredictor']
    assert constructor({}, device_id=2).env['CUDA_VISIBLE_DEVICES'] == '2'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '3,1')
    assert constructor({}, device_id=-1).env['CUDA_VISIBLE_DEVICES'] == '-1'


def test_preflight_probe_rejects_original_backend(tmp_path, monkeypatch):
    from trex.methods.catalog import import_plugin
    adapter = import_plugin('trex_pxdesign.adapter')
    original = tmp_path / 'unpatched'
    shutil.copytree(Path(__file__).parent / 'fixtures/pxdesignbench_gpu', original)
    for package in ('pxdesign', 'protenix', 'colabdesign'):
        (original / (package + '.py')).write_text('')
    metadata = original / 'pxdbench-0.1.2.dist-info'
    metadata.mkdir()
    (metadata / 'METADATA').write_text('Metadata-Version: 2.1\nName: pxdbench\nVersion: 0.1.2\n')
    monkeypatch.setenv('PYTHONPATH', str(original))
    with pytest.raises(ValueError, match='subprocess_environment'):
        adapter.validate_environment({'python': sys.executable, 'repo': str(original)})

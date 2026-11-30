"""Worker-slot mapping owns the GPU mask for extension methods and tools."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trex.backend_extensions import BackendCommand
from trex.native import launch


@pytest.mark.parametrize('family', ['pxdesign', 'bindcraft2', 'arcrefine',
                                   'esmfold2_design', 'esmfold2_r_multichain',
                                   'af2_refilter', 'boltz2', 'protenix_v2'])
@pytest.mark.parametrize('mask,slot,expected', [('3,1', '0', '3'),
                                              ('3,1', '1', '1'),
                                              ('GPU-first,GPU-second', '1', 'GPU-second')])
def test_extension_cannot_replace_controller_assignment(tmp_path, monkeypatch, family, mask, slot, expected):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    monkeypatch.setattr(launch, '_extension_memory_environment', lambda _family: {})
    popen = Mock(return_value=SimpleNamespace())
    monkeypatch.setattr(launch.subprocess, 'Popen', popen)
    command = BackendCommand(argv=('native-worker',), output_dir=tmp_path / 'out',
                             env={'CUDA_VISIBLE_DEVICES': '0'})
    adapter = SimpleNamespace(build_command=lambda _ctx: command)
    context = SimpleNamespace(candidate=SimpleNamespace(method_family=family))
    launch._exec_extension_async(adapter, context, tmp_path, gpu_id=slot)
    assert popen.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'] == expected
    assert popen.call_args.kwargs['start_new_session'] is True

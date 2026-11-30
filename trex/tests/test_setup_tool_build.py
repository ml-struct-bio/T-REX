"""`trex setup` builds Foldseek and MMseqs2 portably, not for the setup node's own CPU."""
from __future__ import annotations

from pathlib import Path

from trex import setup_installation


def test_foldseek_and_mmseqs_configure_for_avx2_not_the_native_cpu(tmp_path: Path, monkeypatch) -> None:
    commands = []
    versions = iter(["", "8dc75c74ad0eddab73cfd905963d13bf74dc012b"])
    monkeypatch.setattr(setup_installation, "_run", lambda command, **kwargs: commands.append(command))
    monkeypatch.setattr(setup_installation, "_tool_version", lambda executable: next(versions))
    source, prefix = tmp_path / "Foldseek", tmp_path / "venv"

    executable = setup_installation._install_tool(source, prefix, "foldseek", "8dc75c74", 4)

    assert executable == prefix / "bin" / "foldseek"
    configure, build, install = commands
    assert configure == ["cmake", "-S", source, "-B", source / "build-trex", "-DCMAKE_BUILD_TYPE=Release",
                         f"-DCMAKE_INSTALL_PREFIX={prefix}", "-DHAVE_MPI=0", "-DHAVE_TESTS=0",
                         "-DNATIVE_ARCH=0", "-DHAVE_AVX2=1"]
    assert build[:2] == ["cmake", "--build"] and install[:2] == ["cmake", "--install"]

"""The off-cluster skip guard names only absolute cluster paths, and only where storage is absent."""
import pytest

from trex.tests.fixtures import cluster_paths


@pytest.fixture(autouse=True)
def default_roots(monkeypatch):
    """The cases below use the default roots, whatever TREX_TEST_CLUSTER_STORAGE says on this host."""
    monkeypatch.setattr(cluster_paths, "CLUSTER_STORAGE", cluster_paths.storage_roots(
        ":".join(cluster_paths.DEFAULT_STORAGE)))


@pytest.mark.parametrize("text,expected", [
    ("[Errno 2] No such file or directory: '/mnt/project/t/residue_map.tsv'",
     ["/mnt/project/t/residue_map.tsv"]),
    ("['wrong target: /cluster/project/t/observed_core.pdb does not have the frozen structure SHA256 0']",
     ["/cluster/project/t/observed_core.pdb"]),
    ("missing /mnt/cluster/project/t/a.json.", ["/mnt/cluster/project/t/a.json"]),
    ("missing /cluster/scratch/PROJECT/run/pytest.log",
     ["/cluster/scratch/PROJECT/run/pytest.log"]),
    # A checkout or temporary path that merely contains a cluster root's name is never excused.
    ("/home/user/cluster/project/T-REX/trex/missing.json", []),
    ("/home/runner/work/mnt/project/x.json", []),
    ("/home/runner/work/cluster/scratch/x.json", []),
    ("/cluster/local/x.json", []),
    ("~/cluster/project/T-REX/x.json", []),
    ("no path at all", []),
])
def test_only_absolute_cluster_paths_are_named_when_storage_is_absent(monkeypatch, text, expected):
    monkeypatch.setattr(cluster_paths, "cluster_storage_mounted", lambda: False)
    assert cluster_paths.unavailable_cluster_paths([text]) == expected


def test_nothing_is_excused_where_cluster_storage_is_mounted(monkeypatch):
    monkeypatch.setattr(cluster_paths, "cluster_storage_mounted", lambda: True)
    assert cluster_paths.unavailable_cluster_paths([
        "/cluster/project/t/missing.pdb", "/cluster/scratch/PROJECT/missing.pdb"]) == []


def test_storage_roots_come_from_the_environment(monkeypatch):
    monkeypatch.setenv(cluster_paths.STORAGE_ENV, "/site/storage/:/site/scratch")
    roots = cluster_paths.storage_roots()
    assert [str(root) for root in roots] == ["/site/storage", "/site/scratch"]
    monkeypatch.setattr(cluster_paths, "CLUSTER_STORAGE", roots)
    monkeypatch.setattr(cluster_paths, "cluster_storage_mounted", lambda: False)
    assert cluster_paths.unavailable_cluster_paths(["missing /site/storage/t/a.json and /cluster/project/t/b.json"]) == [
        "/site/storage/t/a.json"]
    monkeypatch.setenv(cluster_paths.STORAGE_ENV, "relative/path")
    with pytest.raises(ValueError):
        cluster_paths.storage_roots()

"""Fixtures and helpers that ``test_observations_pose_and_geometry_flags.py`` shares with other test modules."""

from trex.tests.fixtures import observation_structures as fx


CHAINS = ("A", "B", "C")


def human_design(tmp_path, *, binder_angle=300.):
    chains = {**fx.trimer(), "D": fx.binder(angle=binder_angle)}
    return fx.write_pdb(tmp_path / "design.pdb", chains)

"""Derived values from the stored campaign counts; no independent record state."""


def source_observation_count(source_families: dict[str, int]) -> int:
    """Total observations from the complete per-source counts; unknown is an explicit source."""
    return sum(source_families.values())


def strict_per_su(strict_count: int, su_count: int) -> float | None:
    """Raw strict result count per current SU; undefined without a positive SU count."""
    return strict_count / su_count if su_count > 0 else None


def pending_work_count(running: int, queued: int) -> int:
    """Derive outstanding worker jobs from the two stored disjoint counts."""
    return running + queued

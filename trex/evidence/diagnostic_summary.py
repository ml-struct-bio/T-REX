"""One on-demand formatter for observed native distributions, without quality grades."""
from collections.abc import Mapping
from .counts import source_observation_count


def _field(value, name, default=None):
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _metric_direction(metric, families):
    from ..evidence_reducer import DIAGNOSTIC_AXIS_THRESHOLDS, ADVISORY_SCORE_DIRECTIONS, _diagnostic_metric_prefix
    from ..success_criteria import STRICT_SUCCESS
    from ..backend_extensions import get_backend_adapter
    directions = set()
    for family in families:
        prefix = _diagnostic_metric_prefix(family)
        name = metric[len(prefix):] if metric.startswith(prefix) else metric.removeprefix(family + "_")
        if family == "proteinmpnn_redesign":
            name = name.removeprefix("mpnn_")
        direction = DIAGNOSTIC_AXIS_THRESHOLDS.get(name, (None, None, None, 0))[2]
        if direction is None:
            direction = ADVISORY_SCORE_DIRECTIONS.get(name)
        if direction is None and name in STRICT_SUCCESS:
            direction = STRICT_SUCCESS[name][1]
        adapter = get_backend_adapter(family)
        if adapter and name in adapter.advisory_score_directions:
            direction = adapter.advisory_score_directions[name]
        directions.add(direction or "unknown")
    return next(iter(directions)) if len(directions) == 1 else "unknown"


def format_diagnostic_summary(stats: Mapping) -> str:
    """Render typed/JSON measurements; no thresholds, transformations or grades."""
    if not stats:
        return "none"
    try:
        def fmt(value):
            return f"{float(value):.3g}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "NA"
        rows = []
        for metric, stat in sorted(stats.items()):
            sources = _field(stat, "source_families", {}) or {}
            source = ",".join(f"{family}:{count}" for family, count in sorted(sources.items()))
            rows.append(
                f"{metric}[src={source}]:{_metric_direction(metric, sources)},n={source_observation_count(sources)},"
                f"median={fmt(_field(stat, 'median_raw'))},"
                f"p25={fmt(_field(stat, 'p25_raw'))},p75={fmt(_field(stat, 'p75_raw'))}"
            )
        return ";".join(rows)
    except Exception as exc:
        return f"error:{type(exc).__name__}"

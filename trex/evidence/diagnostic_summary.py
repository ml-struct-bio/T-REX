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


#: Column order of one ``diagnostic_metric_table`` entry.
TABLE_COLUMNS = ("p25_raw", "median_raw", "p75_raw")


def _name_prefix(names) -> str:
    """The shared leading name segment(s) of a group's metrics, ending at ``_``; "" if none."""
    if len(names) < 2:
        return ""
    first, last = min(names), max(names)
    common = first[:next((i for i, (a, b) in enumerate(zip(first, last)) if a != b), len(first))]
    prefix = common[:common.rfind("_") + 1]
    return prefix if all(len(name) > len(prefix) for name in names) else ""


def metric_table(stats: Mapping) -> dict | None:
    """Every observed metric as ``[p25_raw, median_raw, p75_raw]``, grouped by its source families.

    The values are the archived ones, unrounded. One group per distinct ``source_families``
    mapping, so the per-family counts and ``n`` (their total, the records pooled) are stated
    once. Within a group the exact metric name is ``prefix`` + key (``prefix`` is omitted when
    the names share no leading segment).
    """
    if not stats:
        return None
    groups = {}
    for metric, stat in sorted(stats.items()):
        sources = dict(sorted((_field(stat, "source_families", {}) or {}).items()))
        group = groups.setdefault(tuple(sources.items()), {"source_families": sources,
                                                           "n": source_observation_count(sources), "metrics": {}})
        group["metrics"][metric] = [_field(stat, "p25_raw"), _field(stat, "median_raw"), _field(stat, "p75_raw")]
    out = []
    for key in sorted(groups):
        group = groups[key]
        prefix = _name_prefix(list(group["metrics"]))
        if prefix:
            group = {**group, "prefix": prefix,
                     "metrics": {name[len(prefix):]: values for name, values in group["metrics"].items()}}
        out.append(group)
    return {"columns": list(TABLE_COLUMNS), "groups": out}


def table_metrics(table) -> dict:
    """The exact ``{metric: [p25_raw, median_raw, p75_raw]}`` a ``metric_table`` states."""
    return {(group.get("prefix") or "") + key: values
            for group in (table or {}).get("groups") or () for key, values in (group.get("metrics") or {}).items()}

"""Shared display counts for recent, failed and SU-contributing executions."""


def execution_example_counts(value=None) -> dict[str, int]:
    """Resolve display counts without changing execution or scientific limits.

    Missing categories use four examples; zero disables that category's selection.
    Return a fresh mapping so presentation cannot mutate authored configuration.
    """
    defaults = {"recent": 4, "failure": 4, "su": 4}
    if value is None:
        return defaults
    if not isinstance(value, dict) or set(value) - set(defaults):
        raise ValueError("execution_example_counts accepts only recent, failure and su")
    for name, count in value.items():
        if type(count) is not int or count < 0:
            raise ValueError(f"execution_example_counts.{name} must be an integer >= 0")
    return {**defaults, **value}

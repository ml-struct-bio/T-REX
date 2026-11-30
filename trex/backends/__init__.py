"""Built-in scientific backend launch adapters.

This package owns backend-specific command construction. The campaign
controller remains responsible for scheduling, process observation, parsing,
and archive writes. Import each backend from its submodule; the package itself
imports nothing so that one method's qualification closure excludes the others.
"""

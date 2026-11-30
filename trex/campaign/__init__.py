"""User-facing campaign configuration and inspection APIs.

The scientific controller remains in :mod:`trex.controller`.  This package
owns the boundary between a user-supplied campaign file and that controller:
loading, validation, target resolution, preflight checks, and concise archive
status output.
"""

# Import from submodules; the package imports nothing so that importing one
# submodule does not load the rest of the package.

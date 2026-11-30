# Run a new target

A custom target does not need an entry in the built-in registry. Prepare a PDB
and a copy of [target.json](target.json), replacing its target ID, class, chain
IDs and hotspots. Keep the target ID stable within one campaign.

`chain_ids` identifies target chains in the input PDB. Each hotspot is a chain
ID followed by its residue number and optional insertion code; it must exist
in a configured target chain. Validation checks these constraints and records
the actual PDB/JSON hashes.

## Configure the campaign

Copy [the CD45 campaign](../publication_campaign/README.md) and replace its target
files: point `target.pdb` and `target.constraint` at your files, and write a residue
map and a target context for your structure as described in
[configure a new target](../../docs/new_target.md). Set
`execution.binder_length_request` if the default binder-length range does not fit.
Then continue with step 3 of the README's
[minimal first run](../../README.md#minimal-first-run-cd45). `trex prepare` derives
the native Complexa target entry and freezes a private configuration for the run.

`trex export` infers the target ID from the recorded campaign input.

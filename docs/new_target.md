# Configure a new protein target

A target needs four files, referenced from `campaign.yaml`. No Python code or
registry entry is needed. Start from the [CD45 example](../examples/publication_campaign/README.md)
and replace its target files.

```yaml
target:
  name: my_target
  pdb: target.pdb                      # prepared structure
  constraint: target.constraint.json   # target ID, chains, hotspots
  residue_map: target_residue_map.tsv  # PDB residue -> reference position
  scope: my_target_extracellular_domain  # short label of the prepared construct
memory:
  target_context_path: target.context.json
```

Relative paths resolve next to the YAML file. Keep the `execution` and `policy` values of
the example ([configuration](configuration.md)). Choose
the chains, domain, conformation and hotspots before preparing a run; T-REX does not
decide whether a construct is a suitable design target.

## Structure

The PDB holds the target chains used for design. Use explicit chain IDs. For
Complexa generators, `trex prepare` writes the native Complexa target entry
itself; each target chain must have contiguous positive residue numbers, CA atoms
and no insertion codes. A different crop of the same protein is a different input.

## Constraint (`target.constraint.json`)

```json
{
  "target_id": "my_target_v1",
  "target_class": "receptor",
  "chain_ids": ["A"],
  "hotspots": ["A42", "A77"],
  "forbidden_surfaces": [],
  "assay_geometry": null,
  "developability_filters": {},
  "panel_size_K": 8
}
```

`target_id` names the target in all records. `chain_ids` lists the target chains in
the PDB. Each hotspot is a chain ID followed by a residue number that exists in the
structure; prepare rejects hotspots that do not map. Methods that cannot honour a
constraint (for example forbidden surfaces) are reported unavailable for the target
instead of ignoring it. Leave the other fields as in the example.

## Residue map (`target_residue_map.tsv`)

Tab-separated, one row per residue with a CA atom in every target chain:

```text
chain	prepared_position	canonical_aa	uniprot_position
A	1	P	1
A	2	G	2
```

`prepared_position` is the PDB residue number, `canonical_aa` the one-letter amino
acid, `uniprot_position` the reference position (for example UniProt numbering).
An optional `mature_position` column may be added; leave it out if unknown. Rows
with an empty `prepared_position` annotate unobserved residues and are skipped.
Prepare rejects duplicate keys, residues without a row, wrong amino acids, and
reference positions that disagree with the target context.

## Target context (`target.context.json`)

```json
{
  "schema": "trex.target-context",
  "target": {
    "sequence": "PGVEKFQLHD...",
    "sequence_sha256": "<SHA256 of the sequence bytes>",
    "residue_start": 1
  },
  "objectives": {
    "allocation": {"profile": "su_per_worker_gpu_hour"},
    "secondary_goals": []
  },
  "sources": {
    "structure_reference": {"url": "https://..."}
  },
  "claims": [
    {"id": "construct", "scope": "model_scope", "source_ids": "structure_reference",
     "text": "The structure is the ligand-binding domain only; the transmembrane region is absent."}
  ]
}
```

- `target.sequence` is the exact sequence of the target chain as it appears in the
  PDB (residues with CA atoms, in order); `sequence_sha256` is the SHA256 of those
  bytes. `residue_start` is the reference position of the first residue; positions
  then increase by one along the sequence.
- Discontinuous reference numbering: add `canonical_positions_by_chain`
  (`{"A": [29, 30, 41, ...]}`, one positive reference position per residue in
  sequence order, with exactly the target chains as keys).
- Several chains: add `chain_ids` with either `copies` (a homo-oligomer of
  `sequence`) or `chain_sequences` (`[{"chain_id", "sequence", "sequence_sha256"}, ...]`
  in `chain_ids` order; `sequence` is then the reference chain). Heterogeneous
  chains also require `canonical_positions_by_chain`.
- `objectives.secondary_goals` must be present: `[]` for an SU-only campaign, or a
  list of goals ([secondary goals](goals.md#secondary-goals)).
- `claims` are short background statements for both LLMs; see
  [goals](goals.md#target-context-claims-and-goal_ids).

## Target MSAs (PXDesign and optional predictors)

PXDesign (in the default method pool) and the optional built-in Protenix or Boltz-2
observations need a target MSA, so a new target needs one unless you remove `pxdesign` from
`run.enabled_families` (the `protenix_v2` refilter plugin reads its own `target_msas` from
its runtime entry instead). Build the alignment as in
[other targets](../plugins/trex-pxdesign/DETAILS.md#other-targets) of the PXDesign
details. Give one per distinct target chain in the campaign YAML; prepare checks each alignment
query against the structure and freezes the files:

```yaml
target:
  msa:
    A:
      unpaired: target_A.a3m
      # paired: target_A_paired.a3m          # absent: query-only pairing
      # pxdesign_unpaired: target_A_px.a3m   # a separate PXDesign alignment, if needed
      # pxdesign_msa_mode: query_only_fallback   # for a query-only chain; default searched
```

Identical chains may share one entry. Complexa, ProteinMPNN and the canonical AF2
evaluation do not use an MSA.

## Check and prepare

```bash
trex campaign profile --config "$CONFIG"   # campaign.qwen4.yaml (Qwen4) or campaign.yaml (Claude)
```

prints the target ID, the structure, constraint and context hashes, and fails with
the first input error. Then prepare the run as in the
[first run](first_run.md). Changing any target file
requires a new run.

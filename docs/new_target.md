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

Relative paths resolve next to the YAML file. Keep the `execution` profile values
of the example (`campaign_goal_profile: structural_campaign`,
`information_profile: structural_task_aware`,
`canonical_observation_profile: canonical_af2_structural_target_aligned`,
`planner_card_profile: hypothesis_cards`, `controller_policy: llm_adaptive`,
`evaluation_policy: sequence_evaluation_batches`,
`structural_diversity_profile: tm_score_0_6`, `context_preset: goals`). Choose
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
the PDB. Each hotspot is a chain ID followed by a residue number (and optional
insertion code) that exists in the structure; prepare rejects hotspots that do not
map. Methods that cannot honour a constraint (for example forbidden surfaces) are
reported unavailable for the target instead of ignoring it.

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
  list of goals ([optional goals](../examples/publication_campaign/README.md#optional-goals-and-tools)).
- `claims` (at most 12) are short background statements shown to both LLMs. Each
  has a unique `id`, a `scope` (`reference`, `hypothesis`, `specification`,
  `published_reference`, `official_specification`, `model_scope` or
  `campaign_configuration`) and `text` (at most 1000 characters). Optional
  `source_ids` (one ID or a list) refer to entries of `sources` (at most 12, each
  with an `https://` URL). Optional `goal_ids` show a claim only while one of those
  goals is active. Measured binder results belong in the archive, not in claims.
- The file may be at most 24 KiB, and the view rendered for the LLMs at most 8 KiB.

## Target MSAs (PXDesign and optional predictors)

PXDesign and the optional Protenix or Boltz-2 observations need a target MSA. Give
one per distinct target chain in the campaign YAML; prepare checks each alignment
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
trex campaign profile --config "$STUDY_DIR/campaign.yaml"
```

prints the target ID, the structure, constraint and context hashes, and fails with
the first input error. Then prepare the run as in the README's
[minimal first run](../README.md#minimal-first-run-cd45). Changing any target file
requires a new run.

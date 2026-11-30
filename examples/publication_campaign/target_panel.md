# Same-binder target-panel observation

This is an authoring recipe for the common
`protenix_target_comparison` observation, not a standalone campaign or
an automatic overlay. It compares one binder against explicitly authored target
states using the same predictor/model/seed settings.

1. Copy [the field fragment](target_panel.fields.json). Merge its
   `optional.observations` entry into your own `common.template.json`.
   Keep the campaign YAML pointing at that template.
2. Replace every structure path, SHA256, ordered physical chain sequence,
   construct scope and model limitation. The example sequences and zero hashes
   are placeholders, not biological inputs. The reference structure must have
   exactly the campaign's target chains and sequences. Supply one `on_target`
   reference and at least one `counter_target`; add states as needed.
3. Choose the model list, seeds and attempt cap for your study. The example uses
   Mini/seed101 and an illustrative 1800-second cap; measure a suitable cap on
   your hardware. Each model/seed produces all five native poses per state.
   `protenix-v2` is also supported with its corresponding installed runtime.
4. Add an `observations.protenix_target_comparison` entry to the runtime registry
   whose `execution_contract.predictor_runtime` describes the installed official
   Protenix: `python` (interpreter), `repo` (unchanged checkout at the revision
   pinned by the protocol), `data_root` (containing `common/components.cif` and
   `common/components.cif.rdkit_mol.pkl`), `checkpoints` (model name to
   `<model>.pt` path), `target_msas` (SHA256 of each exact target-chain sequence to
   its A3M file, whose query must equal that sequence) and `files` (path to SHA256
   for the interpreter, the runner and config files, the data files, checkpoints
   and MSAs). Include all physical chains of every state, including changed
   sequences; identical sequences can share an MSA. The binder is query-only.
5. For a campaign with secondary goals, add a goal in the target context or campaign
   variant, with `tools: [protenix_target_comparison]`, an explicit
   description and required experimental evidence. Tool availability and a goal
   description are separate declarations. The LLM decides whether and when to
   request the observation. An SU-only comparison may omit this goal and tool.
6. Prepare and inspect the resolved protocol, frozen state structures/sequences,
   MSA identities and sample plan before submitting. No source-code edit is
   needed to change the states.

The `complex_prediction` observation kind uses the authored assembly here; it
does not require a new full-length target structure. A state with a chain removed
requires its own explicit structure and limitation note.

Results retain all native poses, per-state confidence/interface measurements and
matched model/seed summaries. Pose rank across states is not structural
correspondence. These values are not KD, a no-binding verdict or proof of
specificity. Missing or invalid states never support selectivity. Their causes
remain visible beside valid partial results; the existing retry policy applies
to transient failures, while deterministic input errors require correction.

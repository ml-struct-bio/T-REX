# Examples

Run example commands from the repository root after installing T-REX.

| Example | Purpose | Requirements |
| --- | --- | --- |
| [Analysis demo](analysis_demo/README.md) | Create, validate, inspect and export a small synthetic archive | None; CPU only |
| [CD45 campaign](publication_campaign/README.md) | Ready-to-copy campaign for the README's [minimal first run](../README.md#minimal-first-run-cd45) | Installed backends, assets, Claude Code (or local Qwen) and a GPU allocation |
| [Custom target](custom_target/README.md) | Constraint template for a target outside the built-in registry | Your target structure |

The analysis demo exercises the archive and report tools only; it runs no design or
prediction. A campaign runs through `trex prepare` followed by `sbatch` of the
prepared `launch.sbatch`.

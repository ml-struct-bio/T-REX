# Method plugins

Plugin methods are separate packages under `plugins/`; install the ones you select into the
controller environment and install their native runtime as described in each README. The
default method pool uses four: ProteinMPNN (installed by `trex setup`) and BindCraft2,
RFD4-Proteina and PXDesign (also installed by `trex setup`); the
[Quick Start](../README.md#quick-start) builds the runtime registry ([runtime registry for the plugins](../examples/publication_campaign/README.md#runtime-registry-for-the-plugins)).

| Family | Package | README |
|---|---|---|
| `bindcraft2` | `plugins/trex-bindcraft2` | [BindCraft2](../plugins/trex-bindcraft2/README.md) |
| `rfd4_proteina` | `plugins/trex-rfd4-proteina` | [RFD4-Proteina](../plugins/trex-rfd4-proteina/README.md) |
| `pxdesign` | `plugins/trex-pxdesign` | [PXDesign](../plugins/trex-pxdesign/README.md) |
| `proteinmpnn_redesign`, `solublempnn_redesign` | `plugins/trex-proteinmpnn` | [ProteinMPNN](../plugins/trex-proteinmpnn/README.md) |
| `esmfold2_design`, `esmfold2_full`, `esmfold2_fast` | `plugins/trex-esmfold2` | [ESMFold2](../plugins/trex-esmfold2/README.md) |
| `esmfold2_r_multichain` (observation only) | `plugins/trex-esmfold2-r` | [ESMFold2-R](../plugins/trex-esmfold2-r/README.md) |
| `rfdiffusion3` | `plugins/trex-rfdiffusion3` | [RFdiffusion3](../plugins/trex-rfdiffusion3/README.md) |
| `guideflip` | `plugins/trex-guideflip` | [GuideFlip](../plugins/trex-guideflip/README.md) |
| `bindcraft` | `plugins/trex-bindcraft` | [BindCraft (v1)](../plugins/trex-bindcraft/README.md) |
| `boltzgen` | `plugins/trex-boltzgen` | [BoltzGen](../plugins/trex-boltzgen/README.md) |
| `protenix_v2` (refilter) | `plugins/trex-protenix` | [Protenix](../plugins/trex-protenix/README.md) |

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-bindcraft2
```

Run it with the controller environment active and uv 0.11.1 on `PATH` (as in [`trex setup`](installation.md#what-trex-setup-does));
`.venv-serving` has no `pip`.

Installing a plugin registers its Python adapter only. A plugin method also needs
an execution contract, `methods.<family>.execution_contract`, in the runtime registry;
the contract may narrow the method's parameter ranges, and the LLMs can only choose values
inside them. [plugin_contracts.json](../examples/publication_campaign/plugin_contracts.json)
has examples. A registry with any plugin method must reference a `methods_runtime` file
holding the native runtime entries (`methods.<family>`) of the plugins that read one (ProteinMPNN
reads none)
([runtime registry](running.md#runtime-registry)). `trex prepare` copies that file into the
run and sets `TREX_METHODS_RUNTIME` to the copy; for standalone checks such as
`trex-backend validate` or `trex-methods check`, export `TREX_METHODS_RUNTIME` with the
file's path in the shell.

For a method that takes one exact binder length per launch (PXDesign, ESMFold2-design),
T-REX resolves the proposal to one integer length and passes it as `(L, L)`.

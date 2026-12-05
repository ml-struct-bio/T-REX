# Method plugins

The [first run](first_run.md) needs no plugin. Other generators are separate packages under
`plugins/`; install the ones you select into the controller environment and install
their native runtime as described in each README. For the full method pool (nine generators and
redesigners plus canonical AF2), prepare the native runtime registry and target alignment for PXDesign as described in the
[full-pool example](../examples/publication_campaign/README.md#prepare-the-full-method-pool).

| Family | Package | README |
|---|---|---|
| `bindcraft2` | `plugins/trex-bindcraft2` | [BindCraft2](../plugins/trex-bindcraft2/README.md) |
| `rfd4_proteina` | `plugins/trex-rfd4-proteina` | [RFD4-Proteina](../plugins/trex-rfd4-proteina/README.md) |
| `pxdesign` | `plugins/trex-pxdesign` | [PXDesign](../plugins/trex-pxdesign/README.md) |
| `esmfold2_design`, `esmfold2_full`, `esmfold2_fast` | `plugins/trex-esmfold2` | [ESMFold2](../plugins/trex-esmfold2/README.md) |
| `esmfold2_r_multichain` (observation only) | `plugins/trex-esmfold2-r` | [ESMFold2-R](../plugins/trex-esmfold2-r/README.md) |
| `rfdiffusion3` | `plugins/trex-rfdiffusion3` | [RFdiffusion3](../plugins/trex-rfdiffusion3/README.md) |
| `guideflip` | `plugins/trex-guideflip` | [GuideFlip](../plugins/trex-guideflip/README.md) |
| `protenix_v2` (refilter) | `plugins/trex-protenix` | [Protenix](../plugins/trex-protenix/README.md) |

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-bindcraft2
```

Run it with the controller environment active and uv 0.11.1 on `PATH` (as in [`trex setup`](installation.md#what-trex-setup-does));
`.venv-serving` has no `pip`.

BindCraft2 is T-REX's supported BindCraft integration. The original BindCraft
(v1) is not built in; like any other method it can be added as a plugin
([adding methods](adding_methods.md)).

Installing a plugin registers its Python adapter only. A plugin method also needs
an execution contract in the runtime registry, and a registry with any plugin
method must reference a `methods_runtime` file holding the native runtime entries
of the plugins that read one ([runtime registry](running.md#runtime-registry)).

A generator that takes one binder length per launch declares
`"requires_exact_binder_length": true` and its inclusive native `length_range`
in its plugin manifest. PXDesign and ESMFold2 Design both use this contract.
A proposal can specify an integer, supply an inclusive pair, or omit the length.
The candidate builder samples a delegated length within the campaign search
range and the method's admissible bounds. It uses the campaign seed and proposal
identity so rebuilding the same proposal yields the same integer. The Supervisor
sees that integer and dispatch passes it to the adapter as `(L, L)`.

# trex-proteinmpnn

T-REX sequence-redesign plugin for [ProteinMPNN](https://github.com/dauparas/ProteinMPNN),
part of the default method pool. It registers two families:

| Family | Weights |
|---|---|
| `proteinmpnn_redesign` | `vanilla_model_weights` |
| `solublempnn_redesign` | `soluble_model_weights` (trained on soluble proteins only) |

Both redesign the binder chain of a parent complex on its fixed backbone, with the same
command, defaults and output parsing; only the weights folder differs. Every redesigned
sequence is threaded onto the parent backbone and evaluated with canonical AF2 before it
can count for SU. ProteinMPNN scores are diagnostics only.

## Setup

ProteinMPNN runs from the Complexa checkout (`community_models/ProteinMPNN`) with the
Complexa Python, both set up by `trex setup`, which also links the vanilla and soluble
weights from the asset bundle. `trex setup` also installs this adapter in the controller
environment; reinstall it only after editing it:

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-proteinmpnn
```

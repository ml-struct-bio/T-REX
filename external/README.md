# External backends

Third-party repositories are not vendored here; only the T-REX patches to them
are tracked in `patches/`. `trex setup` places the pinned checkouts here, or point
the installation profile's `TREX_*` paths at installations elsewhere.

Default layout after `trex setup`:

```text
external/
  Proteina-Complexa/   # generation, ColabDesign (AF2) and ProteinMPNN source; .venv
  BindCraft/           # source of the DSSP and DAlphaBall executables Complexa uses; no environment
  Foldseek/            # build tree; binary installed into Proteina-Complexa/.venv
  MMseqs2/             # build tree; binary installed into Proteina-Complexa/.venv
  patches/
```

Plugin backends (BindCraft2, RFD4-Proteina, PXDesign, ESMFold2, Protenix) are
installed separately as described in each plugin README. BindCraft2 is the
supported BindCraft integration; the original BindCraft (v1) is not built in and
can be added as a plugin ([adding methods](../docs/adding_methods.md)).

Backend repositories, environments, model weights and target assets keep their
own licences. The patches modify upstream files; see the
[modification notice](../README.md#third-party-tools-and-licences). Recorded
revisions, checkpoint locations and configuration variables are in
[installation](../docs/installation.md).

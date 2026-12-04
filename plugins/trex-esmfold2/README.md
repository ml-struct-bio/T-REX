# trex-esmfold2

T-REX method plugin for ESMFold2 ([Biohub/esm](https://github.com/Biohub/esm), pinned commit
`43b4548b86762edfa747b07d5f440aad3c33acee`). It registers three families through the
`trex.backends` entry points in `pyproject.toml`:

| Family | Entry point | Role |
|---|---|---|
| `esmfold2_design` | `trex_esmfold2.adapter:design` | Generator: sequence-conditioned binder design with the upstream critic ensemble |
| `esmfold2_full` | `trex_esmfold2.adapter:full` | Refilter: Full ESMFold2 prediction of one existing parent complex |
| `esmfold2_fast` | `trex_esmfold2.adapter:fast` | Refilter: ESMFold2-Fast prediction of one existing parent complex |

```bash
uv pip install --python "$(command -v python)" -e plugins/trex-esmfold2
```

All native scores are diagnostic; SU comes only from canonical AF2. To use a family, list it in
`run.enabled_families` and give it an execution contract (see [Runtime](#runtime)). Campaigns
reject `execution.require_esmfold2: true`: they use sequence evaluation batches, which do not
allow it.

## Runtime

The native runtime is an operator-owned JSON file with one `methods.<family>` entry per
family used. Each entry has `repo` (clean checkout at the pinned commit; `esm` must import from
it), `python`, `assets` (path -> SHA256 for every file used), `models` (model ID -> 40-character
Hugging Face commit), `hf_hub_cache` (offline cache whose `refs/main` matches each pinned commit;
every snapshot file must be in `assets`) and `ccd_path` (CCD dictionary, also in `assets`).
Optional keys: `ipsae_script` (asset-pinned ipSAE script, used by Full/Fast),
`design_source_overlay` (`esmfold2_design` only; an asset-pinned replacement for the upstream
`cookbook/tutorials/binder_design.py`, required for multichain targets) and `gpu_qualification`
(required with `trex prepare --certify`).

Required models: `esmfold2_full` needs `biohub/ESMFold2`, `esmfold2_fast` needs
`biohub/ESMFold2-Fast`, and `esmfold2_design` needs the four hero and fifteen scaling critic
models listed in `src/trex_esmfold2/constants.py`; all three also need `biohub/ESMC-6B`. The worker sets
`ESMCFOLD_CCD_PATH`, `HF_HUB_CACHE` and `HUGGINGFACE_HUB_CACHE` from the entry.

### Weights

T-REX does not redistribute weights; download them from the official
[biohub](https://huggingface.co/biohub) Hugging Face repositories at fixed commits. The
repository does not otherwise record these revisions; the commits below are the ones to put in
`models`. Run the commands with the ESMFold2 interpreter (it provides `huggingface_hub`).
`hf_hub_cache` must have `refs/main` equal to each pinned commit, which a download by commit
does not write, so the helper writes it:

```bash
export HF_HUB_CACHE=<hf_hub_cache>
fetch() {  # fetch <model> <40-character commit>
  <esm_python> -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2], cache_dir=sys.argv[3])' "biohub/$1" "$2" "$HF_HUB_CACHE"
  mkdir -p "$HF_HUB_CACHE/models--biohub--$1/refs"
  printf %s "$2" > "$HF_HUB_CACHE/models--biohub--$1/refs/main"
}

fetch ESMC-6B       af1602ba7406f521b11bf8f81d52af378cde09e4   # all families
fetch ESMFold2      69869f737beffec5294845ede23db5fc0b4f509e   # esmfold2_full; also holds ccd.pkl
fetch ESMFold2-Fast 45fe8656f5b3ef493c17fcf9abe9a2968902e712   # esmfold2_fast

# esmfold2_design: hero critics (their backbone is ESMC-6B)
fetch ESMFold2-Experimental-Fast            ef1fbacdd089429397f09a2b7d9799197bc901f8
fetch ESMFold2-Experimental-Fast-Cutoff2025 13f892d3bc9de27aa475e8a12ec76dba4054f4a2
fetch ESMFold2-Experimental                 61717221f7546753c1fdd5366ae507fe3a40d10f
fetch ESMFold2-Experimental-Cutoff2025      9a7c65fc1fae998c39f448f9b4fd4c0e00b2325f

# esmfold2_design: scaling critics
fetch ESMFold2-Experimental-Fast-base300M-step250k  de96695b33d6bafd4497cec08437a612ff96b7b9
fetch ESMFold2-Experimental-Fast-base300M-step500k  b3d26b993570dc726b7ed8e96e4836bbea48c3d9
fetch ESMFold2-Experimental-Fast-base300M-step750k  6bd19f397a3f43ddf059cf4bfd26c1cc29160b88
fetch ESMFold2-Experimental-Fast-base300M-step1000k 09355a5491ea277b7720679eef545be16b742ff8
fetch ESMFold2-Experimental-Fast-base300M-step1500k 21531e59002c9205284715e28ee802dafb430637
fetch ESMFold2-Experimental-Fast-base600M-step250k  03e2a891459fba839b30854bc7c7cba3a187b311
fetch ESMFold2-Experimental-Fast-base600M-step500k  442da4f3c01ff698b0f10b91a29b3b0493ec899b
fetch ESMFold2-Experimental-Fast-base600M-step750k  51b3b03e0d8f8dd6f53bbc1c65048a7faaf9f200
fetch ESMFold2-Experimental-Fast-base600M-step1000k 5ab6fedc83c286f4448344734a6edf9f56a999ed
fetch ESMFold2-Experimental-Fast-base600M-step1500k 15cf2d6648692f6c17cee1297d8a285476fffa9b
fetch ESMFold2-Experimental-Fast-base6B-step250k    7e61b1244d8445639f488ceb884393c122a668f0
fetch ESMFold2-Experimental-Fast-base6B-step500k    6a311b01b2e2938f32b70f224265501f29be9bd3
fetch ESMFold2-Experimental-Fast-base6B-step750k    9e0a02e92f5146dca6a904b4d60985f5c0b83728
fetch ESMFold2-Experimental-Fast-base6B-step1000k   de6eeaf520ec9f354f971b5d430ead6c9ef9df67
fetch ESMFold2-Experimental-Fast-base6B-step1500k   a69403ad7214ed9f2ae30d4d43b098eaa0ab3c82   # backbone ESMC-6B

# esmfold2_design: ESMC backbones the scaling critics load (esmc_id in their config.json)
fetch ESMC-300M-250000  94746e96b19e0dda28e8c1a6ba8fd0b606c77f8d
fetch ESMC-300M-500000  94d4d5e5fadc8d1ec9d6403ef49ab4fd91689bd9
fetch ESMC-300M-750000  95d416ca3152ce391da2a3d2a1e95c32a455df5a
fetch ESMC-300M-1000000 1c9f429f631457eea4820bca2ea39590b871e6e8
fetch ESMC-300M-1500000 f17ac336174c16fae2fccebaffc86f47025c3c55
fetch ESMC-600M-250000  4adbe455fd8f75992a7ff0645f7e4af1900784d2
fetch ESMC-600M-500000  0ea57fbc8983c535ceacc877a32479bbadd5582c
fetch ESMC-600M-750000  c3d664506ffdf29f98b3e61f7d829a8392bfc5af
fetch ESMC-600M-1000000 67a2cfcfd28528bc9da512d49a4d0215c1aa67c6
fetch ESMC-600M-1500000 f45f700af21f5a88bae2a1e58547ac0b002c362b
fetch ESMC-6B-250000    924070dccc56749e9d4240d1ce87a3fb7084447a
fetch ESMC-6B-500000    ebbac88af6f982cfb8ab2d6aa111375961085e3f
fetch ESMC-6B-750000    4e6341ac7a33a6a0311cd0b2409e554b39aa85e2
fetch ESMC-6B-1000000   7146a46ae41facf145f85bb1715904ddd16f798a
```

Fetch only the families you use: about 52 GB for `esmfold2_full` or `esmfold2_fast` (each with
ESMC-6B) and about 159 GB for `esmfold2_design` (critics 13.5 GB, ESMC-6B 25.4 GB, backbones
119.8 GB). The backbones are not in the T-REX required set, but each scaling critic loads the
backbone named by `esmc_id` in its `config.json` from the cache at run time; list them in
`models` too so preflight checks their refs and hashes. The critics use the original backbone
IDs (`biohub/ESMC-300M-250000` and so on); Hugging Face redirects these to the renamed
repositories (`biohub/ESMC-300M-step250k` and so on), and the cache must keep the original IDs.

`ccd_path` is `ccd.pkl` from `biohub/ESMFold2` (417,306,584 B, SHA256
`9ff44b1927c6b9198e38ffe0928706827a09a350c15530beeeabebfa88038fc5`): use
`<hf_hub_cache>/models--biohub--ESMFold2/snapshots/69869f737beffec5294845ede23db5fc0b4f509e/ccd.pkl`,
or, without the full ESMFold2 download:

```bash
curl -L -o <ccd_dir>/ccd.pkl https://huggingface.co/biohub/ESMFold2/resolve/69869f737beffec5294845ede23db5fc0b4f509e/ccd.pkl
echo "9ff44b1927c6b9198e38ffe0928706827a09a350c15530beeeabebfa88038fc5  <ccd_dir>/ccd.pkl" | sha256sum -c -
```

The upstream README states the MIT licence for these models; check each model card before use.

For a prepared run, list this file in the runtime registry as
`"methods_runtime": {"path": "<absolute path>", "sha256": "<SHA256>"}`
([runtime registry](../../docs/running.md#runtime-registry)). `trex prepare` copies it into the
run and sets `TREX_METHODS_RUNTIME` to the copy; it rejects an installation profile that sets
`TREX_METHODS_RUNTIME`. For standalone checks such as `trex-backend validate` or
`trex-methods check`, export `TREX_METHODS_RUNTIME` with the file's path in the shell.

To be selected by `trex prepare`, each family also needs an execution contract,
`methods.<family>.execution_contract`, in the runtime registry. The contract may narrow the
parameter ranges listed below; the LLMs can only choose values inside the contract's ranges.
[plugin_contracts.json](../../examples/publication_campaign/plugin_contracts.json) has an
example for `esmfold2_design`.

## esmfold2_design

- Target: one to three chains, full target sequence; no structure conditioning. Hotspots are
  optional and mapped to sequence positions. For repeated identical target chains, only the
  hotspots of the first copy that carries any are used; dropped hotspots are recorded.
  `execution.sequence_only_hotspots` in the campaign YAML names this anchor explicitly:
  `esmfold2_design` then receives exactly those hotspots, each of which must be a target hotspot.
- Binder: one exact length (25–250 residues) per launch. A proposal may give an integer, an
  inclusive range or no length; the candidate builder resolves a range or omission to one
  integer (deterministic from the campaign seed and proposal identity) before the Supervisor
  sees the candidate, and the adapter receives it as `(L, L)`.
- Parameters: `num_designs` 1–4 (default 1); `optimization_steps` 75, 150 or 225 (default 150).
- Outputs per design: the critic complexes (`<i>_<critic>.cif`), `critics_<i>.json`,
  `trajectory_<i>.json`; the `ESMFold2-Experimental` complex is the pose sent to canonical AF2.
  Metrics: `esmfold2_design_hero_iptm`, `esmfold2_design_final_loss`,
  `esmfold2_design_completed_critics`.

## esmfold2_full and esmfold2_fast

- Evaluate one parent binder against a single-chain target (sequence only, query-only MSA;
  20 loops, 200 sampling steps, one diffusion sample).
- Parameters: `critic_usage` `evaluation_only` (default) or `outer_loop_selection`, recorded with
  the result; neither makes the result held-out evidence.
- Outputs: `prediction.cif`, `prediction.pdb`, `confidence.npz`. Metrics (prefixed with the
  family name): `iptm`, `ptm`, `binder_plddt_fraction`, `interchain_pae_mean_angstrom`,
  `interface_ca_contact_pairs_8A`, `contact_pae_mean_angstrom_8A` (when contacts exist),
  `target_fit_ca_rmsd_angstrom`, `binder_pose_ca_rmsd_angstrom` (against the parent pose) and,
  with `ipsae_script`, `ipsae_pae10_dist10`.

Every completed output also has `complex_<i>.pdb`, `assessment_<i>.json` and
`completed_<iiii>.json`; only the completion marker is zero-padded to four digits (for example
`complex_0.pdb` and `completed_0000.json`).

## Licence

See the upstream licence of ESM and of each ESMFold2/ESM-C model.

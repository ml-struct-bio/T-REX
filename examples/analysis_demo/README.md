# CPU archive-analysis example

The demo needs no GPU, model weights, LLM account or backend installation. From a
fresh clone, with Python 3.10–3.12:

```bash
git clone --branch v1.1.0 --depth 1 https://github.com/ml-struct-bio/T-REX.git
cd T-REX
python3 -m venv .venv-reader
source .venv-reader/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python examples/analysis_demo/run_demo.py --out ./demo-output
trex-analyze validate --archive-root ./demo-output/archive
trex-analyze summary --archive-root ./demo-output/archive
trex-analyze trace --archive-root ./demo-output/archive --limit 10
trex status ./demo-output/archive
trex report ./demo-output/archive ./demo-output/report
```

Open `demo-output/report/index.html` in a browser.

Choose a new output directory for each run. Existing files are preserved.
The example uses the installed package and existing analysis/export commands;
it requires no GPU, model weights, LLM server, clustering tools or test suite.

## Inputs

[fixture.json](fixture.json) supplies two artificial measurement records.
[toy.pdb](toy.pdb) contains one synthetic coordinate for testing file copying.
The script creates one linked hypothesis, candidate job, selection, dispatch and
evidence summary. No worker runs and no molecular metric is computed. A
synthetic `started` record demonstrates the archive format only.

## Outputs

```text
demo-output/
  archive/          JSONL records, tranche_controller_config.json, DEMO_ONLY.json and toy worker output
  analysis/         validate.json, summary.json, trace.json, schema.json, export.json
  export/           manifest.csv, manifest.json and pdbs/
  checks.json       observed values compared with the expected contract
```

[Expected checks](expected_outputs/checks.json): two result records, one fixture
meeting the strict-success cutoffs, one decision-trace entry and one exported PDB.
The other fixture is excluded from the export. The CSV contains result IDs,
measurements, ranking and source/destination paths. Absolute artifact paths are
created for your chosen output directory.

Validation succeeds with warnings about unperformed clustering and absent
production provenance. They remain visible in `analysis/validate.json`.

Foldseek status is `not_run`; throughput is null. The raw archive's integer
`run_su_count=0` is an uncomputed fixture placeholder, **not a measured SU count**.
The export uses `--no-dedup` to demonstrate the strict-success check, ranking and file
copying without clustering binaries. Its bin annotations do not establish structural
uniqueness. For real data, follow the [analysis guide](../../docs/outputs-and-analysis.md).

For a separate export of the same fixture:

```bash
trex-export --archive-root ./demo-output/archive --target-id synthetic_demo \
  --n 10 --no-dedup --out-dir ./demo-export
```

# Contributing

Open an issue before changing controller policy, strict-success or SU criteria,
archive schemas or backend contracts. Keep pull requests narrowly scoped and
include tests for behavioral changes.

## Run the checks

From the repository root, in a pip-based virtual environment with Python 3.10–3.12
(CI tests 3.10, 3.11 and 3.12). Do not use the controller environment `.venv-serving`
that `trex setup` creates: it has no pip.

```bash
python3 -m venv .venv-dev && source .venv-dev/bin/activate
python -m pip install -e '.[dev,qwen]'   # without qwen, its tests are skipped
python -m pip install $(for plugin in plugins/*/; do printf -- '-e %s ' "$plugin"; done)   # one call, as in CI
python -m pip check
bash scripts/release_check.sh python
```

`scripts/release_check.sh` compiles the package, runs `scripts/check_architecture.py`
(including the prompt snapshot check), the test suite (`trex/tests` and
`plugins/*/tests`), the deterministic policy checks,
shell syntax checks, a whitespace check and an installed-wheel smoke test outside
the checkout. It needs Git and a package index or populated cache. These CPU checks
use synthetic inputs and mocked external processes; they do not establish
molecular-campaign throughput. On a shared cluster, run them in a batch job rather
than on a login node.

The suite prints how many tests were skipped. Set `TREX_MAX_SKIPPED_TESTS` to fail
when more tests are skipped than expected, and `TREX_RELEASE_BASE=<base commit>` to
also whitespace-check committed changes, as CI does. Test markers are registered
in `pyproject.toml` and checked strictly.

After changing dependencies or extras in `pyproject.toml`, regenerate `uv.lock`
with `uv lock` (uv 0.11.1); CI runs `uv lock --check`.

## Prompt snapshots

The LLM prompt catalog is checked against
`trex/data/docs/all_prompts_snapshot.txt`. After an intended prompt change,
regenerate it with:

```bash
python scripts/all_prompts.py > trex/data/docs/all_prompts_snapshot.txt
```

The script pins plugin discovery to the plugin set the snapshot records, loaded
from this checkout's `plugins/`, so the output does not depend on installed
plugins; pass `--use-installed-plugins` to inspect your own installation. The
profile-specific snapshots under `trex/tests/fixtures/snapshots/` are regression
fixtures; `python scripts/release_prompts.py` regenerates the ones in
`trex/tests/fixtures/snapshots/release/`.

Preserve archive keys, action-family IDs, CLI flags, defaults and LLM prompt bytes
unless you intend to change their contracts.

## Add a method or a target

- New design method: [adding a design method](docs/adding_methods.md).
- Secondary goals: [goals and objectives](docs/goals.md).
- New target: [configure a new target](docs/new_target.md).

Do not commit model weights, scientific target structures, generated designs,
credentials, private paths, logs or campaign archives. The analysis example's
synthetic structure is a test fixture.

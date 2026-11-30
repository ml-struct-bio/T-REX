# LLM validation benchmarks

These source-checkout tools validate Planner/Supervisor structured outputs and
measure Supervisor ranking repeatability on synthetic campaign evidence. They
correspond to the types of checks described in the Supplementary Methods.
They do not generate molecules, measure binding or establish campaign throughput.

Run from the repository root with T-REX installed and an authenticated Claude Code CLI:

```bash
python -m benchmarks.llm_validation.planner_validation --help
python -m benchmarks.llm_validation.supervisor_validation --help
python -m benchmarks.llm_validation.supervisor_repeatability --help
```

| Module | Inputs | Output |
| --- | --- | --- |
| `planner_validation` | Five fixed evidence cases, model and repeats | JSON parse/schema validity, card counts, latency and per-call usage |
| `supervisor_validation` | Four evidence cases with fixed hypotheses/candidate jobs | JSON validity and ranking checks |
| `supervisor_repeatability` | Fixed five-candidate case, repeats at the provider default sampling configuration | Pairwise ranking agreement |

Use `--model` and `--out` explicitly. API/local-server routing is disabled.
Temperature is unavailable through Claude Code CLI, so explicit temperature
arguments are rejected. Repeatability means repeated calls with the same
prompt/model and provider defaults. It does not reproduce the paper's Qwen
temperature sweep. Reports must retain this distinction.

The Planner's optional stress case is separate from the five standard cases.
Reports contain synthetic input references and LLM outputs. Review validation
failures and any pruned/omitted candidates before interpreting ranking agreement.
The automated package tests check imports, fixture construction and `--help`;
they do not contact an LLM server or rerun the reported LLM experiment.

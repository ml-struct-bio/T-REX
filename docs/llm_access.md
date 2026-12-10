# LLM access

Choose one of the following profiles for a new campaign. API-key routing (Anthropic API,
Bedrock, Vertex, OpenAI or Gemini keys) is not supported: the Claude runner removes
`ANTHROPIC_*` variables from the CLI environment and campaign profiles reject
API-key providers.

| `llm.profile` | Model | Needs |
|---|---|---|
| `opus5_32k_medium` | Claude Opus 5 through Claude Code | Claude subscription login; no GPU |
| `sonnet55_32k_medium` | Claude Sonnet 5.5 through Claude Code | Claude subscription login; no GPU |
| `qwen_32k` | Local Qwen3.6-27B-FP8, thinking on | vLLM serving environment, weights, one GPU |
| `qwen_32k_nothink` | Local Qwen3.6-27B-FP8, thinking off (Planner temperature 0.2, Supervisor 0.0); the recommended Qwen3.6 profile | as above |
| `qwen4_32k_nothink` | Local Qwen4-35B-A3B-FP8 (`campaign.qwen4.yaml`, the README default), thinking off (Qwen model card sampling: temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5) | its own serving environment (below), weights, one GPU |

All five request at most 32,768 output tokens per call with a 600 s timeout; the
Claude profiles use medium effort.

**Claude Code.** Install Claude Code 2.1.284 or later
([official instructions](https://code.claude.com/docs/en/setup)), then run
`claude auth login`, choose your Claude subscription and check with
`claude auth status`. The login must be usable on the compute nodes (shared home
directory), or store a long-lived token file; compute nodes also need HTTPS access
to the Claude service. Set `run.llm_gpu: null`: every allocated GPU is then a
scientific worker. Details, proxies and the token file: [Claude Code CLI](claude-cli.md).

**Local Qwen.** The run starts a vLLM server on one GPU of the same allocation that
is not a worker. Merge [qwen.fields.yaml](../examples/publication_campaign/qwen.fields.yaml)
into your campaign: `run.llm_gpu` and `llm.server.gpu` name the serving GPU,
`llm.server.python` is the `.venv-serving` interpreter, `llm.server.model_path`
the Qwen3.6-27B-FP8 snapshot (`T-REX-assets/checkpoints/Qwen3.6-27B-FP8`, downloaded by
`trex setup --with-qwen`),
`llm.server.model_manifest` the [model manifest](../config/trex/qwen3_6_27b_fp8_model_manifest.json),
and `llm.base_url` a free local port (`http://127.0.0.1:PORT/v1`). The serving GPU
is not counted in the SU per GPU-hour denominator; report it separately.
`qwen.fields.yaml` also sets 12 hours and four GPUs: GPU 0 serves the model and
GPUs 1-3 are workers. `trex prepare --gpus N --max-wall-h H` overrides both; with
`--gpus` the serving GPU must be `'0'`. The first server start needs `nvcc` ([installation](installation.md#controller-and-serving-environment)).

## Local Qwen4 (example default)

`qwen4_32k_nothink` serves Qwen4-35B-A3B-FP8. It needs a newer vLLM than
`.venv-serving`, so it has its own serving environment; the controller and the Qwen3.6
profiles are unchanged.

1. Install the weights and the environment from the T-REX checkout (rerunning setup is
   safe; [README](../README.md#installation)):

   ```bash
   uv run --locked --python 3.12.13 trex setup --asset-root "$ASSETS" --cuda-home "$CUDA_HOME" --with-qwen4
   ```

   This downloads the snapshot at a fixed revision into
   `T-REX-assets/checkpoints/Qwen4-35B-A3B-FP8` (about 60 GB, every file checked by
   SHA256) and creates `.venv-serving-qwen4` from
   [serving_qwen4_requirements.lock.txt](../config/trex/serving_qwen4_requirements.lock.txt):
   vLLM at commit `45efe472b59f4a474c84309c32c5d33ed7db78d4` (the vLLM commit wheel index),
   PyTorch 2.14 and CUDA 13, so the NVIDIA driver must support CUDA 13. A folder you
   already have can be linked there instead (`mkdir -p "$ASSETS/checkpoints" && ln -s /your/Qwen4-35B-A3B-FP8
   "$ASSETS/checkpoints/Qwen4-35B-A3B-FP8"`); its files are checked and nothing is written into it.
   `llm.server.model_path` can also point to any folder with these files.

2. Merge [qwen4.fields.yaml](../examples/publication_campaign/qwen4.fields.yaml) into
   your campaign instead of `qwen.fields.yaml`. It differs only in `llm.profile`,
   `llm.server.python` (`.venv-serving-qwen4/bin/python`), `llm.server.model_path` and
   `llm.server.model_manifest` ([Qwen4 model manifest](../config/trex/qwen4_35b_a3b_fp8_model_manifest.json)).

To go back to Qwen3.6, merge `qwen.fields.yaml` again. The server flags (Qwen4 reasoning
parser, the vLLM Qwen4 H100 recipe) and the sampling values are set by the profile.

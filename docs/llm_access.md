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
| `qwen_32k_nothink` | Local Qwen3.6-27B-FP8, thinking off (Planner temperature 0.2, Supervisor 0.0); the recommended Qwen profile | as above |

All four request at most 32,768 output tokens per call with a 600 s timeout; the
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
`qwen.fields.yaml` also sets three workers, one serving GPU and 12 hours. For a
smaller run keep the GPU indices consecutive, for example `run.worker_gpus: ['0']`,
`run.llm_gpu: '1'`, `llm.server.gpu: '1'` and `run.charged_worker_gpus: 1`. The first
server start builds GPU kernels with `nvcc`: if `nvcc` is not on the compute nodes'
default `PATH`, add `CUDA_HOME=<CUDA toolkit directory>` to your installation profile.

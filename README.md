# oakestra-modelpack-models

Models for [Oakestra](https://oakestra.io), packaged as [ModelPack](https://github.com/modelpack/model-spec)
OCI artifacts. This repo only has one small YAML file per model. CI downloads the weights from
Hugging Face and pushes the result to GHCR.

## Available models

| Model | Task | Reference | Source | Size | License |
|---|---|---|---|---|---|
| Gemma 4 E4B | chat | `ghcr.io/robertjndw/models/gemma-4-e4b-it:v1` | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | 16.0 GB | Apache-2.0 |
| Granite 4.2 8B (FP8) | chat | `ghcr.io/robertjndw/models/granite-4.2-8b-fp8:v1` | [ibm-granite/granite-4.2-8b-fp8](https://huggingface.co/ibm-granite/granite-4.2-8b-fp8) | 9.6 GB | Apache-2.0 |
| gpt-oss-20b | chat | `ghcr.io/robertjndw/models/gpt-oss-20b:v1` | [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | 13.8 GB | Apache-2.0 |
| Inkling 2 Mini | chat | `ghcr.io/robertjndw/models/inkling-2-mini:v1` | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | 20.2 GB | Apache-2.0 |
| Nemotron 3.5 Decision 8B | decision | `ghcr.io/robertjndw/models/nemotron-3.5-decision-8b:v1` | [nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) | 17.0 GB | OpenMDW-1.1 |
| Qwen 3.8 27B (FP8) | chat | `ghcr.io/robertjndw/models/qwen3.8-27b-fp8:v1` | [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | 30.9 GB | Apache-2.0 |
| Qwen4 35B-A3B (FP8) | chat | `ghcr.io/robertjndw/models/qwen4-35b-a3b-fp8:v1` | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 60.2 GB | Apache-2.0 |
| vLLM-SR d3 | decision | `ghcr.io/robertjndw/models/d3:v1` | [vllm-sr/d3](https://huggingface.co/vllm-sr/d3) | 52.2 GB | Apache-2.0 |
| vLLM-SR d3-flash | decision | `ghcr.io/robertjndw/models/d3-flash:v1` | [vllm-sr/d3-flash](https://huggingface.co/vllm-sr/d3-flash) | 16.8 GB | Apache-2.0 |
| vLLM-SR d3-mini | decision | `ghcr.io/robertjndw/models/d3-mini:v1` | [vllm-sr/d3-mini](https://huggingface.co/vllm-sr/d3-mini) | 9.1 GB | Apache-2.0 |

All sources are on Hugging Face. Gemma 4 E4B and Inkling 2 Mini come as one weights file that is
too big for a GHCR layer, so it gets split into shards during the build (`build.reshard`). The
tensors themselves are not touched.

The d3 and Nemotron models are decision models: they don't generate text, they return a probability
for each option of a choice, yes/no or score question. vLLM serves them on `POST /v1/systemone`, not
`/v1/chat/completions`. d3 needs vLLM 0.34 or newer. Nemotron isn't in a vLLM release yet, use
NVIDIA's `vllm/vllm-openai:nemotron-3.5-decision-8b` image.

## Using a model in Oakestra

Paste the reference into the model "reference" field of the
[oakestra-openai-api](https://github.com/robertjndw/oakestra-openai-api) addon. On the worker, the
[ModelPack CSI driver](https://github.com/modelpack/model-csi-driver) (`model.csi.modelpack.org`)
pulls the artifact and mounts it at `/model`, and the engine (vLLM by default) loads that directory.

Notes:

- The node needs the CSI driver registered.
- The node engine gives a CSI publish 2 minutes, which is not enough to pull a large model. Pull it
  on the node once before the first deployment.

## Adding a model

Create `models/<name>.yaml`:

```yaml
name: qwen3.8-27b-fp8          # must equal the file name; becomes the image repository
version: v1                    # image tag; bump to publish a new build
title: Qwen 3.8 27B (FP8)
description: ...
license: apache-2.0            # SPDX id
task: chat                     # optional: chat (default) or decision; catalog only, not in the artifact
source:
  provider: huggingface        # only provider for now
  repo: Qwen/Qwen3.8-27B-FP8
  revision: c3a462cc3d38cf351f3b26cbd763469eeb74ef81   # full 40 char commit, never a branch
  exclude: []                  # optional globs passed to hf download
metadata:                      # goes into the ModelPack config via the Modelfile
  family: qwen3.8
  arch: transformer
  format: safetensors
  param_size: 27b
  precision: fp8
  reasoning: true
build:                         # optional
  runs_on: ubuntu-24.04        # per model runner override
  reshard: false               # true splits model*.safetensors files above 10 GB into 5 GB shards
```

Rules:

- The file name equals `name`.
- `revision` is a full 40 character commit hash, never a branch.
- Tags are never overwritten. To publish a new build of a model, bump `version`.
- Open a pull request. Validation runs on the PR. Merging to `main` builds and pushes the model.
- Set `task: decision` for decision models; leave it out for chat models.
- Add the model to the table above.

Local check:

```sh
pip install -r scripts/requirements.txt
python scripts/catalog.py validate --remote
```

## How the pipeline works

1. Validate the definitions (schema, naming, Hugging Face repo and revision).
2. Plan a matrix of the changed models.
3. Free disk space on the runner.
4. Download the pinned revision with `hf download`.
5. If `build.reshard` is set, split oversized safetensors files (`scripts/reshard.py`).
6. Generate a Modelfile with `modctl`.
7. `modctl build --raw --output-remote` streams the layers to GHCR, one raw layer per file.

To run it manually, dispatch the `build` workflow (Actions tab, or
`gh workflow run build -f model=<name> -f force=false`) with `model` (a model name or `all`)
and `force` (rebuild even if the tag already exists).

## Limits

- No weights or other large files are ever committed to this repository.
- Maximum 10 GB per file (GHCR layer limit). `build.reshard: true` gets around this for the
  model's own safetensors weights, nothing else.
- About 100 GB per model on the default free runner. Larger models need `build.runs_on` pointing at a
  bigger runner.

## Status

Not tested on a real Oakestra node yet. The pinned modctl writes the current
`application/vnd.cncf.model.*` media types. If the CSI driver does not accept them, change the
modctl pin in `tools.env` to the release that writes the legacy types and rebuild with `force`.

## License

Apache-2.0 for everything in this repo, see `LICENSE`. The models have their own licenses, listed in
the table above.

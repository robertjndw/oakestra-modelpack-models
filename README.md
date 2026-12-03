# oakestra-modelpack-models

Models for [Oakestra](https://oakestra.io), packaged as [ModelPack](https://github.com/modelpack/model-spec)
OCI artifacts. This repo only has one small YAML file per model. CI downloads the weights from
Hugging Face and pushes the result to GHCR.

## Available models

| Model | Reference | Source | Size | License |
|---|---|---|---|---|
| Qwen 3.8 27B (FP8) | `ghcr.io/robertjndw/models/qwen3.8-27b-fp8:v1` | [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) (Hugging Face) | 30.9 GB | Apache-2.0 |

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
```

Rules:

- The file name equals `name`.
- `revision` is a full 40 character commit hash, never a branch.
- Tags are never overwritten. To publish a new build of a model, bump `version`.
- Open a pull request. Validation runs on the PR. Merging to `main` builds and pushes the model.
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
5. Generate a Modelfile with `modctl`.
6. `modctl build --raw --output-remote` streams the layers to GHCR, one raw layer per file.

To run it manually, dispatch the `build` workflow (Actions tab, or
`gh workflow run build -f model=<name> -f force=false`) with `model` (a model name or `all`)
and `force` (rebuild even if the tag already exists).

## Limits

- No weights or other large files are ever committed to this repository.
- Maximum 10 GB per file (GHCR layer limit).
- About 40 GB per model on the default free runner. Larger models need `build.runs_on` pointing at a
  bigger runner.

## Status

Not tested on a real Oakestra node yet. The pinned modctl writes the current
`application/vnd.cncf.model.*` media types. If the CSI driver does not accept them, change the
modctl pin in `tools.env` to the release that writes the legacy types and rebuild with `force`.

## License

Apache-2.0 for everything in this repo, see `LICENSE`. The models have their own licenses, listed in
the table above.

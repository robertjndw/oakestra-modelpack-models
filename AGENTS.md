# AGENTS.md

## What this repo is

Model catalog for Oakestra. One small YAML file per model; CI downloads the weights from Hugging
Face and pushes a ModelPack OCI artifact to `ghcr.io/robertjndw/models/<name>:<version>`.

## Layout

```
models/<name>.yaml            one file per model, file name = model name
schema/model.schema.json      JSON Schema for a model file
scripts/catalog.py            validate | matrix | show
scripts/build-model.sh        download, generate Modelfile, build and push one model
scripts/reshard.py            split safetensors files above the 10 GB layer limit (build.reshard)
scripts/requirements.txt      pinned Python dependencies
tools.env                     pinned modctl version and checksum
.github/workflows/            validate.yml (PRs), build.yml (main and manual dispatch)
```

## Hard rules

- Never commit weights or any large or binary file. Builds download into a temp dir by default; when
  you set `WORK` for a local run, use `.work/` (git-ignored).
- `source.revision` is always a full 40 character commit hash, never a branch or tag.
- Published tags are immutable. To publish a changed build, bump `version`; do not rebuild an existing tag.
- A model's `name` equals its file name (without `.yaml`).
- Reference GitHub Actions by floating major tag only (for example `@v7`), never by SHA or full
  version. Check the latest major (`gh api repos/<owner>/<repo>/releases/latest`) before adding or
  bumping one.
- Tool versions live in `tools.env` (modctl) and `scripts/requirements.txt` (Python). Do not pin
  them anywhere else.

## Commands

```sh
pip install -r scripts/requirements.txt
python scripts/catalog.py validate --remote      # schema checks plus Hugging Face lookups

# Build one model against a local registry
# (needs modctl at the version in tools.env and a running registry:2)
REGISTRY=localhost:5000 NAMESPACE=test/models PLAIN_HTTP=true scripts/build-model.sh models/<name>.yaml
```

## Conventions

- Commits and PR titles are Conventional Commits: `type: subject` or `type(scope): subject`,
  lowercase subject, no trailing period. Types: feat, fix, refactor, perf, docs, test, build, ci, chore.
- Never use em dashes or en dashes in any text (code, comments, docs, commits). Use plain hyphens.
- Comments explain why, not what.
- Keep the model table in `README.md` in sync with `models/`.

#!/usr/bin/env bash
# Build one catalog entry and push it to an OCI registry as a ModelPack artifact.
#
# Usage: scripts/build-model.sh models/<name>.yaml
#
# Environment:
#   NAMESPACE   required, repository prefix such as "owner/models" (lowercased here)
#   REGISTRY    registry host, default ghcr.io
#   WORK        work directory, default a fresh temp dir that is removed on exit
#   FORCE       "true" rebuilds even if the tag already exists, default false
#   PLAIN_HTTP  "true" talks plain HTTP to the registry (local registry:2), default false
#   HF_TOKEN    optional Hugging Face token for gated or rate limited downloads
#   PYTHON      interpreter with scripts/requirements.txt installed, default python3
#
# Expects `modctl` (version from tools.env) and `hf` on PATH, and registry
# credentials already stored by `modctl login`.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

die() {
  if [[ -n "${GITHUB_ACTIONS:-}" ]]; then
    echo "::error::$*" >&2
  else
    echo "error: $*" >&2
  fi
  exit 1
}

notice() {
  if [[ -n "${GITHUB_ACTIONS:-}" ]]; then
    echo "::notice::$*"
  else
    echo "notice: $*"
  fi
}

[[ $# -eq 1 ]] || die "usage: $0 <model-file>"
model_file=$1
[[ -f "$model_file" ]] || die "model file not found: $model_file"

REGISTRY=${REGISTRY:-ghcr.io}
[[ -n "${NAMESPACE:-}" ]] || die "NAMESPACE is required, e.g. owner/models"
# GHCR rejects uppercase repository names, and github.repository_owner keeps the account's casing.
NAMESPACE=$(printf '%s' "$NAMESPACE" | tr '[:upper:]' '[:lower:]')
FORCE=${FORCE:-false}
PLAIN_HTTP=${PLAIN_HTTP:-false}
PYTHON=${PYTHON:-python3}

# Actions expands an unset secret to an empty string, and an empty HF_TOKEN must
# not reach hf as if it were a real credential.
if [[ -z "${HF_TOKEN:-}" ]]; then
  unset HF_TOKEN
fi

created_work=false
if [[ -z "${WORK:-}" ]]; then
  WORK=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/build-model.XXXXXX")
  created_work=true
fi
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)

cleanup() {
  if [[ "$created_work" == true ]]; then
    rm -rf "$WORK"
  fi
}
trap cleanup EXIT

# Assigning first makes a failing catalog.py abort the script; `eval "$(...)"` would
# swallow its exit status.
fields=$("$PYTHON" "$SCRIPT_DIR/catalog.py" show "$model_file" --shell)
eval "$fields"

[[ "$SOURCE_PROVIDER" == huggingface ]] || die "unsupported source provider: $SOURCE_PROVIDER"

REF="$REGISTRY/$NAMESPACE/$MODEL_NAME:$MODEL_VERSION"
MODEL_DIR="$WORK/model"

# Keep modctl state and logs out of $HOME so parallel or repeated local runs do
# not share a content store.
modctl_global=(--storage-dir "$WORK/modctl" --log-dir "$WORK/modctl-logs" --no-progress)
remote_flags=()
if [[ "$PLAIN_HTTP" == true ]]; then
  remote_flags+=(--plain-http)
fi

echo "Model:     $MODEL_TITLE ($MODEL_NAME $MODEL_VERSION)"
echo "Task:      $MODEL_TASK"
echo "Source:    $SOURCE_REPO@$SOURCE_REVISION"
echo "Reference: $REF"
echo "Work dir:  $WORK"

# modctl exits 1 for every failure, so a missing tag is only recognisable by the
# "<ref>: not found" message. Any other error (auth, network, 5xx) stops the build:
# guessing "missing" would overwrite a tag, guessing "exists" would skip the build.
ref_exists() {
  local out last
  if out=$(modctl "${modctl_global[@]}" inspect --remote ${remote_flags[@]+"${remote_flags[@]}"} "$REF" 2>&1); then
    return 0
  fi
  last=$(printf '%s\n' "$out" | tail -n 1)
  if [[ "$last" == *"$REF: not found" ]]; then
    return 1
  fi
  printf '%s\n' "$out" >&2
  die "could not determine whether $REF exists in the registry"
}

if ref_exists; then
  if [[ "$FORCE" != true ]]; then
    notice "$REF already exists, skipping (set FORCE=true to rebuild)"
    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
      printf '### %s\n\nSkipped: %s already exists.\n' "$MODEL_NAME" "\`$REF\`" >>"$GITHUB_STEP_SUMMARY"
    fi
    exit 0
  fi
  echo "$REF exists, rebuilding because FORCE=true"
fi

exclude_args=()
for pattern in ${SOURCE_EXCLUDE[@]+"${SOURCE_EXCLUDE[@]}"}; do
  exclude_args+=(--exclude "$pattern")
done

# `hf download --dry-run` only prints rounded sizes, so ask the Hub API.
# filter_repo_objects is what hf download uses for --exclude.
sizes=$("$PYTHON" - "$SOURCE_REPO" "$SOURCE_REVISION" ${SOURCE_EXCLUDE[@]+"${SOURCE_EXCLUDE[@]}"} <<'PY'
import sys

from huggingface_hub import HfApi
from huggingface_hub.utils import filter_repo_objects

repo, revision, *exclude = sys.argv[1:]
info = HfApi().model_info(repo, revision=revision, files_metadata=True)
files = list(filter_repo_objects(info.siblings or [], ignore_patterns=exclude or None, key=lambda s: s.rfilename))
unknown = [s.rfilename for s in files if s.size is None]
if unknown:
    sys.exit(f"Hub returned no size for: {', '.join(unknown)}")
print(sum(s.size for s in files), max(s.size for s in files))
PY
)
read -r download_bytes largest_bytes <<<"$sizes"

free_bytes=$(( $(df -Pk "$WORK" | awk 'NR == 2 { print $4 }') * 1024 ))
# --output-remote streams from the download, so the weights are on disk only once.
# Resharding briefly holds a second copy of the files it splits.
required_bytes=$(( download_bytes + download_bytes / 10 ))
if [[ "$BUILD_RESHARD" == true ]]; then
  required_bytes=$(( required_bytes + largest_bytes ))
fi
human() { awk -v b="$1" 'BEGIN { printf "%.2f GiB", b / 1073741824 }'; }
echo "Download size: $(human "$download_bytes"), free on $WORK: $(human "$free_bytes")"
if (( free_bytes < required_bytes )); then
  die "not enough disk space in $WORK: need $(human "$required_bytes"), have $(human "$free_bytes")"
fi

# A reused WORK may hold files from another model or revision, and everything in
# MODEL_DIR ends up in the artifact.
rm -rf "$MODEL_DIR"
HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 \
  hf download "$SOURCE_REPO" \
  --revision "$SOURCE_REVISION" \
  --local-dir "$MODEL_DIR" \
  ${exclude_args[@]+"${exclude_args[@]}"}
# hf keeps download metadata in .cache inside --local-dir; it is not part of the model.
rm -rf "$MODEL_DIR/.cache"

if [[ "$BUILD_RESHARD" == true ]]; then
  "$PYTHON" "$SCRIPT_DIR/reshard.py" "$MODEL_DIR"
fi

generate_args=(--output "$WORK" --overwrite --name "$MODEL_NAME")
add_meta() {
  if [[ -n "$2" ]]; then
    generate_args+=("$1" "$2")
  fi
}
add_meta --family "$META_FAMILY"
add_meta --arch "$META_ARCH"
add_meta --format "$META_FORMAT"
add_meta --param-size "$META_PARAM_SIZE"
add_meta --precision "$META_PRECISION"
add_meta --quantization "$META_QUANTIZATION"

# Written outside the model dir so it does not end up in the artifact.
# generate also prints the file, hence /dev/null.
modctl "${modctl_global[@]}" modelfile generate "${generate_args[@]}" "$MODEL_DIR" >/dev/null
echo "----- Modelfile -----"
cat "$WORK/Modelfile"
echo "---------------------"

build_args=(
  -t "$REF"
  -f "$WORK/Modelfile"
  --raw
  --output-remote
  --source-url "https://huggingface.co/$SOURCE_REPO"
  --source-revision "$SOURCE_REVISION"
)
if [[ "$META_REASONING" == true ]]; then
  build_args+=(--reasoning)
fi
modctl "${modctl_global[@]}" build "${build_args[@]}" ${remote_flags[@]+"${remote_flags[@]}"} "$MODEL_DIR"

inspect_json=$(modctl "${modctl_global[@]}" inspect --remote ${remote_flags[@]+"${remote_flags[@]}"} "$REF")
read -r digest layer_count total_bytes < <(
  printf '%s' "$inspect_json" | "$PYTHON" -c '
import json, sys
d = json.load(sys.stdin)
layers = d.get("Layers") or []
print(d["Digest"], len(layers), sum(layer["Size"] for layer in layers))
'
)

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  {
    echo "### $MODEL_NAME"
    echo
    echo "| | |"
    echo "|---|---|"
    echo "| Reference | \`$REF\` |"
    echo "| Digest | \`$digest\` |"
    echo "| Total size | $(human "$total_bytes") ($total_bytes bytes) |"
    echo "| Layers | $layer_count |"
    echo "| Task | $MODEL_TASK |"
    echo "| Source | [$SOURCE_REPO](https://huggingface.co/$SOURCE_REPO/tree/$SOURCE_REVISION) @ \`$SOURCE_REVISION\` |"
    echo
  } >>"$GITHUB_STEP_SUMMARY"
fi

echo "reference: $REF"
echo "digest:    $digest"

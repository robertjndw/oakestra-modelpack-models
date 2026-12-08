#!/usr/bin/env python3
"""Validate model definitions and turn them into CI inputs.

  catalog.py validate [--remote] [FILES...]
  catalog.py matrix (--all | --model NAME | --changed BASE HEAD)
  catalog.py show FILE --shell
"""

import argparse
import fnmatch
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import jsonschema
import yaml

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
SCHEMA = json.loads((ROOT / "schema" / "model.schema.json").read_text())

DEFAULT_RUNNER = "ubuntu-24.04"
# Decimal GB, slightly stricter than GiB.
GB = 1000**3
MAX_FILE_SIZE = 10 * GB  # GHCR rejects layers above 10 GB and every file becomes one layer
# Free disk after cleanup is about 120 GiB; the build needs the model size plus 10 percent.
# Unknown runners are not checked.
RUNNER_BUDGETS = {DEFAULT_RUNNER: 100 * GB}

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
VERSION_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$")
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
# What reshard.py can split: model.safetensors or model-0000X-of-0000N.safetensors, in any folder.
RESHARDABLE_RE = re.compile(r"^(.*/)?model(-\d{5}-of-\d{5})?\.safetensors$")
USER_AGENT = "modelpack-catalog/1.0 (python-urllib)"


class StrictLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(loader, node, deep=False):
    # PyYAML silently keeps the last of duplicate keys, which would hide a copy-paste mistake.
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key {key!r}", key_node.start_mark
            )
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


StrictLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def runs_on(model):
    return model.get("build", {}).get("runs_on", DEFAULT_RUNNER)


def display(path):
    try:
        return str(path.resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def check_file(path):
    """Return (model, errors) for one file; model is None when it cannot be used."""
    try:
        model = yaml.load(path.read_text(), Loader=StrictLoader)
    except yaml.MarkedYAMLError as e:
        mark = e.problem_mark or e.context_mark
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        return None, [f"invalid YAML: {e.problem or e.context}{where}"]
    except (OSError, yaml.YAMLError) as e:
        return None, [" ".join(str(e).split())]

    validator = jsonschema.Draft202012Validator(SCHEMA)
    schema_errors = sorted(validator.iter_errors(model), key=lambda e: list(e.absolute_path))
    if schema_errors:
        return None, [
            f"{'.'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in schema_errors
        ]

    # The schema already enforces the patterns; repeated here so the messages say what is wrong.
    errors = []
    if model["name"] != path.stem:
        errors.append(f"name {model['name']!r} must equal the file name {path.stem!r}")
    if not NAME_RE.match(model["name"]):
        errors.append(f"name {model['name']!r} must match {NAME_RE.pattern}")
    if not VERSION_RE.match(model["version"]):
        errors.append(f"version {model['version']!r} is not a valid OCI tag")
    if not REVISION_RE.match(model["source"]["revision"]):
        errors.append("source.revision must be a full 40 character lowercase commit hash")
    return (None if errors else model), errors


def check_files(paths):
    """Validate files locally. Returns ({path: model}, [error lines])."""
    models, errors, names = {}, [], {}
    for path in paths:
        model, file_errors = check_file(path)
        errors += [f"{display(path)}: {msg}" for msg in file_errors]
        if model is None:
            continue
        if model["name"] in names:
            errors.append(
                f"{display(path)}: duplicate name {model['name']!r}, also in {display(names[model['name']])}"
            )
            continue
        names[model["name"]] = path
        models[path] = model
    return models, errors


def hf_files(repo, revision):
    url = (
        f"https://huggingface.co/api/models/{urllib.parse.quote(repo, safe='/')}"
        f"/revision/{revision}?blobs=true"
    )
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as resp:
        return json.load(resp)


def excluded(filename, patterns):
    # Same matching as `hf download --exclude`: fnmatch on the full path, a trailing slash means a folder.
    return any(fnmatch.fnmatch(filename, p + "*" if p.endswith("/") else p) for p in patterns)


def check_remote(model):
    """Return (summary, [errors]) for the HF repo behind a locally valid model."""
    src = model["source"]
    try:
        info = hf_files(src["repo"], src["revision"])
    except urllib.error.HTTPError as e:
        # HF answers 401 instead of 404 for unknown repos when no token is sent.
        if e.code in (401, 404):
            return None, [f"{src['repo']} at revision {src['revision']} not found on Hugging Face (HTTP {e.code})"]
        return None, [f"Hugging Face API error for {src['repo']}: HTTP {e.code}"]
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        return None, [f"Hugging Face API request failed for {src['repo']}: {e}"]

    errors = []
    if info.get("sha") != src["revision"]:
        errors.append(f"revision resolved to {info.get('sha')}, expected {src['revision']}")
    if info.get("gated") and not src.get("gated", False):
        errors.append(f"{src['repo']} is gated ({info['gated']}) but source.gated is not true")

    files = [f for f in info.get("siblings", []) if not excluded(f["rfilename"], src.get("exclude", []))]
    if not files:
        errors.append("no files left to download after applying source.exclude")
    reshard = model.get("build", {}).get("reshard", False)
    for f in files:
        if "size" not in f:
            errors.append(f"{f['rfilename']}: size unknown, cannot check the GHCR layer limit")
        elif f["size"] > MAX_FILE_SIZE and not (reshard and RESHARDABLE_RE.match(f["rfilename"])):
            hint = "" if reshard else "; set build.reshard: true if it is the model's safetensors weights"
            errors.append(
                f"{f['rfilename']} is {f['size'] / GB:.2f} GB, above the {MAX_FILE_SIZE / GB:.0f} GB GHCR layer limit{hint}"
            )

    total = sum(f.get("size", 0) for f in files)
    budget = RUNNER_BUDGETS.get(runs_on(model))
    if budget is not None and total > budget:
        errors.append(
            f"total size {total / GB:.2f} GB exceeds the {budget / GB:.0f} GB budget of {runs_on(model)}"
        )

    largest = max(files, key=lambda f: f.get("size", 0), default=None)
    summary = f"{total / GB:.2f} GB in {len(files)} files"
    if largest:
        summary += f", largest {largest['rfilename']} {largest.get('size', 0) / GB:.2f} GB"
    return summary, errors


def all_model_files():
    return sorted(MODELS_DIR.glob("*.yaml"))


def cmd_validate(args):
    paths = [Path(p) for p in args.files] or all_model_files()
    if not paths:
        print("no model files found", file=sys.stderr)
        return 1
    models, errors = check_files(paths)
    summaries = []
    for path, model in models.items():
        line = f"{display(path)}: ok {model['name']}:{model['version']} from {model['source']['repo']}"
        if args.remote:
            summary, remote_errors = check_remote(model)
            errors += [f"{display(path)}: {msg}" for msg in remote_errors]
            if remote_errors:
                continue
            line += f", {summary}"
        summaries.append(line)
    for line in errors:
        print(line, file=sys.stderr)
    if errors:
        return 1
    print("\n".join(summaries))
    return 0


def changed_files(base, head):
    def is_commit(rev):
        return subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"],
            cwd=ROOT, capture_output=True,
        ).returncode == 0

    # A new branch push reports an all zero BASE, and a force push can leave BASE unreachable.
    if set(base) == {"0"} or not is_commit(base):
        return all_model_files()
    out = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=AMR", base, head, "--", "models/"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    paths = (ROOT / line for line in out.splitlines())
    return sorted(p for p in paths if p.parent == MODELS_DIR and p.suffix == ".yaml" and p.is_file())


def cmd_matrix(args):
    # Validate the whole catalog so a broken file can never produce a half-built matrix.
    models, errors = check_files(all_model_files())
    if errors:
        for line in errors:
            print(line, file=sys.stderr)
        return 1

    if args.all:
        selected = list(models)
    elif args.model:
        selected = [p for p, m in models.items() if m["name"] == args.model]
        if not selected:
            print(f"unknown model {args.model!r}", file=sys.stderr)
            return 1
    else:
        try:
            selected = changed_files(*args.changed)
        except subprocess.CalledProcessError as e:
            print(f"git diff failed: {e.stderr.strip()}", file=sys.stderr)
            return 1

    include = [
        {"name": models[p]["name"], "file": p.relative_to(ROOT).as_posix(), "runs_on": runs_on(models[p])}
        for p in selected
    ]
    print(json.dumps({"include": include}, separators=(",", ":")))
    return 0


def cmd_show(args):
    path = Path(args.file)
    model, errors = check_file(path)
    if errors:
        for msg in errors:
            print(f"{display(path)}: {msg}", file=sys.stderr)
        return 1

    src, meta = model["source"], model["metadata"]
    fields = {
        "MODEL_NAME": model["name"],
        "MODEL_VERSION": model["version"],
        "MODEL_TITLE": model["title"],
        "MODEL_LICENSE": model["license"],
        "MODEL_TASK": model.get("task", "chat"),
        "SOURCE_PROVIDER": src["provider"],
        "SOURCE_REPO": src["repo"],
        "SOURCE_REVISION": src["revision"],
        "META_FAMILY": meta["family"],
        "META_ARCH": meta["arch"],
        "META_FORMAT": meta["format"],
        "META_PARAM_SIZE": meta["param_size"],
        "META_PRECISION": meta["precision"],
        "META_QUANTIZATION": meta.get("quantization", ""),
        "META_REASONING": "true" if meta.get("reasoning", False) else "false",
        "BUILD_RESHARD": "true" if model.get("build", {}).get("reshard", False) else "false",
    }
    for key, value in fields.items():
        print(f"{key}={shlex.quote(value)}")
    print(f"SOURCE_EXCLUDE=({' '.join(shlex.quote(p) for p in src.get('exclude', []))})")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="check model files (default: all of models/)")
    p.add_argument("--remote", action="store_true", help="also check the Hugging Face repo and sizes")
    p.add_argument("files", nargs="*")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("matrix", help="print the build matrix as one line of JSON")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true")
    group.add_argument("--model", metavar="NAME")
    group.add_argument("--changed", nargs=2, metavar=("BASE", "HEAD"))
    p.set_defaults(func=cmd_matrix)

    p = sub.add_parser("show", help="print one model's fields")
    p.add_argument("file")
    p.add_argument("--shell", action="store_true", required=True, help="as bash assignments for eval")
    p.set_defaults(func=cmd_show)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Split oversized safetensors weights into smaller shards.

  reshard.py MODEL_DIR [--limit BYTES] [--shard-size BYTES]

Every file is pushed as one layer and GHCR caps layers at 10 GB, so a model with a
single big model.safetensors does not fit. Such files are rewritten as
model-0000X-of-0000N.safetensors plus model.safetensors.index.json, which
transformers and vLLM load like any sharded checkpoint. Tensor bytes are copied as is.

No dependencies, and it never holds more than one chunk in memory.
"""

import argparse
import json
import re
import shutil
import struct
import sys
from pathlib import Path

GB = 1000**3
SHARD_RE = re.compile(r"^(?P<prefix>.+)-\d{5}-of-\d{5}$")
CHUNK = 64 * 1024 * 1024


def read_header(path):
    with path.open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    return header, 8 + length


def group_key(path):
    match = SHARD_RE.match(path.stem)
    return path.parent, match["prefix"] if match else path.stem


def plan_shards(tensors, shard_size):
    """Greedy packing in the original order. tensors: [(name, nbytes), ...]"""
    shards, current, used = [], [], 0
    for name, nbytes in tensors:
        if current and used + nbytes > shard_size:
            shards.append(current)
            current, used = [], 0
        current.append(name)
        used += nbytes
    if current:
        shards.append(current)
    return shards


def write_shard(path, names, entries, metadata):
    header, offset = {}, 0
    if metadata:
        header["__metadata__"] = metadata
    for name in names:
        info = entries[name]["info"]
        begin, end = info["data_offsets"]
        header[name] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + end - begin]}
        offset += end - begin
    raw = json.dumps(header, separators=(",", ":")).encode()
    # The format wants the tensor data to start on an 8 byte boundary.
    raw += b" " * (-len(raw) % 8)

    with path.open("wb") as out:
        out.write(struct.pack("<Q", len(raw)))
        out.write(raw)
        open_path, src = None, None
        try:
            for name in names:
                entry = entries[name]
                if entry["path"] != open_path:
                    if src:
                        src.close()
                    open_path, src = entry["path"], entry["path"].open("rb")
                begin, end = entry["info"]["data_offsets"]
                src.seek(entry["data_start"] + begin)
                left = end - begin
                while left:
                    chunk = src.read(min(CHUNK, left))
                    if not chunk:
                        raise OSError(f"{entry['path']} ended while reading {name}")
                    out.write(chunk)
                    left -= len(chunk)
        finally:
            if src:
                src.close()
    return 8 + len(raw) + offset


def reshard_group(directory, prefix, files, limit, shard_size):
    # transformers only looks for model.safetensors.index.json. Shards with another
    # prefix would push fine and then not load.
    if prefix != "model":
        sys.exit(f"{files[0]} is above the layer limit but only model*.safetensors can be resharded")

    entries, order, metadata = {}, [], None
    for path in files:
        header, data_start = read_header(path)
        file_meta = header.pop("__metadata__", None)
        metadata = metadata or file_meta
        for name, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            if name in entries:
                sys.exit(f"tensor {name} appears in more than one file of {directory}")
            entries[name] = {"path": path, "info": info, "data_start": data_start}
            order.append(name)

    sizes = [(n, entries[n]["info"]["data_offsets"][1] - entries[n]["info"]["data_offsets"][0]) for n in order]
    too_big = [n for n, size in sizes if size > limit]
    if too_big:
        sys.exit(f"tensor {too_big[0]} alone is above the layer limit, cannot reshard {directory}")

    shards = plan_shards(sizes, shard_size)
    staging = directory / ".reshard"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()

    weight_map, new_files = {}, []
    for i, names in enumerate(shards, start=1):
        filename = f"{prefix}-{i:05d}-of-{len(shards):05d}.safetensors"
        written = write_shard(staging / filename, names, entries, metadata)
        if written != (staging / filename).stat().st_size or written > limit:
            sys.exit(f"{filename}: unexpected size {written} after resharding")
        weight_map.update(dict.fromkeys(names, filename))
        new_files.append(filename)

    index_path = directory / f"{prefix}.safetensors.index.json"
    index_meta = json.loads(index_path.read_text()).get("metadata", {}) if index_path.exists() else {}
    index_meta.setdefault("total_size", sum(size for _, size in sizes))

    for path in files:
        path.unlink()
    for filename in new_files:
        (staging / filename).rename(directory / filename)
    staging.rmdir()
    index_path.write_text(json.dumps({"metadata": index_meta, "weight_map": weight_map}, indent=2) + "\n")

    print(f"resharded {', '.join(p.name for p in files)} into {len(new_files)} files ({len(order)} tensors)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--limit", type=int, default=10 * GB, help="largest file the registry accepts")
    parser.add_argument("--shard-size", type=int, default=5 * GB, help="target size of the new shards")
    args = parser.parse_args()
    if args.shard_size > args.limit:
        parser.error("--shard-size must not exceed --limit")

    groups = {}
    for path in sorted(args.model_dir.rglob("*.safetensors")):
        groups.setdefault(group_key(path), []).append(path)

    for (directory, prefix), files in groups.items():
        if any(p.stat().st_size > args.limit for p in files):
            reshard_group(directory, prefix, files, args.limit, args.shard_size)


if __name__ == "__main__":
    main()

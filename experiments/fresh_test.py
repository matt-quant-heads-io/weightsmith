"""Pack a fresh test set from unused documents from the pinned LM50 shard."""

import argparse
import json
from pathlib import Path

import numpy as np

from .prepare_lm50 import SHA, SIZES, digest, documents
from .tools_lm50 import load_tokenizer


def prepare(shard, packed, dest, previous=()):
    if digest(shard) != SHA:
        raise ValueError("source hash mismatch")
    manifest = json.loads((packed / "manifest.json").read_text())
    tok = load_tokenizer(packed, manifest)
    exclude = set()
    for k, split in manifest["splits"].items():
        ids = packed / (k + ".ids")
        if digest(ids) != split["documents_sha256"]:
            raise ValueError("invalid document manifest")
        exclude.update(ids.read_text().splitlines())
    prior_hashes = []
    for folder in previous:
        meta = json.loads((folder / "test.json").read_text())
        path = folder / "test.ids"
        if meta["source_manifest"] != digest(packed / "manifest.json") or digest(path) != meta["documents_sha256"]:
            raise ValueError("invalid earlier test manifest")
        exclude.update(path.read_text().splitlines())
        prior_hashes.append(meta["documents_sha256"])
    ids = []
    stream = np.empty(SIZES["test"], dtype="<u2")
    end = 0
    for split, key, text in documents(shard):
        if split != "test" or key.hex() in exclude:
            continue
        seq = tok.encode(text).ids + [manifest["eos"]]
        stop = min(len(stream), end + len(seq))
        stream[end:stop] = seq[: stop - end]
        end = stop
        ids.append(key.hex())
        if end == len(stream):
            break
    if end != len(stream) or len(set(ids)) != len(ids):
        raise ValueError("incomplete fresh test")
    dest.mkdir(parents=True, exist_ok=False)
    stream.tofile(dest / "test.bin")
    (dest / "test.ids").write_text("\n".join(ids) + "\n")
    meta = dict(
        tokens=end,
        documents=len(ids),
        sha256=digest(dest / "test.bin"),
        documents_sha256=digest(dest / "test.ids"),
        source_manifest=digest(packed / "manifest.json"),
    )
    if prior_hashes:
        meta["excluded_test_ids"] = prior_hashes
    (dest / "test.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=Path, default=Path("data/lm50/000_00000.parquet"))
    p.add_argument("--packed", type=Path, default=Path("data/lm50/packed"))
    p.add_argument("--dest", type=Path, default=Path("data/lm50/heldout2"))
    p.add_argument("--exclude", type=Path, action="append", default=[], help="Earlier test directory, repeatable")
    args = p.parse_args()
    prepare(args.shard, args.packed, args.dest, args.exclude)

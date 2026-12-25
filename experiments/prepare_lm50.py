"""Fit a training-only BPE tokenizer and pack four disjoint FineWeb-Edu streams."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from wsp.model import LM_50M

REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SHARD = "sample/10BT/000_00000.parquet"
SHA = "b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871"
SIZES = dict(train=131072000, feedback=262144, validation=1048576, test=2097152)
SPECIAL = ["<|bos|>", "<|eos|>"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def documents(source):
    """Keep the first occurrence of each URL and normalized document across all splits."""
    seen_docs, seen_urls, seen_edges = set(), set(), set()
    for batch in pq.ParquetFile(source).iter_batches(batch_size=2048, columns=["text", "url"]):
        for row in batch.to_pylist():
            text = row["text"].replace("\r\n", "\n").strip()
            if not text or any(token in text for token in SPECIAL):
                continue
            url = row["url"].split("#", 1)[0].rstrip("/")
            normalized = " ".join(text.split()).casefold()
            key = hashlib.sha256(normalized.encode()).digest()
            edges = hashlib.sha256((normalized[:256] + normalized[-256:]).encode()).digest()
            if key in seen_docs or url in seen_urls or edges in seen_edges:
                continue
            seen_docs.add(key)
            seen_urls.add(url)
            seen_edges.add(edges)
            bucket = int.from_bytes(key[:4], "big") % 100
            split = "test" if bucket < 3 else "validation" if bucket < 5 else "feedback" if bucket < 6 else "train"
            yield split, key, text


def fit_tokenizer(texts, vocab_size):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainer=trainers.BpeTrainer(
        vocab_size=vocab_size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=SPECIAL, show_progress=False))
    if tok.get_vocab_size() != vocab_size or [tok.token_to_id(s) for s in SPECIAL] != [0, 1]:
        raise ValueError("tokenizer did not reach the expected vocabulary or special IDs")
    return tok


def prepare(source: Path, output: Path):
    if digest(source) != SHA:
        raise ValueError(f"expected the pinned FineWeb-Edu shard {SHARD} at revision {REV}")
    output.mkdir(parents=True, exist_ok=False)
    docs = documents(source)
    prefix = list(itertools.islice(docs, 8192))
    training = [text for split, _, text in prefix if split == "train"]
    print(f"Fitting BPE on {len(training)} training documents", flush=True)
    tok = fit_tokenizer(training, LM_50M["vocab_size"])
    tok.save(str(output / "tokenizer.json"))
    packed = {k: np.empty(n, dtype="<u2") for k, n in SIZES.items()}
    lengths = dict.fromkeys(SIZES, 0)
    ids = {k: [] for k in SIZES}
    stream = itertools.chain(prefix, docs)
    while lengths != SIZES:
        rows = list(itertools.islice(stream, 512))
        if not rows:
            raise ValueError(f"insufficient input for token counts {lengths}")
        rows = [row for row in rows if lengths[row[0]] < SIZES[row[0]]]
        encodings = tok.encode_batch([text for _, _, text in rows], add_special_tokens=False)
        for (split, key, _), encoding in zip(rows, encodings):
            start = lengths[split]
            if start == SIZES[split]:
                continue
            values = encoding.ids + [1]
            end = min(start + len(values), SIZES[split])
            packed[split][start:end] = values[:end - start]
            lengths[split] = end
            ids[split].append(key.hex())
    manifest = dict(revision=REV, shard=SHARD, source_sha256=SHA, tokenizer_train_docs=len(training),
                    tokenizer_sha256=digest(output / "tokenizer.json"), vocab_size=tok.get_vocab_size(),
                    bos=0, eos=1, dtype="<u2", splits={})
    for split, values in packed.items():
        path = output / (split + ".bin")
        values.tofile(path)
        index = output / (split + ".ids")
        index.write_text("\n".join(ids[split]) + "\n")
        manifest["splits"][split] = dict(tokens=len(values), sha256=digest(path),
                                         documents=len(ids[split]), documents_sha256=digest(index))
        print(split, len(ids[split]), "documents,", len(values), "tokens", flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)

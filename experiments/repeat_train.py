"""Full-parameter LM50 runs for the Kimi-first experiment. No provider access or test labels."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .qa_train import (
    STEPS,
    batches,
    initial,
    loss,
    model_hash,
    multiplier,
    predict,
    save,
    sha,
)

# The pair number indexes an independent programmed model and seeds its AdamW controls.
PAIRS = tuple(range(77, 82))
ARMS = (
    "program",
    "matched",
    "scratch",
    "hybrid3",
    "restart3",
    "hybrid16",
    "restart16",
    "continuous3",
    "continuous16",
)
LR = 0.0003


def read(path):
    return json.loads(path.read_text())


def triple_batches(order, offset=0, steps=STEPS):
    return [[order[(3 * i + j) % len(order)] for j in range(3)] for i in range(offset, offset + steps)]


def schedule(order, arm):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if arm == "program":
        return []
    if arm == "matched":
        return triple_batches(order)
    tail = (
        batches(order, "scratch") if arm == "scratch" or arm.endswith("16") else triple_batches(order, STEPS)
    )
    return triple_batches(order) + tail if arm.startswith("continuous") else tail


def start_from(arm):
    if arm.startswith("hybrid"):
        return "program"
    if arm.startswith("restart"):
        return "matched"
    return None


def rate(i, n):
    if n == STEPS:
        return LR * multiplier(i)
    if i <= 20:
        return LR * (i / 20)
    return LR * (0.1 + 0.45 * (1 + math.cos(math.pi * (i - 20) / (n - 20))))


def unpack(data, seed, device):
    """Decompress a verified, sparse-in-value state dict without loading executable objects."""
    net = initial(seed, "cpu")
    with np.load(data / f"program-{seed}.npz", allow_pickle=False) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}, strict=True)
    expected = read(data / "sources.json")[str(seed)]["weights"]
    if model_hash(net) != expected:
        raise ValueError("program input changed")
    return net.to(device)


def reload_model(folder, name, weight_hash, device):
    path = folder / (name + ".pt")
    net = initial(0, "cpu")
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    if model_hash(net) != weight_hash:
        raise ValueError("wrong model")
    return net.to(device)


def fit(net, train, groups, device, report=None, *, lr_at=rate):
    amp = device == "cuda"
    opt = torch.optim.AdamW(net.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.01, fused=amp)
    net.train()
    log = []
    for i, items in enumerate(groups, 1):
        lr = lr_at(i, len(groups))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=amp):
            cost = loss(net, train, items, device)
        cost.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        log.append([i, lr, float(cost.detach()), float(norm)])
        if report and i % 50 == 0:
            report(i)
    return log


def train_pair(data, out, seed, device, *, arms=ARMS, make_batches=schedule, lr_at=rate):
    if seed not in PAIRS:
        raise ValueError("unexpected pair")
    folder = out / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "locked.json").exists():
        raise FileExistsError("already locked")
    train = read(data / "train.json")
    if len(train["gold"]) != 570 or sorted(train["order"]) != list(range(570)):
        raise ValueError("wrong training data")
    records = {}
    for name in arms:
        origin = start_from(name)
        if name == "program":
            net = unpack(data, seed, device)
        elif origin:
            net = reload_model(folder, origin, records[origin]["weights"], device)
        else:
            net = initial(seed, device)
        before = model_hash(net)
        groups = make_batches(train["order"], name)
        save(folder / "progress.json", dict(arm=name, step=0))

        def progress(i, name=name):
            save(folder / "progress.json", dict(arm=name, step=i))

        start = time.monotonic()
        log = fit(net, train, groups, device, progress, lr_at=lr_at) if groups else []
        seconds = time.monotonic() - start
        values = predict(net, train, device)
        key = model_hash(net)
        if groups and before == key:
            raise ValueError("weights did not change")
        torch.save(net.state_dict(), folder / (name + ".pt"))
        record = dict(
            arm=name,
            seed=seed,
            origin=origin,
            start=before,
            weights=key,
            updates=len(log),
            examples=sum(map(len, groups)),
            seconds=seconds,
            log=log,
            development=values,
        )
        save(folder / (name + ".json"), record)
        records[name] = record
        print(seed, name, len(groups), round(seconds, 2), flush=True)
        del net
    save(
        folder / "locked.json",
        dict(
            pair=seed,
            train=sha(data / "train.json"),
            sources=sha(data / "sources.json"),
            weights={k: v["weights"] for k, v in records.items()},
            version=torch.__version__,
            device=device,
        ),
    )


def test_pair(data, out, seed, device, *, arms=ARMS):
    folder = out / str(seed)
    lock = read(folder / "locked.json")
    packet = read(data / "test.json")
    if packet["locks"][str(seed)] != sha(folder / "locked.json") or set(packet["locks"]) != {
        str(i) for i in PAIRS
    }:
        raise ValueError("incomplete or changed locks")
    if set(lock["weights"]) != set(arms):
        raise ValueError("missing runs")
    results = {}
    for name, key in lock["weights"].items():
        save(folder / "progress.json", dict(arm=name, step="test"))
        net = reload_model(folder, name, key, device)
        results[name] = {k: predict(net, q, device) for k, q in packet["sets"].items()}
        del net
    save(
        folder / "predictions.json", dict(locks=packet["locks"], test=sha(data / "test.json"), scores=results)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["train", "test"])
    p.add_argument("--pair", type=int, required=True, choices=PAIRS)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    (train_pair if a.phase == "train" else test_pair)(a.data, a.out, a.pair, a.device)

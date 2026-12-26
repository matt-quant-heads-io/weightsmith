"""Ordinary full-model gradient baselines for the paired LM50 study. GPU runners need only PyTorch."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from baseline.train import ByteGPT
from wsp.model import LM_50M

YES, NO = 10180, 718
STEPS = 200
ARMS = {
    "scratch": (16, 3e-4, (74, 75, 76)),
    "matched": (3, 3e-4, (74, 75, 76)),
    "pretrained": (16, 5e-5, (0, 1, 2)),
}
SOURCE = (
    "b04eb6e664e6845911637f88ac4c7cdebc04ef7e28a23afe4e34761983cf5adf",
    "4cc761d9ab62201828ef9226d703227d340e1e9a83cd63018c9eebf4b69cc53b",
    "a54662694f6b63b51de8254b9339cb3d5684a19ff2bdc03c9dbd93f4014a6ced",
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, entry):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entry, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def prepare(out, sealed=False, root=None):
    """Tokenize on the trusted host. No test labels are needed at prediction time."""
    from .arc import Questions, records
    from .feedback_data import DEV, ROOT, commitment, heldout
    from .feedback_loop import schedule
    from .science_circuits import build
    from .score_feedback import verify

    _, tok = build()

    def pack(rows, training):
        q = Questions(tok, rows)
        result = dict(sequences=q.sequences, index=q.index)
        if training:
            result.update(gold=q.gold, order=schedule(rows))
        return result

    if sealed:
        source, expected = verify(root or ROOT)
        data = heldout()
        if commitment(data) != expected:
            raise ValueError("changed test split")
        result = dict(locks=source, sets={k: pack(rows, False) for k, rows in data.items()})
    else:
        result = pack(records(DEV, "validation"), True)
    out.parent.mkdir(exist_ok=True, parents=True)
    save(out, result)


def initial(seed, device, source=None):
    torch.manual_seed(seed)
    cfg = LM_50M
    net = ByteGPT(cfg["n_layer"], cfg["d_model"], cfg["n_head"], cfg["ctx"], cfg["vocab_size"])
    if source:
        if seed not in range(len(SOURCE)):
            raise ValueError("unexpected pretraining seed")
        key = sha(source)
        if key != SOURCE[seed]:
            # A local reproduction can differ across PyTorch versions and hardware.
            local = source.with_name("checkpoint.json")
            if not local.is_file() or json.loads(local.read_text()).get("sha256") != key:
                raise ValueError("pretraining checkpoint does not match its manifest")
        payload = torch.load(source, map_location="cpu", weights_only=True)
        if payload["seed"] != seed or payload["arm"] != "A" or payload["step"] != 4000:
            raise ValueError("wrong reference checkpoint")
        net.load_state_dict(payload["net"])
    with torch.no_grad():
        # With the same final marker on every choice, a zero head and zero
        # residual outputs give identical logits AND a vanishing ranking gradient.
        net.head.weight[[YES, NO]] = torch.randn(2, cfg["d_model"]) * 0.02
    return net.to(device)


def batches(order, arm):
    size = ARMS[arm][0]
    seq = list(order)
    rng = random.Random(31903)
    while len(seq) < STEPS * size:
        other = list(order)
        if arm != "matched":
            rng.shuffle(other)
        seq.extend(other)
    return [seq[i * size : (i + 1) * size] for i in range(STEPS)]


def forward(net, sequences, device):
    n = max(map(len, sequences))
    ids = torch.tensor([s + [0] * (n - len(s)) for s in sequences], device=device)
    ends = torch.tensor([len(s) - 1 for s in sequences], device=device)
    x = net.emb(ids)
    for block in net.blocks:
        x = block(x)
    x = x[torch.arange(len(ends), device=device), ends]
    logits = F.linear(F.rms_norm(x, (x.shape[1],)), net.head.weight[[YES, NO]]).float()
    return logits[:, 0] - logits[:, 1]


def loss(net, train, items, device):
    sequences = []
    idx = train["index"]
    readout = []
    for i in items:
        offset = len(sequences)
        sequences.extend(train["sequences"][idx[i] : idx[i + 1]])
        readout.append(list(range(offset, len(sequences))))
    values = forward(net, sequences, device)
    width = max(map(len, readout))
    indices = torch.tensor([r + [-1] * (width - len(r)) for r in readout], device=device)
    scores = values[indices].masked_fill(indices < 0, -torch.inf)
    target = torch.tensor([train["gold"][i] for i in items], device=device)
    return F.cross_entropy(scores, target)


def multiplier(step):
    if step <= 20:
        return step / 20
    return 0.1 + 0.45 * (1 + math.cos(math.pi * (step - 20) / (STEPS - 20)))


@torch.inference_mode()
def predict(net, data, device, batch=96):
    net.eval()
    seq = data["sequences"]
    positions = sorted(range(len(seq)), key=lambda i: len(seq[i]))
    y = torch.empty(len(seq), device=device)
    for i in range(0, len(seq), batch):
        ids = positions[i : i + batch]
        y[ids] = forward(net, [seq[j] for j in ids], device)
    if not y.isfinite().all():
        raise FloatingPointError("invalid logits")
    y = y.cpu().tolist()
    return [y[i:j] for i, j in zip(data["index"][:-1], data["index"][1:], strict=True)]


def model_hash(net):
    h = hashlib.sha256()
    for p in net.state_dict().values():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def train_arm(data, out, arm, seed, device, source=None, progress=None):
    if arm not in ARMS or seed not in ARMS[arm][2]:
        raise ValueError("invalid model")
    if (arm == "pretrained") != (source is not None):
        raise ValueError("missing or unexpected weight source")
    batch, peak, _ = ARMS[arm]
    schedule = batches(data["order"], arm)
    net = initial(seed, device, source)
    if sum(p.numel() for p in net.parameters()) != 50331648:
        raise ValueError("wrong model size")
    n = f"{arm}-{seed}"
    amp = device == "cuda"
    opt = torch.optim.AdamW(net.parameters(), lr=peak, betas=(0.9, 0.95), weight_decay=0.01, fused=amp)
    log = []
    tokens = 0
    start = time.monotonic()
    for step, items in enumerate(schedule, 1):
        tokens += sum(
            len(s) for i in items for s in data["sequences"][data["index"][i] : data["index"][i + 1]]
        )
        lr = peak * multiplier(step)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=amp):
            cost = loss(net, data, items, device)
        cost.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        log.append([step, lr, float(cost.detach()), float(norm)])
        if progress and step % 25 == 0:
            progress(n, step)
    elapsed = time.monotonic() - start
    values = predict(net, data, device)
    weights = model_hash(net)
    path = out / (n + ".pt")
    torch.save(dict(net=net.state_dict(), arm=arm, seed=seed, weights=weights, steps=STEPS), path)
    locked = dict(
        name=n,
        arm=arm,
        seed=seed,
        steps=STEPS,
        batch=batch,
        examples=batch * STEPS,
        tokens=tokens,
        source=sha(source) if source else None,
        weights=weights,
        checkpoint=sha(path),
        train_seconds=elapsed,
        columns=["step", "lr", "nats", "gradient_norm"],
        log=log,
    )
    save(out / (n + ".json"), locked)
    save(out / (n + ".dev.json"), values)
    return locked


def train(folder, out, pretrained, device, progress=None, *, scratch_only=False):
    out.mkdir(exist_ok=True, parents=True)
    if (out / "locked.json").exists():
        raise FileExistsError("already trained")
    data = json.loads((folder / "train.json").read_text())
    if len(data["gold"]) != 570 or sorted(data["order"]) != list(range(570)):
        raise ValueError("wrong data")
    locks = {}
    for arm, (_, _, seeds) in ARMS.items():
        if scratch_only and arm == "pretrained":
            continue
        for seed in seeds:
            source = pretrained / str(seed) / "A/latest.pt" if arm == "pretrained" else None
            record = train_arm(data, out, arm, seed, device, source, progress)
            locks[record["name"]] = record["weights"]
    save(
        out / "locked.json",
        dict(input=sha(folder / "train.json"), models=locks, version=torch.__version__, device=device),
    )


def test(folder, out, device, progress=None):
    locks = json.loads((out / "locked.json").read_text())
    data = json.loads((folder / "test.json").read_text())
    names = {f"{arm}-{seed}" for arm, (_, _, seeds) in ARMS.items() for seed in seeds}
    scratch = {k for k in names if not k.startswith("pretrained-")}
    if set(locks["models"]) not in (names, scratch) or set(data["locks"]) != {"control", "feedback"}:
        raise ValueError("incomplete study")
    for name, key in locks["models"].items():
        path = out / (name + ".pt")
        record = json.loads((out / (name + ".json")).read_text())
        if sha(path) != record["checkpoint"]:
            raise ValueError("changed checkpoint")
        net = initial(0, device)
        state = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(state["net"])
        if model_hash(net) != key:
            raise ValueError("wrong student")
        if progress:
            progress(name, 0)
        save(out / (name + ".test.json"), {s: predict(net, q, device) for s, q in data["sets"].items()})
    save(
        out / "tested.json", dict(models=locks["models"], locks=data["locks"], test=sha(folder / "test.json"))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["prepare", "seal", "train", "test"])
    p.add_argument("--data", type=Path, default=Path("lab/qa-trained"))
    p.add_argument("--out", type=Path, default=Path("lab/qa-trained"))
    p.add_argument("--programs", type=Path)
    p.add_argument(
        "--scratch-only",
        action="store_true",
        help="Train the two from-scratch controls without the earlier English checkpoints.",
    )
    p.add_argument("--pretrained", type=Path, default=Path("lab/persistence"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.phase == "prepare":
        prepare(a.data / "train.json")
    if a.phase == "seal":
        prepare(a.data / "test.json", True, a.programs)
    if a.phase == "train":
        train(a.data, a.out, a.pretrained, a.device, scratch_only=a.scratch_only)
    if a.phase == "test":
        test(a.data, a.out, a.device)

"""Tensor operations shared by replayable LM50 programs and HF trials."""

import math
from concurrent.futures import ThreadPoolExecutor

import torch


def add_factors(x, left, right, value=1.0):
    """Add a low-rank product in x @ W orientation without forming the full delta."""
    if not isinstance(left, list) or not left or not isinstance(left[0], list):
        raise ValueError("left must be a 2D factor")
    rank = len(left[0])
    if not 1 <= rank <= 64:
        raise ValueError("rank must be between 1 and 64")

    def factor(data, rows, cols):
        if (
            not isinstance(data, list)
            or len(data) != rows
            or any(
                not isinstance(row, list)
                or len(row) != cols
                or any(type(v) not in (int, float) for v in row)
                for row in data
            )
        ):
            raise ValueError(f"expected a numeric factor with shape [{rows},{cols}]")
        tensor = torch.tensor(data, device=x.device, dtype=x.dtype)
        if not torch.isfinite(tensor).all():
            raise ValueError("non-finite factor")
        return tensor

    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or abs(value) > torch.finfo(x.dtype).max
    ):
        raise ValueError("invalid low-rank scale")
    x.addmm_(
        factor(left, x.shape[0], rank), factor(right, rank, x.shape[1]), alpha=value
    )


def copy_region(dest, source, kind, source_kind):
    if not kind or kind != source_kind or dest.shape != source.shape:
        raise ValueError("select equally shaped regions of the same projection")
    # A transfer can overlap itself. Read the complete source first.
    dest.copy_(source.clone())


def parallel(candidates, workers, make_worker):
    """Keep at most one private model per worker and return results in input order."""
    workers = min(workers, len(candidates))

    @torch.no_grad()
    def run(start):
        evaluate = make_worker()
        return [
            (i, evaluate(candidates[i])) for i in range(start, len(candidates), workers)
        ]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outputs = [item for batch in pool.map(run, range(workers)) for item in batch]
    return [value for i, value in sorted(outputs, key=lambda pair: pair[0])]

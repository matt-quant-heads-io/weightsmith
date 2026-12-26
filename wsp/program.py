"""Compile tensor recipes in a disposable Linux process. Only fixed-shape float32 data crosses back."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

LANGUAGE = """Write Python with np (NumPy) already supplied. No imports, I/O, training, dynamic execution,
dunder names, classes, or access to the runner. Use numeric arrays, slicing, loops, helper functions,
range, enumerate, zip, len, min, max, sum, abs, int, float, list, tuple, round, sorted.
NumPy functions: zeros, ones, full, eye, arange, linspace, zeros_like, ones_like, array, asarray,
stack, vstack, hstack, concatenate, outer, diag, tile, repeat, roll, sqrt, sum, mean, sin, cos,
exp, log, abs, maximum, minimum, clip, where, argmax, argsort, sign, tanh, floor, ceil, dot.
Constants np.pi and np.float32. Methods .T .shape .copy() .reshape() .sum() .mean() .astype()
.flatten() .transpose() .append() .extend(). Use W['name'][...] to write in place. Matrices are
always x @ W. Only declared weights are returned. No file access or library loading."""
MAX_BYTES = 384 * 1024**2


def construct(source, tensors, *, timeout=15):
    """Isolated, deterministic-by-convention array program. Never execute in the caller."""
    if not isinstance(source, str) or not 0 < len(source.encode()) <= 32768:
        raise ValueError("program must be 1 to 32768 bytes")
    arrays = {k: np.asarray(x, dtype="<f4", order="C") for k, x in tensors.items()}
    total = sum(x.nbytes for x in arrays.values())
    if not arrays or total > MAX_BYTES or any(not isinstance(k, str) for k in arrays):
        raise ValueError("invalid tensor set or size")
    header = json.dumps([source, [[k, list(x.shape)] for k, x in arrays.items()]]).encode()
    runner = Path(__file__).with_name("_numeric.py").resolve()
    with (
        tempfile.TemporaryDirectory() as root,
        tempfile.TemporaryFile(dir=root) as inp,
        tempfile.TemporaryFile(dir=root) as out,
        tempfile.TemporaryFile(dir=root) as err,
    ):
        inp.write(header + b"\n")
        for x in arrays.values():
            inp.write(memoryview(x).cast("B"))
        inp.seek(0)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", str(runner)],
                stdin=inp,
                stdout=out,
                stderr=err,
                cwd=root,
                env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                timeout=timeout,
                close_fds=True,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise ValueError("numeric program timed out") from None
        if proc.returncode or out.tell() != total:
            err.seek(0)
            detail = err.read(800).decode(errors="replace")
            raise ValueError(f"numeric program rejected ({proc.returncode}) {detail}")
        out.seek(0)
        result = {}
        for k, x in arrays.items():
            y = np.fromfile(out, "<f4", count=x.size).reshape(x.shape)
            if not np.isfinite(y).all():
                raise ValueError(f"nonfinite result in {k}")
            result[k] = y
        return result

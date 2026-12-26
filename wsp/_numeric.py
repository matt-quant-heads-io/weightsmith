"""Private numeric child. Linux with libseccomp required. No fallback to unrestricted execution."""

import ast
import ctypes
import errno
import json
import resource
import sys

import numpy as np


def confine():
    # All imports, runtime setup and input reads finish before any generated source runs.
    lib = ctypes.CDLL("libseccomp.so.2")
    ptr, uint, cint = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int
    lib.seccomp_init.argtypes = [uint]
    lib.seccomp_init.restype = ptr
    lib.seccomp_rule_add.argtypes = [ptr, uint, cint, uint]
    lib.seccomp_load.argtypes = [ptr]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    ctx = lib.seccomp_init(0x00050000 | errno.EPERM)
    if not ctx:
        raise RuntimeError("cannot create seccomp policy")
    for name in [
        "write",
        "close",
        "exit",
        "exit_group",
        "brk",
        "munmap",
        "mmap",
        "mremap",
        "mprotect",
        "madvise",
        "futex",
        "clock_gettime",
        "rt_sigreturn",
        "rt_sigaction",
        "rt_sigprocmask",
        "sigaltstack",
        "getpid",
        "gettid",
        "sched_yield",
    ]:
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number < 0 or lib.seccomp_rule_add(ctx, 0x7FFF0000, number, 0) != 0:
            raise RuntimeError("cannot create syscall rule")
    for key, limit in (
        (resource.RLIMIT_AS, 3 * 1024**3),
        (resource.RLIMIT_CPU, 10),
        (resource.RLIMIT_FSIZE, 385 * 1024**2),
        (resource.RLIMIT_CORE, 0),
    ):
        resource.setrlimit(key, (limit, limit))
    if lib.seccomp_load(ctx) != 0:
        raise RuntimeError("cannot install seccomp policy")


SAFE = {
    f.__name__: f
    for f in (range, enumerate, zip, len, min, max, sum, abs, int, float, list, tuple, round, sorted)
}
ATTR = set(
    [
        "zeros",
        "ones",
        "full",
        "eye",
        "arange",
        "linspace",
        "zeros_like",
        "ones_like",
        "array",
        "asarray",
        "stack",
        "vstack",
        "hstack",
        "concatenate",
        "outer",
        "diag",
        "tile",
        "repeat",
        "roll",
        "sqrt",
        "sum",
        "mean",
        "sin",
        "cos",
        "exp",
        "log",
        "abs",
        "maximum",
        "minimum",
        "clip",
        "where",
        "argmax",
        "argsort",
        "sign",
        "tanh",
        "floor",
        "ceil",
        "dot",
        "pi",
        "float32",
        "T",
        "shape",
        "copy",
        "reshape",
        "astype",
        "flatten",
        "transpose",
        "append",
        "extend",
    ]
)


def main():
    source, shapes = json.loads(sys.stdin.buffer.readline())
    weights = {}
    for name, shape in shapes:
        weights[name] = (
            np.frombuffer(sys.stdin.buffer.read(int(np.prod(shape)) * 4), dtype="<f4").reshape(shape).copy()
        )
    np.seterr(over="raise", divide="raise", invalid="raise")
    # Prime NumPy's lazily resolved reduction methods before closing the import boundary.
    np.zeros(1).sum()
    np.zeros(1).mean()
    confine()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(
            node,
            (
                ast.Import,
                ast.ImportFrom,
                ast.ClassDef,
                ast.Global,
                ast.Nonlocal,
                ast.With,
                ast.AsyncWith,
                ast.AsyncFunctionDef,
                ast.Try,
                ast.TryStar,
            ),
        ):
            raise ValueError(f"{type(node).__name__} is unavailable")
        if isinstance(node, ast.Attribute) and node.attr not in ATTR:
            raise ValueError(f"attribute {node.attr} unavailable")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("private names unavailable")
    scope = {"__builtins__": SAFE, "np": np, "W": weights}
    exec(compile(tree, "<recipe>", "exec"), scope)
    if list(weights) != [name for name, _ in shapes] or scope["W"] is not weights:
        raise ValueError("use only declared tensor names")
    for name, shape in shapes:
        value = np.asarray(weights[name], dtype="<f4", order="C")
        if list(value.shape) != shape:
            raise ValueError(f"wrong shape for {name}, expected {shape}")
        sys.stdout.buffer.write(memoryview(value).cast("B"))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        print(f"{type(exc).__name__} at line {tb.tb_lineno}: {str(exc)[:340]}", file=sys.stderr)
        sys.exit(1)

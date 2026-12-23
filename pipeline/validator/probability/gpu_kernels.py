"""Optional CUDA GPU backend for KBonus modified TRICERATOPS V3 likelihoods."""

import collections
import contextlib
import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("gpu_triceratops.cu")
NVCC_FLAGS = (
    "-O2",
    "-fmad=false",
    "-prec-div=true",
    "-prec-sqrt=true",
    "-ftz=false",
    "-std=c++17",
    "--shared",
    "-Xcompiler",
    "-fPIC",
)
# Minimum batch size where GPU outperforms multi-core CPU after H2D/D2H transfer.
GPU_MIN_ROWS_CHEAP = 4096
GPU_MIN_ROWS_COSTS = 2048
GPU_MIN_ROWS_SECONDARY = 4096
# The kernels hold one time series in shared memory.
MAX_POINTS = 512
_LIBRARY = None
_TRIED = False
# Rows each dispatcher sent to the GPU and rows it left to the CPU, so a run can show it used the GPU.
TALLY = collections.Counter()


def _f64p():
    return np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")


def _u8p():
    return np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")


def _detect_arch():
    override = os.environ.get("KBONUS_CUDA_ARCH")
    if override:
        return override
    smi = shutil.which("nvidia-smi")
    if not smi:
        return "native"
    r = subprocess.run(
        [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
        capture_output=True,
        check=False,
    )
    if r.returncode == 0 and r.stdout.strip():
        cap = r.stdout.strip().splitlines()[0].strip().replace(".", "")
        if cap.isdigit():
            return f"sm_{cap}"
    return "native"


def library(cache=None):
    """Compile and load gpu_triceratops.cu if nvcc and a CUDA GPU are available."""
    global _LIBRARY, _TRIED
    if _TRIED:
        return _LIBRARY
    _TRIED = True
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return None
    arch = _detect_arch()
    flags = (*NVCC_FLAGS, f"-arch={arch}")
    key = hashlib.sha256(SOURCE.read_bytes() + " ".join(flags).encode()).hexdigest()
    default = Path(__file__).resolve().parents[2] / "runtime" / "cache"
    root = Path(cache or os.environ.get("KBONUS_KERNEL_CACHE", default))
    path = root / "compiled-kernels" / f"triceratops-gpu-{key[:20]}.so"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        r = subprocess.run([nvcc, *flags, "-o", str(tmp), str(SOURCE)], check=False)
        if r.returncode != 0:
            tmp.unlink(missing_ok=True)
            return None
        os.replace(tmp, path)
    lib = ctypes.CDLL(str(path))
    i64, i32, f64 = ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    f64p, u8p = _f64p(), _u8p()
    lib.triceratops_gpu_available.restype = i32
    lib.triceratops_gpu_available.argtypes = []
    if lib.triceratops_gpu_available() <= 0:
        return None
    lib.triceratops_gpu_cheap_bounds.restype = i32
    lib.triceratops_gpu_cheap_bounds.argtypes = [
        i64, i32, i32, f64, f64, i32, *([f64p] * 15),
    ]  # fmt: skip
    lib.triceratops_gpu_finite_rows.restype = i32
    lib.triceratops_gpu_finite_rows.argtypes = [
        i64, i32, f64, i32, *([f64p] * 11), u8p,
    ]  # fmt: skip
    lib.triceratops_gpu_secondary_depth.restype = i32
    lib.triceratops_gpu_secondary_depth.argtypes = [
        i64, i32, *([f64p] * 12),
    ]  # fmt: skip
    lib.triceratops_gpu_costs.restype = i32
    lib.triceratops_gpu_costs.argtypes = [
        i64, i32, i32, i32, f64, f64, f64, i32, *([f64p] * 15),
    ]  # fmt: skip
    _LIBRARY = lib
    return lib


def available():
    return library() is not None


def _c64(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def cheap_bounds_gpu(
    k,
    p,
    a,
    inc,
    ecc,
    w,
    u1,
    u2,
    eb,
    dilute,
    binary,
    time,
    centre,
    precision,
    residual,
    exptime,
    nsamples,
):
    lib = library()
    if lib is None or k.size < GPU_MIN_ROWS_CHEAP:
        return None
    k, p, a, inc, ecc, w, u1, u2, eb, dilute = (
        _c64(x) for x in (k, p, a, inc, ecc, w, u1, u2, eb, dilute)
    )
    time, centre, precision = _c64(time), _c64(centre), _c64(precision)
    cheap = np.empty(k.size, dtype=np.float64)
    guess = np.empty(k.size, dtype=np.float64)
    ok = lib.triceratops_gpu_cheap_bounds(
        k.size,
        time.size,
        int(bool(binary)),
        float(residual),
        float(exptime),
        int(nsamples),
        time,
        centre,
        precision,
        k,
        p,
        a,
        inc,
        ecc,
        w,
        u1,
        u2,
        eb,
        dilute,
        cheap,
        guess,
    )
    return (cheap, guess) if ok else None


def finite_rows_gpu(k, p, a, inc, ecc, w, u1, u2, eb, dilute, time, exptime, nsamples):
    lib = library()
    if lib is None or k.size < GPU_MIN_ROWS_CHEAP:
        return None
    k, p, a, inc, ecc, w, u1, u2, eb, dilute = (
        _c64(x) for x in (k, p, a, inc, ecc, w, u1, u2, eb, dilute)
    )
    time = _c64(time)
    out = np.empty(k.size, dtype=np.uint8)
    ok = lib.triceratops_gpu_finite_rows(
        k.size,
        time.size,
        float(exptime),
        int(nsamples),
        time,
        k,
        p,
        a,
        inc,
        ecc,
        w,
        u1,
        u2,
        eb,
        dilute,
        out,
    )
    return out.astype(np.bool_) if ok else None


def secondary_depth_gpu(sec_time, ks, p, a, inc, ecc, ws, u1, u2, eb_sec, dilute):
    lib = library()
    if lib is None or ks.size < GPU_MIN_ROWS_SECONDARY:
        return None
    sec_time = _c64(sec_time)
    ks, p, a, inc, ecc, ws, u1, u2, eb_sec, dilute = (
        _c64(x) for x in (ks, p, a, inc, ecc, ws, u1, u2, eb_sec, dilute)
    )
    out = np.empty(ks.size, dtype=np.float64)
    ok = lib.triceratops_gpu_secondary_depth(
        ks.size,
        sec_time.size,
        sec_time,
        ks,
        p,
        a,
        inc,
        ecc,
        ws,
        u1,
        u2,
        eb_sec,
        dilute,
        out,
    )
    return out if ok else None


def costs_gpu(
    k,
    p,
    a,
    inc,
    ecc,
    w,
    u1,
    u2,
    eb,
    dilute,
    binary,
    joint,
    time,
    flux,
    sigma2,
    centre,
    precision,
    residual,
    exptime,
    nsamples,
):
    lib = library()
    if lib is None or k.size < GPU_MIN_ROWS_COSTS:
        return None
    k, p, a, inc, ecc, w, u1, u2, eb, dilute = (
        _c64(x) for x in (k, p, a, inc, ecc, w, u1, u2, eb, dilute)
    )
    time = _c64(time)
    empty = np.zeros(time.size, dtype=np.float64)
    flux = empty if joint else _c64(flux)
    centre = _c64(centre) if joint else empty
    precision = _c64(precision) if joint else empty
    out = np.empty(k.size, dtype=np.float64)
    ok = lib.triceratops_gpu_costs(
        k.size,
        time.size,
        int(bool(binary)),
        int(bool(joint)),
        float(sigma2),
        float(residual),
        float(exptime),
        int(nsamples),
        time,
        flux,
        centre,
        precision,
        k,
        p,
        a,
        inc,
        ecc,
        w,
        u1,
        u2,
        eb,
        dilute,
        out,
    )
    return out if ok else None


def _cheap(original, kernels, min_rows, r, rows, time, cost):
    if rows.size >= min_rows and time.size <= MAX_POINTS:
        res = cheap_bounds_gpu(
            *kernels.columns(r, rows), r["binary"], time, cost[2], cost[3], float(cost[4]),
            float(r["exptime"]), int(r["nsamples"]),
        )  # fmt: skip
        if res is not None:
            TALLY["cheap_bounds gpu"] += rows.size
            return res
    TALLY["cheap_bounds cpu"] += rows.size
    return original(r, rows, time, cost)


def _finite(original, kernels, min_rows, r, rows, time):
    if rows.size >= min_rows and time.size <= MAX_POINTS:
        res = finite_rows_gpu(
            *kernels.columns(r, rows), time, float(r["exptime"]), int(r["nsamples"])
        )
        if res is not None:
            TALLY["finite_rows gpu"] += rows.size
            return res
    TALLY["finite_rows cpu"] += rows.size
    return original(r, rows, time)


def _costs(original, kernels, min_rows, r, rows, time, cost, points=None):
    t_use = np.ascontiguousarray(time[points]) if points is not None else time
    if rows.size >= min_rows and t_use.size <= MAX_POINTS:
        flux, sigma2, centre, precision, residual, joint = cost
        if points is not None and flux.size:
            flux = flux[points]
        if points is not None and joint:
            centre, precision = centre[points], precision[points]
        res = costs_gpu(
            *kernels.columns(r, rows), r["binary"], joint, t_use, flux, float(sigma2), centre,
            precision, float(residual), float(r["exptime"]), int(r["nsamples"]),
        )  # fmt: skip
        if res is not None:
            TALLY["costs gpu"] += rows.size
            return res
    TALLY["costs cpu"] += rows.size
    return original(r, rows, time, cost, points=points)


@contextlib.contextmanager
def gpu_accelerated(
    min_rows_cheap=GPU_MIN_ROWS_CHEAP, min_rows_costs=GPU_MIN_ROWS_COSTS
):
    """Opt-in: large KBonus TRICERATOPS batches on CUDA FP64, in kernels and in joint's bindings.

    Not bit-identical to the CPU kernels (CUDA's log and acos, its own transit model) and not
    checked against them on a GPU: no pipeline stage or calibrated run uses it.
    """
    if not available():
        yield
        return
    from validator.probability import joint, kernels

    gpu = {
        "cheap_bounds": (_cheap, min_rows_cheap),
        "finite_rows": (_finite, min_rows_cheap),
        "costs": (_costs, min_rows_costs),
    }
    saved = [
        (module, name, getattr(module, name))
        for module in (kernels, joint)
        for name in gpu
    ]
    patched = {
        name: functools.partial(dispatch, getattr(kernels, name), kernels, min_rows)
        for name, (dispatch, min_rows) in gpu.items()
    }
    for module, name, _ in saved:
        setattr(module, name, patched[name])
    try:
        yield
    finally:
        for module, name, value in saved:
            setattr(module, name, value)

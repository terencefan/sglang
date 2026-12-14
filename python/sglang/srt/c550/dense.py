"""Optional fixed-shape expansion inside the cp8-v1 BF16 dense path."""

import ctypes
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _load(path):
    run = ctypes.CDLL(path).expand_p1_r2
    run.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    run.restype = ctypes.c_int
    return run


def select(a, b, sa, sb, group=32):
    """Parent checks FP8/FP32 types, BF16 output and square blocks."""
    if a.ndim != 2 or b.ndim != 2:
        return None
    m, k = a.shape
    n, bk = b.shape
    if (
        m not in (16, 64, 256, 1024, 4096)
        or bk != k
        or (n, k, group)
        not in ((25600, 6144, 32), (25600, 6144, 128), (6144, 25600, 128))
        or sa.shape != (m, k // group)
        or sb.shape != (n // group, k // group)
        or not all(
            x.device == a.device and x.is_contiguous() and x.data_ptr() % 4 == 0
            for x in (a, b, sa, sb)
        )
    ):
        return None
    path = os.environ.get(
        "ELASTIC_PREFILL_DENSE_SO", str(Path(os.environ.get("ELASTIC_C550_SO_DIR", "/data-tefa/serving/muxi-elastic/c550-kernels")) / "dense.so")
    )
    try:
        return _load(path)
    except (OSError, AttributeError):
        return None


def expand(run, src, scales, dst, mode, stream):
    rc = run(
        src.data_ptr(),
        scales.data_ptr(),
        dst.data_ptr(),
        *src.shape,
        src.shape[1] // scales.shape[1],
        mode,
        stream,
    )
    if rc in (2, 209):
        return False
    if rc:
        raise RuntimeError(f"expand_p1_r2 failed with status {rc}")
    return True

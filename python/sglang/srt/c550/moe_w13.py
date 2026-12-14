"""Opt-in direct top-6 W13 with UE8M0 scales in physical [384,160,576] order."""

import ctypes
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _load(path):
    # A distinct symbol prevents passing byte scales to the BF16 vendor ABI.
    run = ctypes.CDLL(path).run_w13_ue8m0
    run.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
    run.restype = ctypes.c_int
    return run


def eligible(a, b, sb, out, tiles, torch):
    """Additional guards after vendor dtype, CUDA and contiguity checks."""
    rows = a.shape[0]
    if (
        rows not in (1024, 2048, 4096, 8192)
        or a.shape[1] != 5120
        or b.shape != (384, 576, 2560)
        or out.shape != (rows * 6, 576)
        or sb.shape != (384, 576, 160)
        or sb.stride() != (92160, 1, 576)
        or not isinstance(tiles, tuple)
        or len(tiles) != 3
    ):
        return False
    ids, owners, count = tiles
    return (
        all(x.device == a.device for x in (b, sb, out, *tiles))
        and all(x.dtype == torch.int32 and x.is_contiguous() for x in tiles)
        and rows * 6 <= ids.numel() <= rows * 6 + 384 * 128
        and owners.numel() * 128 >= ids.numel()
        and count.numel() == 1
        and all(x.data_ptr() % 16 == 0 for x in (a, b, sb, out, ids))
    )


def try_run(a, b, sb, out, tiles, torch, stream):
    if not eligible(a, b, sb, out, tiles, torch):
        return False
    path = os.environ.get(
        "ELASTIC_PREFILL_W13_SO", str(Path(os.environ.get("ELASTIC_C550_SO_DIR", "/data-tefa/serving/muxi-elastic/c550-kernels")) / "p0_w13.so")
    )
    try:
        run = _load(path)
    except (OSError, AttributeError):
        return False
    ids, owners, count = tiles
    # Neither zero points nor gate weights are read by this specialization.
    # Supply aligned device addresses to the shared frontend.
    rc = run(
        a.data_ptr(),
        b.data_ptr(),
        out.data_ptr(),
        sb.data_ptr(),
        b.data_ptr(),
        b.data_ptr(),
        ids.data_ptr(),
        owners.data_ptr(),
        count.data_ptr(),
        a.shape[0],
        576,
        5120,
        384,
        ids.numel(),
        6,
        0,
        stream,
    )
    if rc == 209:
        return False
    if rc:
        raise RuntimeError(f"run_w13_ue8m0 failed with status {rc}")
    return True

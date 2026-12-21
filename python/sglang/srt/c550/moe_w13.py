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


_LIB_FP4 = None
_LIB_DQ = None
_SP_SCRATCH = {}
_ZP_SCRATCH = {}
_OFFS_128 = {}
_GATE_DUMMY = {}
_ROUTE_CACHE = {}
_ARCH_DISABLED = False


def _load_vendor_libs():
    global _LIB_FP4, _LIB_DQ
    if _LIB_FP4 is None:
        so_dir = Path(
            os.environ.get(
                "ELASTIC_C550_SO_DIR", "/data-tefa/serving/muxi-elastic/c550-kernels"
            )
        )
        fp4_so = os.environ.get(
            "ELASTIC_PREFILL_VENDOR_FP4_SO", str(so_dir / "vendor_fp4.so")
        )
        dq_so = os.environ.get(
            "ELASTIC_PREFILL_BF16_DEQUANT_SO", str(so_dir / "native_bf16_dequant.so")
        )
        if not Path(fp4_so).exists() or not Path(dq_so).exists():
            return None, None
        try:
            lib_fp4 = ctypes.CDLL(fp4_so)
            lib_fp4.run.argtypes = (
                [ctypes.c_void_p] * 9 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
            )
            lib_dq = ctypes.CDLL(dq_so)
            lib_dq.ue8m0_to_bf16_3d.argtypes = (
                [ctypes.c_void_p] * 2
                + [ctypes.c_int] * 3
                + [ctypes.c_int64] * 3
                + [ctypes.c_void_p]
            )
            lib_dq.zero_tail_rows_bf16.argtypes = (
                [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
            )
        except (OSError, AttributeError):
            return None, None
        _LIB_FP4 = lib_fp4
        _LIB_DQ = lib_dq
    return _LIB_FP4, _LIB_DQ


def vendor_fp4_available() -> bool:
    if _ARCH_DISABLED or os.environ.get("ELASTIC_PREFILL_MOE_VENDOR_FP4") != "1":
        return False
    lib_fp4, _ = _load_vendor_libs()
    return lib_fp4 is not None


def _get_buf(store, dev, numel, dtype, torch, zero=False):
    buf = store.get(dev)
    if buf is None or buf.numel() < numel:
        buf = (
            torch.zeros(numel, device=dev, dtype=dtype)
            if zero
            else torch.empty(numel, device=dev, dtype=dtype)
        )
        store[dev] = buf
    return buf[:numel]


def pack_direct_gather(hidden, ids, experts):
    import torch

    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        ids, 128, experts
    )
    inverse = torch.arange(ids.numel(), device=ids.device, dtype=torch.int32).reshape_as(
        ids
    )
    if (
        os.environ.get("ELASTIC_PREFILL_CP8_OPT") == "1"
        or os.environ.get("P20_SINGLE_CP8") == "1"
    ):
        inverse._direct6 = True
    return hidden, inverse, (sorted_token_ids, expert_ids, num_tokens_post_padded)


def maybe_vendor_fp4_compact_gemm(a, b, sb, out, tiles) -> bool:
    global _ARCH_DISABLED
    if _ARCH_DISABLED:
        return False
    import torch

    input_rows, k = a.shape
    logical = out.shape[0]
    e_cnt, n, packed_k = b.shape
    is_direct = isinstance(tiles, tuple)
    if (
        logical <= 512
        or (not is_direct and tiles.shape[0] == 0)
        or a.dtype is not torch.bfloat16
        or out.dtype is not torch.bfloat16
        or b.dtype not in (torch.uint8, torch.int8)
        or sb.dtype is not torch.uint8
        or packed_k * 2 != k
        or (n & 31) != 0
        or (k & 31) != 0
        or not a.is_cuda
        or not b.is_cuda
        or not b.is_contiguous()
        or not out.is_contiguous()
    ):
        return False

    lib_fp4, lib_dq = _load_vendor_libs()
    if lib_fp4 is None or lib_dq is None:
        return False

    if not a.is_contiguous():
        a = a.contiguous()

    dev = a.device
    stream = torch.cuda.current_stream(dev).cuda_stream

    if is_direct:
        token_ids, expert_ids, count = tiles
        em = token_ids.numel()
        topk = logical // input_rows
        if topk * input_rows != logical:
            return False
    else:
        num_blocks = tiles.shape[0]
        em = num_blocks * 128
        topk = 1
        offs = _OFFS_128.get(dev)
        if offs is None:
            offs = torch.arange(128, device=dev, dtype=torch.int32)
            _OFFS_128[dev] = offs

        if not tiles.is_contiguous():
            tiles = tiles.contiguous()
        rkey = (dev, tiles.data_ptr(), num_blocks, logical)
        cached_route = _ROUTE_CACHE.get(dev)
        if cached_route is not None and cached_route[0] == rkey:
            _, token_ids, expert_ids, count = cached_route
        else:
            rows = tiles[:, 1:2] + offs[None, :]
            token_ids = (
                torch.where(rows < tiles[:, 2:3], rows, logical)
                .reshape(-1)
                .contiguous()
            )
            expert_ids = tiles[:, 0].contiguous()
            count = torch.tensor([em], device=dev, dtype=torch.int32)
            _ROUTE_CACHE[dev] = (rkey, token_ids, expert_ids, count)

    if (
        is_direct
        and (n, k) == (576, 5120)
        and os.environ.get("ELASTIC_PREFILL_MOE_W13") == "1"
    ):
        if try_run(a, b, sb, out, tiles, torch, stream):
            return True

    g = k >> 5
    sp_numel = e_cnt * n * g
    sp = _get_buf(_SP_SCRATCH, dev, sp_numel, torch.bfloat16, torch, zero=False)
    rc = lib_dq.ue8m0_to_bf16_3d(
        sb.data_ptr(),
        sp.data_ptr(),
        e_cnt,
        n,
        g,
        sb.stride(0),
        sb.stride(1),
        sb.stride(2),
        stream,
    )
    if rc == 209:
        _ARCH_DISABLED = True
        return False
    if rc != 0:
        raise RuntimeError(f"ue8m0_to_bf16_3d failed: {rc}")

    zp = _get_buf(_ZP_SCRATCH, dev, sp_numel // 2, torch.uint8, torch, zero=True)
    gate = _GATE_DUMMY.get(dev)
    if gate is None:
        gate = torch.ones(1, device=dev, dtype=torch.float32)
        _GATE_DUMMY[dev] = gate

    if not is_direct:
        tail_end_ptr = tiles.data_ptr() + ((tiles.shape[0] - 1) * 3 + 2) * 4
        rc = lib_dq.zero_tail_rows_bf16(
            out.data_ptr(), tail_end_ptr, logical, n, stream
        )
        if rc == 209:
            _ARCH_DISABLED = True
            return False
        if rc != 0:
            raise RuntimeError(f"zero_tail_rows_bf16 failed: {rc}")

    rc = lib_fp4.run(
        a.data_ptr(),
        b.data_ptr(),
        out.data_ptr(),
        sp.data_ptr(),
        zp.data_ptr(),
        gate.data_ptr(),
        token_ids.data_ptr(),
        expert_ids.data_ptr(),
        count.data_ptr(),
        input_rows,
        n,
        k,
        e_cnt,
        em,
        topk,
        0,
        stream,
    )
    if rc == 209:
        _ARCH_DISABLED = True
        return False
    if rc != 0:
        raise RuntimeError(f"vendor_fp4.run failed: {rc}")
    return True

"""Prefill-only Flash-style fused Triton v41_indexer scoring kernel (BR=16, BN=64, L2-swizzled).

Eliminates 3D [rows, heads, lc] HBM materialization (~103 GB/layer at 128K -> ~2 GB/layer),
achieving 3.9x-4.3x speedup on 64K-128K Indexer scoring with zero extra VRAM.
"""
import ctypes
import os
from pathlib import Path

_KERNEL = None
_NATIVE_LIB = None


def _load_native_lib():
    global _NATIVE_LIB
    if _NATIVE_LIB is None:
        so_path = os.environ.get(
            'ELASTIC_PREFILL_NATIVE_INDEXER_SO',
            str(Path(os.environ.get("ELASTIC_C550_SO_DIR", "/data-tefa/serving/muxi-elastic/c550-kernels")) / "native_indexer_fused.so"),
        )
        if Path(so_path).exists():
            lib = ctypes.CDLL(so_path)
            lib.run_native_indexer_h32_d128.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            _NATIVE_LIB = lib
        else:
            _NATIVE_LIB = False
    return _NATIVE_LIB or None


def _get_kernel():
    global _KERNEL
    if _KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _fused_idx_v3_kernel(
            Q, K, W, Out,
            R, LC,
            sq0, sq1, sq2,
            sk0, sk1,
            sw0, sw1,
            so0, so1,
            H: tl.constexpr,
            D: tl.constexpr,
            BR: tl.constexpr,
            BN: tl.constexpr,
            GROUP_M: tl.constexpr,
        ):
            pid = tl.program_id(0)
            num_pid_m = tl.cdiv(R, BR)
            num_pid_n = tl.cdiv(LC, BN)
            num_pid_in_group = GROUP_M * num_pid_n
            group_id = pid // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (pid % group_size_m)
            pid_n = (pid % num_pid_in_group) // group_size_m

            r0 = pid_m * BR
            c0 = pid_n * BN
            cols = c0 + tl.arange(0, BN)
            hs = tl.arange(0, H)
            ds = tl.arange(0, D)
            c_mask = cols < LC

            k = tl.load(K + cols[None, :] * sk0 + ds[:, None] * sk1, mask=c_mask[None, :], other=0.0)
            for r_off in range(BR):
                row = r0 + r_off
                if row < R:
                    q_r = tl.load(Q + row * sq0 + hs[:, None] * sq1 + ds[None, :] * sq2)
                    w_r = tl.load(W + row * sw0 + hs * sw1).to(tl.float32)
                    logits = tl.dot(q_r, k)
                    scores = tl.sum(tl.maximum(logits, 0.0) * w_r[:, None], axis=0)
                    tl.store(Out + row * so0 + cols * so1, scores, mask=c_mask)

        _KERNEL = _fused_idx_v3_kernel
    return _KERNEL


def fused_indexer_scores(q, k, w, lens=None):
    import torch
    import triton

    R, H, D = q.shape
    LC = k.shape[0]
    out = torch.empty((R, LC), device=q.device, dtype=torch.float32)

    # Fast native MACA C++ path for H=32, D=128 (1.94x faster than Triton, fuses causal mask in-kernel!)
    if H == 32 and D == 128 and w.dtype in (torch.bfloat16, torch.float32):
        lib = _load_native_lib()
        if lib is not None:
            qc = q if q.is_contiguous() else q.contiguous()
            kc = k if k.is_contiguous() else k.contiguous()
            wc = w if w.is_contiguous() else w.contiguous()
            lc_t = None if lens is None else lens.to(torch.int32).contiguous()
            stream = torch.cuda.current_stream(q.device).cuda_stream
            rc = lib.run_native_indexer_h32_d128(
                qc.data_ptr(), kc.data_ptr(), wc.data_ptr(), out.data_ptr(),
                0 if lc_t is None else lc_t.data_ptr(),
                R, LC, 1 if wc.dtype == torch.bfloat16 else 0,
                0 if lc_t is None else 1, stream,
            )
            if rc != 0:
                raise RuntimeError(f'run_native_indexer_h32_d128 failed: {rc}')
            return out

    br, bn, group_m = 16, 64, 8
    grid = (triton.cdiv(R, br) * triton.cdiv(LC, bn),)
    _get_kernel()[grid](
        q, k, w, out, R, LC,
        *q.stride(), *k.stride(), *w.stride(), *out.stride(),
        H=H, D=D, BR=br, BN=bn, GROUP_M=group_m,
        num_warps=4, num_stages=2,
    )
    if lens is not None:
        j = torch.arange(LC, device=q.device)
        out = out.masked_fill(j[None, :] >= lens[:, None], -torch.inf)
    return out

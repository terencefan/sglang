"""Prefill BF16 expansion with optional fixed-shape block32 and block128 kernels.

The cache assumes immutable inference weights and scales. Four expanded
25600 x 6144 matrices occupy at most 1200 MiB, plus reusable scratch.
"""
import ctypes
import os
from pathlib import Path

HOOK_MARKER = '    M, N, K, C = prepare_block_fp8_matmul_inputs(A, B, As, Bs, block_size, output_dtype)'
HOOK_SNIPPET = (
    '    _allow_ceil = os.environ.get("ELASTIC_PREFILL_FP8_BF16_CEIL") == "1"\n'
    '    if _allow_ceil or (os.environ.get("PD_ROLE") == "prefill" and os.environ.get("ELASTIC_PREFILL_DENSE") == "1"):\n'
    '        import prefill_fp8_bf16_ceil as _bf16_ceil\n'
    '        _fast_out = _bf16_ceil.maybe_bf16_ceil_matmul(\n'
    '            A, B, As, Bs, block_size, output_dtype, allow_ceil=_allow_ceil)\n'
    '        if _fast_out is not None:\n'
    '            return _fast_out\n'
)

_LIB = None
_ARCH_DISABLED = False
_A_SCRATCH = {}
_B_SCRATCH = {}
_B_CACHE = {}
_B_CACHE_MAX = 4


def _load_lib():
    global _LIB
    if _LIB is None:
        so_path = os.environ.get(
            'ELASTIC_PREFILL_BF16_DEQUANT_SO',
            str(Path(os.environ.get("ELASTIC_C550_SO_DIR", "/data-tefa/serving/muxi-elastic/c550-kernels")) / "native_bf16_dequant.so"),
        )
        try:
            lib = ctypes.CDLL(so_path)
            lib.dequant_fp8_k32_bf16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            lib.dequant_b_fp8_32x32_bf16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        except (OSError, AttributeError):
            return None
        _LIB = lib
    return _LIB


def _get_scratch(store, dev, numel, torch):
    buf = store.get(dev)
    if buf is None or buf.numel() < numel:
        buf = torch.empty(numel, device=dev, dtype=torch.bfloat16)
        store[dev] = buf
    return buf[:numel]


def maybe_bf16_ceil_matmul(A, B, As, Bs, block_size, output_dtype, *, allow_ceil=True):
    global _ARCH_DISABLED
    if _ARCH_DISABLED:
        return None
    import torch

    if (
        output_dtype is not torch.bfloat16
        or len(block_size) != 2
        or block_size[0] not in (32, 128)
        or block_size[1] != block_size[0]
        or A.dtype is not torch.float8_e4m3fn
        or B.dtype is not torch.float8_e4m3fn
        or As.dtype is not torch.float32
        or Bs.dtype is not torch.float32
        or not A.is_cuda
        or not B.is_cuda
        or not B.is_contiguous()
    ):
        return None

    group = block_size[0]
    if A.ndim < 2 or B.ndim != 2 or not A.shape[-1]:
        return None
    K = A.shape[-1]
    M = A.numel() // K
    N, BK = B.shape
    if (
        BK != K or not M or K % group or N % group
        or As.device != A.device or Bs.device != A.device or B.device != A.device
        or As.numel() != M * (K // group) or Bs.shape != (N // group, K // group)
    ):
        return None

    fallback = allow_ceil and group == 32 and M >= 64
    dense = None
    if os.environ.get('ELASTIC_PREFILL_DENSE') == '1' and A.is_contiguous() and As.is_contiguous():
        try:
            from sglang.srt.c550 import dense as prefill_dense
        except ImportError:
            pass
        else:
            if As.shape == A.shape[:-1] + (K // group,):
                dense = prefill_dense.select(A.view(M, K), B, As.view(M, -1), Bs, group)
    if not dense and not fallback:
        return None
    A2 = A.reshape(M, K).contiguous()
    As2 = As.reshape(M, K // group)
    stream = torch.cuda.current_stream(A.device).cuda_stream
    dev = A.device

    try:
        a_bf16 = _get_scratch(_A_SCRATCH, dev, M * K, torch).view(M, K)
        if dense and prefill_dense.expand(dense, A2, As2, a_bf16, 0, stream):
            rc = 0
        else:
            if not fallback:
                return None
            lib = _load_lib()
            if lib is None:
                return None
            rc = lib.dequant_fp8_k32_bf16(
                A2.data_ptr(), As2.data_ptr(), a_bf16.data_ptr(),
                M, K, As2.stride(0), As2.stride(1), stream,
            )
    except torch.cuda.OutOfMemoryError:
        _A_SCRATCH.pop(dev, None)
        _B_SCRATCH.pop(dev, None)
        torch.cuda.empty_cache()
        return None
    if rc != 0:
        if rc == 209:
            _ARCH_DISABLED = True
            return None
        if rc == 2:
            _A_SCRATCH.pop(dev, None)
            _B_SCRATCH.pop(dev, None)
            torch.cuda.empty_cache()
            return None
        raise RuntimeError(f'dequant_fp8_k32_bf16 failed: {rc}')

    # The fixed-shape transpose always emits contiguous [K, N].
    use_nn = dense is not None or (N >= 5120 and (N >= 25600 or K <= 512))
    cache_large = dense is not None or (N >= 20000 and K >= 4096)

    if cache_large:
        key = (dev, B.data_ptr(), Bs.data_ptr(), N, K, group, use_nn)
        b_mat = _B_CACHE.get(key)
        if b_mat is None:
            try:
                buf = torch.empty(N * K, device=dev, dtype=torch.bfloat16)
            except torch.cuda.OutOfMemoryError:
                return None
            if dense and prefill_dense.expand(dense, B, Bs, buf, 2, stream):
                rc = 0
            else:
                if not fallback:
                    return None
                lib = _load_lib()
                if lib is None:
                    return None
                rc = lib.dequant_b_fp8_32x32_bf16(
                    B.data_ptr(), Bs.data_ptr(), buf.data_ptr(),
                    N, K, Bs.stride(0), Bs.stride(1), 1 if use_nn else 0, stream,
                )
            if rc != 0:
                if rc == 2:
                    _A_SCRATCH.pop(dev, None)
                    _B_SCRATCH.pop(dev, None)
                    torch.cuda.empty_cache()
                    return None
                raise RuntimeError(f'dequant_b_fp8_32x32_bf16 failed: {rc}')
            b_mat = buf.view(K, N) if use_nn else buf.view(N, K).t()
            if len(_B_CACHE) < _B_CACHE_MAX:
                _B_CACHE[key] = b_mat
    else:
        b_buf = _get_scratch(_B_SCRATCH, dev, N * K, torch)
        # Non-cached shapes always used the legacy A conversion above.
        rc = lib.dequant_b_fp8_32x32_bf16(
            B.data_ptr(), Bs.data_ptr(), b_buf.data_ptr(),
            N, K, Bs.stride(0), Bs.stride(1), 1 if use_nn else 0, stream,
        )
        if rc != 0:
            raise RuntimeError(f'dequant_b_fp8_32x32_bf16 failed: {rc}')
        b_mat = b_buf.view(K, N) if use_nn else b_buf.view(N, K).t()

    out = torch.empty(A.shape[:-1] + (N,), device=dev, dtype=torch.bfloat16)
    torch.mm(a_bf16, b_mat, out=out.view(M, N))
    return out

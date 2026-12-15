"""Opt-in C550 SiTU. Resolve native support during eager graph warmup."""

import ctypes
import logging
import os
import subprocess
from pathlib import Path

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_backends = {}


def enabled():
    return (
        os.getenv("ELASTIC_MOE_FUSED_SITU", os.getenv("ELASTIC_PREFILL_MOE_FUSED_SITU"))
        == "1"
    )


def eager_situ(x, beta, limit):
    gate, up = x.float().chunk(2, dim=-1)
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    return (gate * (limit * torch.tanh(up / limit))).to(torch.bfloat16)


if triton is not None:

    @triton.jit
    def _tanh(x):
        # Bounded exponent avoids overflow, including on MACA without libdevice.
        e = tl.exp(-2.0 * tl.abs(x))
        return tl.where(x < 0, e - 1.0, 1.0 - e) / (1.0 + e)

    @triton.jit
    def _situ_kernel(X, Y, count, beta, limit, H: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        offset = i + (i // H) * H
        gate = tl.load(X + offset, i < count, 0.0).to(tl.float32)
        up = tl.load(X + offset + H, i < count, 0.0).to(tl.float32)
        value = beta * _tanh(gate / beta) * (1.0 / (1.0 + tl.exp(-gate)))
        tl.store(Y + i, value * (limit * _tanh(up / limit)), i < count)


def triton_situ(x, beta, limit):
    m, width = x.shape
    h = width // 2
    out = x.new_empty((m, h))
    _situ_kernel[(triton.cdiv(m * h, 256),)](x, out, m * h, beta, limit, h, 256)
    return out


def _load_native():
    root = os.getenv(
        "ELASTIC_C550_SO_DIR", "/data-tefa/serving/muxi-elastic/c550-kernels"
    )
    path = os.getenv(
        "ELASTIC_PREFILL_BF16_DEQUANT_SO", str(Path(root) / "native_bf16_dequant.so")
    )
    try:
        probe = "/opt/maca/bin/__metaxgpu_arch"
        if Path(probe).exists():
            arch = subprocess.check_output([probe], text=True, timeout=3).split()
            if not arch or arch[0] not in ("xcore1002", "xcore1004"):
                return None
        fn = ctypes.CDLL(path).fused_situ_bf16
    except (OSError, AttributeError, subprocess.SubprocessError):
        return None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    return fn


def _fallback(x, beta, limit, key):
    if _backends[key] is triton_situ:
        try:
            return triton_situ(x, beta, limit)
        except triton.compiler.CompilationError:
            # An unsupported compiler target can fail before launch. Do not
            # swallow runtime/launch errors or try to repair an invalid graph.
            if torch.cuda.is_current_stream_capturing():
                raise
            logging.getLogger(__name__).warning(
                "SiTU Triton compilation failed, using eager activation", exc_info=True
            )
            _backends[key] = eager_situ
    return eager_situ(x, beta, limit)


def fused_situ(x, beta, limit):
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or not x.is_contiguous()
        or not x.numel()
        or x.shape[1] % 2
    ):
        return eager_situ(x, beta, limit)

    # No dlopen, subprocess or fallback compilation on a cold capture.
    key = (x.device, x.shape[1])
    if key not in _backends:
        if torch.cuda.is_current_stream_capturing():
            return eager_situ(x, beta, limit)
        _backends[key] = _load_native() or (triton_situ if triton else eager_situ)
    fn = _backends[key]
    if fn is eager_situ or fn is triton_situ:
        return _fallback(x, beta, limit, key)

    m, width = x.shape
    out = x.new_empty((m, width // 2))
    rc = fn(
        x.data_ptr(),
        out.data_ptr(),
        m,
        width // 2,
        float(beta),
        float(limit),
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if rc in (98, 209):
        _backends[key] = (
            eager_situ
            if torch.cuda.is_current_stream_capturing() or not triton
            else triton_situ
        )
        return _fallback(x, beta, limit, key)
    if rc:
        raise RuntimeError(f"fused_situ_bf16 failed: {rc}")
    return out


def situ(x, beta, limit):
    return (fused_situ if enabled() else eager_situ)(x, beta, limit)

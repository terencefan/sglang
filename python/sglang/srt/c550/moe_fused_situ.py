"""Prefill-only fused MACA C++ SiTU activation for FP4/BF16 MoE (replaces 10 unfused FP32 eager kernels)."""
import ctypes
import os
from pathlib import Path

_LIB = None
_ARCH_CHECKED = False
_ARCH_DISABLED = False


def _ensure_arch_ok():
    global _ARCH_CHECKED, _ARCH_DISABLED
    if not _ARCH_CHECKED:
        _ARCH_CHECKED = True
        bin_path = Path('/opt/maca/bin/__metaxgpu_arch')
        if bin_path.exists():
            import subprocess
            try:
                arch = subprocess.check_output([str(bin_path)], text=True, timeout=3).split()[0]
                if arch not in ('xcore1002', 'xcore1004'):
                    _ARCH_DISABLED = True
            except Exception:
                pass
    return not _ARCH_DISABLED


def _load_lib():
    global _LIB
    if _LIB is None:
        so_path = os.environ.get(
            'ELASTIC_PREFILL_BF16_DEQUANT_SO',
            str(Path(os.environ.get("ELASTIC_C550_SO_DIR", "/data-tefa/serving/muxi-elastic/c550-kernels")) / "native_bf16_dequant.so"),
        )
        lib = ctypes.CDLL(so_path)
        lib.fused_situ_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p,
        ]
        _LIB = lib
    return _LIB


def fused_situ(gateup_output, beta, limit):
    global _ARCH_DISABLED
    import torch
    if not _ensure_arch_ok():
        gate, up = gateup_output.float().chunk(2, dim=-1)
        gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
        return (gate * (limit * torch.tanh(up / limit))).to(torch.bfloat16)
    m, two_h = gateup_output.shape
    h = two_h // 2
    out = torch.empty((m, h), device=gateup_output.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream(gateup_output.device).cuda_stream
    rc = _load_lib().fused_situ_bf16(
        gateup_output.data_ptr(), out.data_ptr(),
        m, h, float(beta), float(limit), stream,
    )
    if rc == 209:
        _ARCH_DISABLED = True
        gate, up = gateup_output.float().chunk(2, dim=-1)
        gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
        return (gate * (limit * torch.tanh(up / limit))).to(torch.bfloat16)
    if rc != 0:
        raise RuntimeError(f'fused_situ_bf16 failed: {rc}')
    return out

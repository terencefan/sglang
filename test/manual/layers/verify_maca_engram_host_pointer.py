"""Real MACA mapped-host GPU read, required before the Engram compatibility patch."""

import argparse
import ctypes
import importlib.util
import json
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def read_host(addr, out, N: tl.constexpr):
    i = tl.arange(0, N)
    p = tl.cast(addr, tl.pointer_type(tl.int32))
    x = tl.load(p + i)
    tl.store(out + i, x)


parser = argparse.ArgumentParser()
parser.add_argument(
    "--helper-file",
    type=Path,
    default=Path(__file__).resolve().parents[3]
    / "python/sglang/srt/layers/engram_host_memory.py",
)
args = parser.parse_args()
spec = importlib.util.spec_from_file_location("engram_host_memory", args.helper_file)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
x = torch.arange(128, dtype=torch.int32)
runtime = ctypes.CDLL("libmcruntime.so")
reg = runtime.mcHostRegister
reg.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
reg.restype = ctypes.c_int
get = runtime.mcHostGetDevicePointer
get.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
get.restype = ctypes.c_int
unreg = runtime.mcHostUnregister
unreg.argtypes = [ctypes.c_void_p]
unreg.restype = ctypes.c_int
assert reg(x.data_ptr(), x.numel() * x.element_size(), 0) == 0
try:
    ptr = ctypes.c_void_p(helper.maca_registered_device_ptr(x.data_ptr()))
    out = torch.empty_like(x, device="cuda")
    read_host[(1,)](ptr.value, out, 128)
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), x)
    print(
        json.dumps(
            {
                "passed": True,
                "elements_checked": 128,
                "runtime": "libmcruntime.so",
                "function": "mcHostGetDevicePointer",
                "host_pointer": x.data_ptr(),
                "device_pointer": ptr.value,
            }
        )
    )
finally:
    assert unreg(x.data_ptr()) == 0

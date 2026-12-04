"""MACA registered-host addressing for Engram, independent of CUDA bindings."""

import ctypes
import functools


@functools.cache
def _maca_runtime() -> ctypes.CDLL:
    # MACA exports mc*, rather than CUDA driver/runtime symbol names.
    lib = ctypes.CDLL("libmcruntime.so")
    lib.mcHostGetDevicePointer.restype = ctypes.c_int
    lib.mcHostGetDevicePointer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    return lib


def maca_registered_device_ptr(host_ptr: int) -> int:
    """Resolve an already registered host allocation without assuming host UVA."""
    device_ptr = ctypes.c_void_p()
    err = _maca_runtime().mcHostGetDevicePointer(ctypes.byref(device_ptr), host_ptr, 0)
    if err != 0 or not device_ptr.value:
        raise RuntimeError(f"mcHostGetDevicePointer failed: {err}")
    return device_ptr.value

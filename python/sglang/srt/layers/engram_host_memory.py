"""MACA registered-host addressing for Engram, independent of CUDA bindings."""

import ctypes
import functools
import os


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


def open_shared_host_fd(name: str, nbytes: int) -> int:
    """Create one shared backing, optionally on an operator-mounted tmpfs.

    O_TMPFILE keeps the mapping unnamed while /proc/<owner>/fd/<fd> remains
    available to the TP peers. A configured directory failing is fatal;
    silently falling back to memfd could lose the required huge-page backing.
    """
    directory = os.environ.get("SGLANG_ENGRAM_HOST_SHARED_DIRECTORY")
    fd = (
        os.open(directory, os.O_TMPFILE | os.O_RDWR, 0o600)
        if directory
        else os.memfd_create(name, 0)
    )
    try:
        os.ftruncate(fd, nbytes)
    except BaseException:
        os.close(fd)
        raise
    return fd

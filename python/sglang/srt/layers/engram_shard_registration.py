"""Register only TP-owned views of a physically shared MACA host table."""

import ctypes
import mmap


def merged_regions(spans, page_size=mmap.PAGESIZE):
    regions = []
    for address, length in sorted(spans):
        if address <= 0 or length <= 0:
            raise ValueError("Expected nonempty host spans")
        start = address // page_size * page_size
        end = (address + length + page_size - 1) // page_size * page_size
        if regions and start <= regions[-1][1]:
            regions[-1] = (regions[-1][0], max(end, regions[-1][1]))
        else:
            regions.append((start, end))
    return regions


def register_views(tensors):
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("Only contiguous CPU table views can be registered")
    spans = [
        (tensor.data_ptr(), tensor.numel() * tensor.element_size())
        for tensor in tensors
    ]
    regions = merged_regions(spans)
    lib = ctypes.CDLL("libmcruntime.so")
    lib.mcHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    lib.mcHostUnregister.argtypes = [ctypes.c_void_p]
    lib.mcHostGetDevicePointer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    lib.mcHostRegister.restype = ctypes.c_int
    lib.mcHostUnregister.restype = ctypes.c_int
    lib.mcHostGetDevicePointer.restype = ctypes.c_int
    mapped = []
    try:
        for start, end in regions:
            code = lib.mcHostRegister(start, end - start, 0)
            if code:
                raise RuntimeError(
                    f"MACA shard register failed: code={code}, bytes={end - start}"
                )
            mapped.append((start, end, None))
            pointer = ctypes.c_void_p()
            code = lib.mcHostGetDevicePointer(ctypes.byref(pointer), start, 0)
            if code or not pointer.value:
                raise RuntimeError(f"MACA shard pointer failed: code={code}")
            mapped[-1] = (start, end, pointer.value)
        pointers = []
        for address, length in spans:
            for start, end, device in mapped:
                if start <= address and address + length <= end:
                    pointers.append(device + address - start)
                    break
            else:
                raise RuntimeError("Registered span does not cover tensor")
        return tuple(pointers), mapped
    except BaseException:
        for start, _, _ in reversed(mapped):
            lib.mcHostUnregister(start)
        raise

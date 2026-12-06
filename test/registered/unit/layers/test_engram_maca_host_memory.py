"""CPU checks of MACA pointer translation and its ctypes ABI."""

import ast
import ctypes
import functools
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Keep this small ABI regression runnable without importing GPU-only modules.
SOURCE = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/srt/layers/engram_host_memory.py"
)
spec = importlib.util.spec_from_file_location("engram_host_memory", SOURCE)
host_memory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host_memory)


class TestMacaHostMemory(unittest.TestCase):
    def setUp(self):
        host_memory._maca_runtime.cache_clear()

    def tearDown(self):
        host_memory._maca_runtime.cache_clear()

    def runtime(self, pointer, error=0):
        lib = Mock()

        def translate(out, host, flags):
            self.assertEqual(host, 4096)
            self.assertEqual(flags, 0)
            ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = pointer
            return error

        lib.mcHostGetDevicePointer = Mock(side_effect=translate)
        return lib

    def test_uses_translated_address_and_maca_abi(self):
        lib = self.runtime(8192)
        with patch.object(host_memory.ctypes, "CDLL", return_value=lib) as load:
            self.assertEqual(host_memory.maca_registered_device_ptr(4096), 8192)
            self.assertEqual(host_memory.maca_registered_device_ptr(4096), 8192)
            load.assert_called_once_with("libmcruntime.so")
        self.assertEqual(lib.mcHostGetDevicePointer.restype, ctypes.c_int)
        self.assertEqual(
            lib.mcHostGetDevicePointer.argtypes,
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint],
        )

    def test_rejects_runtime_error_and_null_device_address(self):
        for pointer, error in [(8192, 1), (None, 0)]:
            with self.subTest(pointer=pointer, error=error):
                host_memory._maca_runtime.cache_clear()
                with (
                    patch.object(
                        host_memory.ctypes,
                        "CDLL",
                        return_value=self.runtime(pointer, error),
                    ),
                    self.assertRaisesRegex(
                        RuntimeError, "mcHostGetDevicePointer failed"
                    ),
                ):
                    host_memory.maca_registered_device_ptr(4096)

    def test_does_not_hide_missing_runtime(self):
        with (
            patch.object(
                host_memory.ctypes, "CDLL", side_effect=OSError("missing MACA")
            ),
            self.assertRaisesRegex(OSError, "missing MACA"),
        ):
            host_memory.maca_registered_device_ptr(4096)


class TestEngramHostPointerDispatch(unittest.TestCase):
    def load(self, maca=False, hip=False):
        source = SOURCE.with_name("engram.py")
        tree = ast.parse(source.read_text())
        functions = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name in {"_registered_device_ptr", "_sorted_host_reads"}
        ]
        namespace = {
            "_is_maca": maca,
            "_is_hip": hip,
            "ctypes": ctypes,
            "functools": functools,
            "maca_registered_device_ptr": Mock(return_value=8192),
        }
        # Execute only selected functions parsed from the repository source.
        exec(  # noqa: S102
            compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"),
            namespace,
        )
        return namespace

    def test_cuda_preserves_uva_address(self):
        namespace = self.load()
        self.assertEqual(namespace["_registered_device_ptr"](4096), 4096)
        namespace["maca_registered_device_ptr"].assert_not_called()

    def test_maca_dispatches_to_runtime_translation(self):
        namespace = self.load(maca=True)
        self.assertEqual(namespace["_registered_device_ptr"](4096), 8192)
        namespace["maca_registered_device_ptr"].assert_called_once_with(4096)
        self.assertFalse(namespace["_sorted_host_reads"](0))

    def test_hip_retains_its_runtime_translation(self):
        namespace = self.load(hip=True)
        runtime = Mock()

        def translate(out, host, flags):
            ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = 12288
            return 0

        runtime.hipHostGetDevicePointer.side_effect = translate
        namespace["_hip_runtime"] = Mock(return_value=runtime)
        self.assertEqual(namespace["_registered_device_ptr"](4096), 12288)
        namespace["maca_registered_device_ptr"].assert_not_called()


class TestSharedHostBacking(unittest.TestCase):
    def test_backing_is_shared_through_proc_fd(self):
        for directory in (None, tempfile.gettempdir()):
            with (
                self.subTest(directory=directory),
                patch.dict(os.environ, {}, clear=True),
            ):
                if directory:
                    os.environ["SGLANG_ENGRAM_HOST_SHARED_DIRECTORY"] = directory
                fd = host_memory.open_shared_host_fd("engram-test", 4096)
                try:
                    peer = os.open(f"/proc/{os.getpid()}/fd/{fd}", os.O_RDWR)
                    try:
                        os.pwrite(fd, b"shared", 0)
                        self.assertEqual(os.pread(peer, 6, 0), b"shared")
                        self.assertEqual(os.fstat(peer).st_size, 4096)
                    finally:
                        os.close(peer)
                finally:
                    os.close(fd)

    def test_memfd_fallback_when_python_does_not_expose_it(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(host_memory.os, "memfd_create", None),
        ):
            fd = host_memory.open_shared_host_fd("engram-fallback", 8192)
            try:
                self.assertEqual(os.fstat(fd).st_size, 8192)
                os.pwrite(fd, b"fallback", 0)
                self.assertEqual(os.pread(fd, 8, 0), b"fallback")
            finally:
                os.close(fd)

    def test_configured_missing_directory_does_not_fall_back(self):
        with (
            patch.dict(
                os.environ,
                {"SGLANG_ENGRAM_HOST_SHARED_DIRECTORY": "/missing/engram-backing"},
            ),
            self.assertRaises(FileNotFoundError),
        ):
            host_memory.open_shared_host_fd("engram-test", 4096)


if __name__ == "__main__":
    unittest.main()

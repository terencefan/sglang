"""CPU ABI checks for aligned, merged and correctly offset host registrations."""

import ctypes
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SOURCE = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/srt/layers/engram_shard_registration.py"
)
spec = importlib.util.spec_from_file_location("engram_shard_registration", SOURCE)
registration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(registration)
merged_regions = registration.merged_regions
register_views = registration.register_views


class Tensor:
    def __init__(self, address, length, contiguous=True):
        self.address, self.length, self.contiguous = address, length, contiguous

    def data_ptr(self):
        return self.address

    def numel(self):
        return self.length

    def element_size(self):
        return 1

    def is_contiguous(self):
        return self.contiguous


class RegistrationTest(unittest.TestCase):
    def runtime(self):
        lib = Mock()
        lib.mcHostRegister.return_value = 0

        def translate(output, address, flags):
            ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p))[0] = address + 0x100000
            return 0

        lib.mcHostGetDevicePointer.side_effect = translate
        return lib

    def test_page_alignment_and_overlaps_merge(self):
        self.assertEqual(
            merged_regions([(4099, 10), (8191, 10)], 4096), [(4096, 12288)]
        )
        self.assertEqual(
            merged_regions([(4096, 1), (16384, 1)], 4096),
            [(4096, 8192), (16384, 20480)],
        )

    def test_device_offsets_are_preserved_without_double_registration(self):
        lib = self.runtime()
        with patch.object(registration.ctypes, "CDLL", return_value=lib):
            pointers, regions = register_views([Tensor(4099, 10), Tensor(4105, 100)])
        self.assertEqual(pointers, (4099 + 0x100000, 4105 + 0x100000))
        self.assertEqual(regions, [(4096, 8192, 4096 + 0x100000)])
        lib.mcHostRegister.assert_called_once_with(4096, 4096, 0)

    def test_failure_unregisters_only_successful_regions(self):
        lib = self.runtime()
        lib.mcHostRegister.side_effect = [0, 2]
        with (
            patch.object(registration.ctypes, "CDLL", return_value=lib),
            self.assertRaisesRegex(RuntimeError, "shard register failed"),
        ):
            register_views([Tensor(4096, 1), Tensor(16384, 1)])
        lib.mcHostUnregister.assert_called_once_with(4096)

    def test_noncontiguous_views_are_rejected_before_runtime_load(self):
        with (
            patch.object(registration.ctypes, "CDLL") as load,
            self.assertRaises(ValueError),
        ):
            register_views([Tensor(4096, 10, contiguous=False)])
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()

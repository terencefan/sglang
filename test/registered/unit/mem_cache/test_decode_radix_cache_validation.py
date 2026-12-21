"""Decode-side radix cache admits DeepSeek-V4 only on the unified KV layout.

Unified layouts are admitted. Native MACA paged pools require an explicit opt-in.

    python -m pytest test/registered/unit/mem_cache/test_decode_radix_cache_validation.py -v
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache.kv_cache_builder import validate_decode_radix_cache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_DSV4 = SimpleNamespace(is_compressed_kv_arch=True, is_hybrid_swa_compress=False)


def _validate(token_to_kv_pool):
    validate_decode_radix_cache(
        model_config=_DSV4,
        token_to_kv_pool=token_to_kv_pool,
        is_hybrid_swa=True,
        enable_hierarchical_cache=False,
    )


class TestValidateDecodeRadixCacheDSV4(CustomTestCase):
    def test_unified_kv_bf16_is_admitted(self):
        _validate(SimpleNamespace(_unified_kv=True, _unified_kv_fp8=False))

    def test_unified_kv_fp8_is_admitted(self):
        _validate(SimpleNamespace(_unified_kv=True, _unified_kv_fp8=True))

    def test_paged_layout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unified KV layout"):
            _validate(SimpleNamespace(_unified_kv=False, _unified_kv_fp8=False))


class TestMacaNativeDecodeRadixOptIn(CustomTestCase):
    def validate_native(self, *, maca=True, enabled=True, correct_pool=True, l2=False):
        class NativePool:
            _unified_kv = False

        module = "sglang.srt.mem_cache.kv_cache_builder"
        with (
            patch.dict(
                os.environ, {"SGLANG_METAX_DSV4_DECODE_RADIX": "1" if enabled else "0"}
            ),
            patch(
                module + ".torch.__version__", "2.10+metax" if maca else "2.10+cu130"
            ),
            patch(module + ".DeepSeekV4TokenToKVPool", NativePool),
        ):
            validate_decode_radix_cache(
                model_config=_DSV4,
                token_to_kv_pool=NativePool()
                if correct_pool
                else SimpleNamespace(_unified_kv=False),
                is_hybrid_swa=True,
                enable_hierarchical_cache=l2,
            )

    def test_explicit_maca_native_pool_is_admitted(self):
        self.validate_native()

    def test_opt_in_does_not_admit_other_paths(self):
        for fields in ({"maca": False}, {"enabled": False}, {"correct_pool": False}):
            with (
                self.subTest(fields=fields),
                self.assertRaisesRegex(ValueError, "unified KV layout"),
            ):
                self.validate_native(**fields)

    def test_opt_in_preserves_l2_restriction(self):
        with self.assertRaisesRegex(ValueError, "hierarchical-cache"):
            self.validate_native(l2=True)


if __name__ == "__main__":
    unittest.main()

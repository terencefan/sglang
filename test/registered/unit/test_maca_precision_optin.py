"""Explicit opt-in and default-wrapper dispatch without importing GPU libraries."""

import __future__

import ast
import os
import sys
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[3] / "python/sglang"


def function(relative, name, namespace):
    tree = ast.parse((ROOT / relative).read_text())
    node = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    )
    node.decorator_list = []
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(  # noqa: S102 -- execute only an AST node from the checked-out source
        compile(
            module,
            str(relative),
            "exec",
            flags=__future__.annotations.compiler_flag,
            dont_inherit=True,
        ),
        namespace,
    )
    return namespace[name]


class OptinTest(unittest.TestCase):
    def enabled(self, version):
        return function(
            "srt/layers/maca_precision.py",
            "selected_expert_fp32_enabled",
            {"torch": SimpleNamespace(__version__=version), "os": os},
        )()

    def test_default_and_non_maca_stay_disabled(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(self.enabled("2.10+metax"))
        with patch.dict(
            os.environ,
            {
                "SGLANG_METAX_SELECTED_EXPERT_FP32": "1",
                "SGLANG_METAX_MCCL_COMBINE": "1",
            },
            clear=True,
        ):
            self.assertFalse(self.enabled("2.10+cu128"))

    def test_maca_requires_matching_collective_path(self):
        with (
            patch.dict(
                os.environ, {"SGLANG_METAX_SELECTED_EXPERT_FP32": "1"}, clear=True
            ),
            self.assertRaisesRegex(ValueError, "MCCL_COMBINE"),
        ):
            self.enabled("2.10+metax")
        with patch.dict(
            os.environ,
            {
                "SGLANG_METAX_SELECTED_EXPERT_FP32": "1",
                "SGLANG_METAX_MCCL_COMBINE": "1",
            },
            clear=True,
        ):
            self.assertTrue(self.enabled("2.10+metax"))

    def test_prefix_requires_maca_selected_collective_and_fixed_order(self):
        def prefix(version):
            return function(
                "srt/layers/maca_precision.py",
                "selected_expert_prefix_enabled",
                {
                    "os": os,
                    "selected_expert_fp32_enabled": lambda: self.enabled(version),
                },
            )()

        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(prefix("2.10+metax"))
        flags = {
            "SGLANG_METAX_SELECTED_EXPERT_FP32": "1",
            "SGLANG_METAX_MCCL_COMBINE": "1",
            "SGLANG_METAX_SELECTED_EXPERT_PREFIX_CROP": "1",
            "SGLANG_METAX_SELECTED_FIXED_ORDER_MM": "1",
        }
        with patch.dict(os.environ, flags, clear=True):
            self.assertTrue(prefix("2.10+metax"))
            self.assertFalse(prefix("2.10+cu128"))
        with (
            patch.dict(
                os.environ,
                {**flags, "SGLANG_METAX_SELECTED_FIXED_ORDER_MM": "0"},
                clear=True,
            ),
            self.assertRaisesRegex(ValueError, "fixed-order"),
        ):
            prefix("2.10+metax")

    def test_prefix_wrapper_preserves_explicit_owned_metadata(self):
        calls = []
        module = types.ModuleType("sglang.kernels.ops.gemm.maca_selected_expert_prefix")
        module.grouped_gemm = lambda *a, **k: calls.append((a, k))
        ns = {
            "selected_expert_fp32_enabled": lambda: True,
            "selected_expert_prefix_enabled": lambda: True,
            "torch": SimpleNamespace(uint8="u8", int8="i8"),
        }
        f = function(
            "srt/layers/deep_gemm_wrapper/entrypoint.py",
            "grouped_gemm_nt_f8f8bf16_contig",
            ns,
        )
        lhs = object()
        rhs = (SimpleNamespace(dtype="i8"), object())
        owned = object()
        scope = object()
        with patch.dict(sys.modules, {module.__name__: module}):
            f(
                lhs,
                rhs,
                "out",
                "indices",
                recipe_a=(1, 128),
                recipe_b=(1, 32),
                valid_output_rows=owned,
                selection_metadata=scope,
            )
        self.assertEqual(
            calls,
            [
                (
                    (lhs, rhs, "out", "indices"),
                    {
                        "recipe_a": (1, 128),
                        "recipe_b": (1, 32),
                        "valid_output_rows": owned,
                        "selection_metadata": scope,
                    },
                )
            ],
        )

    def test_default_wrapper_keeps_original_call_and_recipes(self):
        calls = []
        ns = {
            "selected_expert_fp32_enabled": lambda: False,
            "torch": SimpleNamespace(uint8="u8", int8="i8"),
            "_sanity_check_input": lambda *a: None,
            "compile_utils": SimpleNamespace(
                DeepGemmKernelType=SimpleNamespace(
                    GROUPED_GEMM_NT_F8F8BF16_CONTIG="grouped"
                ),
                deep_gemm_execution_hook=lambda *a: nullcontext(),
            ),
            "deep_gemm": SimpleNamespace(
                m_grouped_fp8_gemm_nt_contiguous=lambda *a, **k: calls.append((a, k))
            ),
        }
        f = function(
            "srt/layers/deep_gemm_wrapper/entrypoint.py",
            "grouped_gemm_nt_f8f8bf16_contig",
            ns,
        )
        lhs = (SimpleNamespace(shape=(128, 5120)), None)
        rhs = (SimpleNamespace(shape=(48, 4608, 2560), dtype="i8"), None)
        f(lhs, rhs, "out", "indices", recipe_a=(1, 128), recipe_b=(1, 32))
        self.assertEqual(
            calls,
            [
                (
                    (lhs, rhs, "out", "indices"),
                    {"recipe_a": (1, 128), "recipe_b": (1, 32)},
                )
            ],
        )


if __name__ == "__main__":
    unittest.main()

"""CPU checks for benchmark isolation and paired-result interpretation."""

import importlib.util
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]


def load(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "benchmark/local_moe_gemm" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BenchmarkTools(unittest.TestCase):
    def test_describe_does_not_probe_gpu_or_import_torch(self):
        module = load("bench_gemm_candidates")
        with (
            patch.object(sys, "argv", ["bench"]),
            patch.object(
                module.subprocess,
                "check_output",
                side_effect=AssertionError("GPU probe"),
            ),
            redirect_stdout(io.StringIO()) as out,
        ):
            module.main()
        self.assertIn("Prepared, not GPU validated", out.getvalue())

    def test_busy_allocated_gpu_is_rejected_before_torch_import(self):
        module = load("bench_gemm_candidates")
        with (
            patch.object(
                sys,
                "argv",
                ["bench", "--run-on-idle-gpu", "--out", "/must-not-be-created"],
            ),
            patch.object(
                module.subprocess,
                "check_output",
                side_effect=["GPU-fixture, NVIDIA H200\n", "934\n"],
            ),
            self.assertRaisesRegex(SystemExit, "compute PIDs"),
        ):
            module.main()

    def test_multiple_visible_gpus_require_explicit_uuid(self):
        module = load("bench_gemm_candidates")
        with (
            patch.object(
                sys,
                "argv",
                ["bench", "--run-on-idle-gpu", "--out", "/must-not-be-created"],
            ),
            patch.object(
                module.subprocess,
                "check_output",
                return_value="GPU-a, NVIDIA H200\nGPU-b, NVIDIA H200\n",
            ),
            self.assertRaisesRegex(SystemExit, "one allocated GPU"),
        ):
            module.main()

    def test_paired_gain_and_rejected_candidate_remain_distinct(self):
        module = load("analyze_results")
        row = {
            "passed": True,
            "rows": 1920,
            "distribution": "uniform",
            "tactics": [64, 189],
            "reference_tactics": [73, 189],
            "relative_rmse": 0,
            "bitwise_equal": True,
            "timing": {
                "hot": {"samples_ms": [1] * 31, "baseline_samples_ms": [1.1] * 31}
            },
        }
        report = module.summarize(
            [
                row,
                {
                    "passed": False,
                    "rows": 1920,
                    "tactics": [0, 0],
                    "error": "invalid tactic",
                },
            ]
        )
        self.assertTrue(report["cases"][0]["clears_2pct_screen"])
        self.assertAlmostEqual(report["cases"][0]["paired_speedup"], 1.1)
        self.assertEqual(report["cases"][1]["error"], "invalid tactic")
        self.assertIn("No automatic deployment", report["next_gate"])

    def test_invalid_measurements_do_not_produce_speedup(self):
        module = load("analyze_results")
        row = {
            "passed": True,
            "timing": {
                "hot": {"samples_ms": [0, 1, 1], "baseline_samples_ms": [1, 1, 1]}
            },
        }
        with self.assertRaisesRegex(ValueError, "positive"):
            module.summarize([row])


if __name__ == "__main__":
    unittest.main(verbosity=2)

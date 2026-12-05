"""CPU source-function checks; no GPU or inference-module import required."""

import ast
import itertools
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SOURCE = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/kernels/ops/gemm/maca_selected_expert.py"
)
tree = ast.parse(SOURCE.read_text())
node = next(
    n
    for n in tree.body
    if isinstance(n, ast.FunctionDef) and n.name == "_selected_expert_segments"
)
scope = {}
exec(  # noqa: S102
    compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), scope
)
segments = scope["_selected_expert_segments"]
node = next(
    n
    for n in tree.body
    if isinstance(n, ast.FunctionDef) and n.name == "expert_batches"
)
exec(  # noqa: S102
    compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), scope
)
batches = scope["expert_batches"]


def reference(rows, groups):
    result = []
    for expert in sorted({x for x in rows if x >= 0}):
        if expert >= groups:
            raise ValueError("Expert outside weight table")
        positions = [i for i, x in enumerate(rows) if x == expert]
        lo, hi = min(positions), max(positions) + 1
        if len(positions) != hi - lo:
            raise ValueError("Selected expert rows must be contiguous")
        result.append((expert, lo, hi))
    return result


class SelectedExpertSegmentsTest(unittest.TestCase):
    def test_exhaustive_small_routes_preserve_output_or_rejection(self):
        for size in range(8):
            for rows in itertools.product((-2, -1, 0, 1, 2), repeat=size):
                try:
                    expected = reference(rows, 2)
                except ValueError:
                    with self.assertRaises(ValueError):
                        segments(rows, 2)
                else:
                    self.assertEqual(segments(rows, 2), expected)

    def test_padded_routes_keep_expert_sort_and_original_offsets(self):
        rows = [expert for expert in reversed(range(48)) for _ in range(128)]
        self.assertEqual(segments(rows, 48), reference(rows, 48))

    def test_invalid_tail_and_noncontiguous_reappearance(self):
        self.assertEqual(segments([-2, -1, 1, 1, -1, 0, -2], 2), [(0, 5, 6), (1, 2, 4)])
        with self.assertRaisesRegex(ValueError, "contiguous"):
            segments([0, -1, 0], 2)
        with self.assertRaisesRegex(ValueError, "outside"):
            segments([2], 2)


class ExpertBatchBoundsTest(unittest.TestCase):
    def test_mixed_tile_sizes_keep_every_segment_once(self):
        source = [(0, 0, 7), (1, 128, 256), (2, 256, 300), (3, 384, 512), (4, 512, 640)]
        result = batches(source, 4608, 5120)
        self.assertEqual(
            sorted(segment for _, group in result for segment in group), source
        )
        for bn, group in result:
            self.assertLessEqual(len(group), 4)
            self.assertLessEqual(len(group) * 4608 * 5120 * 2, 256 * (1 << 20))
            self.assertTrue(
                all(bn == (128 if hi - lo >= 128 else 64) for _, lo, hi in group)
            )

    def test_byte_cap_limits_the_batch_and_preserves_tail(self):
        source = [(i, i * 128, i * 128 + 7) for i in range(5)]
        self.assertEqual(
            [len(group) for _, group in batches(source, 16, 32, max_bytes=2048)],
            [2, 2, 1],
        )
        self.assertEqual(batches([], 16, 32), [])

    def test_invalid_capacity_does_not_allocate_an_unbounded_workspace(self):
        for n, k, cap in [(0, 32, 4096), (16, 0, 4096), (16, 32, 1023)]:
            with self.assertRaises(ValueError):
                batches([(0, 0, 7)], n, k, max_bytes=cap)
        with self.assertRaises(ValueError):
            batches([(0, 0, 7)], 16, 32, max_experts=0)


if __name__ == "__main__":
    unittest.main()

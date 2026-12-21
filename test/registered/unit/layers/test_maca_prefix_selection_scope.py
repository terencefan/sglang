"""Call-local routing ownership and lifetime; native numerical replay is separate."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

source = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/kernels/ops/gemm/maca_selected_expert_prefix.py"
)
tree = ast.parse(source.read_text())
names = {"selected_segments", "cropped_segments", "_Selection", "prepare_selection"}
module = ast.Module(
    body=[
        n
        for n in tree.body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names
    ],
    type_ignores=[],
)
namespace = {
    "torch": SimpleNamespace(
        cuda=SimpleNamespace(is_current_stream_capturing=lambda: False)
    )
}
exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)  # noqa: S102
prepare = namespace["prepare_selection"]


class Rows:
    def __init__(self, values):
        self.values = values
        self._version = 0
        self.reads = 0

    def cpu(self):
        self.reads += 1
        return self

    def tolist(self):
        return list(self.values)


class SelectionScopeTest(unittest.TestCase):
    def fixture(self):
        return Rows([0, 0, 0, -1, 1, 1, 1, -1]), Rows([0, 1, 4])

    def test_two_gemms_share_one_read_and_close_after_second(self):
        indices, owned = self.fixture()
        scope = prepare(indices, owned, 2)
        first = scope.consume(indices, owned, 2)
        second = scope.consume(indices, owned, 2)
        self.assertEqual(first, [(0, 0, 2, 3), (1, 4, 5, 3)])
        self.assertIs(first, second)
        self.assertEqual((indices.reads, owned.reads), (1, 1))
        with self.assertRaises(ValueError):
            scope.consume(indices, owned, 2)
        fresh = prepare(indices, owned, 2)
        self.assertEqual(fresh.consume(indices, owned, 2), first)
        self.assertEqual((indices.reads, owned.reads), (2, 2))

    def test_identical_values_do_not_authorize_another_tensor_or_group(self):
        indices, owned = self.fixture()
        scope = prepare(indices, owned, 2)
        for a, b, g in [
            (Rows(indices.values), owned, 2),
            (indices, Rows(owned.values), 2),
            (indices, owned, 3),
        ]:
            with self.assertRaises(ValueError):
                scope.consume(a, b, g)

    def test_tracked_mutation_invalidates_before_reuse(self):
        for which in (0, 1):
            tensors = self.fixture()
            scope = prepare(*tensors, 2)
            scope.consume(*tensors, 2)
            tensors[which]._version += 1
            with self.assertRaises(ValueError):
                scope.consume(*tensors, 2)

    def test_empty_owned_rows_reuse_empty_selection(self):
        indices, owned = self.fixture()
        owned.values = []
        scope = prepare(indices, owned, 2)
        self.assertEqual(scope.consume(indices, owned, 2), [])
        self.assertEqual(scope.consume(indices, owned, 2), [])


if __name__ == "__main__":
    unittest.main()

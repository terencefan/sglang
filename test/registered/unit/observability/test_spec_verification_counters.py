"""CPU-only validation of verification weights without importing GPU backends."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]


def method(relative, class_name, name):
    module = ast.parse((ROOT / "python/sglang/srt" / relative).read_text())
    cls = next(
        n for n in module.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    function = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    namespace = {}
    # Only methods from this checked-out repository are compiled.
    exec(  # noqa: S102
        compile(ast.Module(body=[function], type_ignores=[]), relative, "exec"),
        namespace,
    )
    return namespace[name]


class Counter:
    def __init__(self):
        self.value = 0

    def labels(self, **labels):
        return self

    def inc(self, value):
        self.value += value


class SpecVerificationCounterTest(unittest.TestCase):
    def test_request_rounds_weight_unequal_batches(self):
        committed, rounds = Counter(), Counter()
        collector = SimpleNamespace(
            labels={},
            spec_committed_tokens_total=committed,
            spec_request_verifications_total=rounds,
        )
        observe = method(
            "observability/metrics_collector.py",
            "SchedulerMetricsCollector",
            "observe_spec_verification",
        )
        collector.observe_spec_verification = lambda a, b: observe(collector, a, b)
        reporter = SimpleNamespace(
            current_scheduler_metrics_enabled=True,
            metrics_collector=collector,
            spec_num_accept_tokens=0,
            spec_num_correct_drafts=0,
            spec_num_forward_ct=0,
            spec_num_block_accept_tokens=0,
            spec_num_cap_tokens=0,
        )
        update = method(
            "managers/scheduler_components/metrics_reporter.py",
            "SchedulerMetricsReporter",
            "update_spec_metrics",
        )
        update(reporter, 1, 6, 7)
        update(reporter, 9, 0, 9)
        self.assertEqual((committed.value, rounds.value), (16, 10))
        self.assertEqual(committed.value / rounds.value, 1.6)
        # Existing interval bookkeeping must remain unchanged.
        self.assertEqual(
            (reporter.spec_num_accept_tokens, reporter.spec_num_forward_ct), (16, 10)
        )
        reporter.current_scheduler_metrics_enabled = False
        reporter.metrics_collector = None
        update(reporter, 2, 2, 4)
        self.assertEqual((committed.value, rounds.value), (16, 10))
        self.assertEqual(reporter.spec_num_forward_ct, 12)

    def test_invalid_windows_do_not_emit_counter_samples(self):
        committed, rounds = Counter(), Counter()
        target = SimpleNamespace(
            labels={},
            spec_committed_tokens_total=committed,
            spec_request_verifications_total=rounds,
        )
        observe = method(
            "observability/metrics_collector.py",
            "SchedulerMetricsCollector",
            "observe_spec_verification",
        )
        for count, tokens in [(0, 1), (-1, 4), (1, -1)]:
            observe(target, count, tokens)
        self.assertEqual((committed.value, rounds.value), (0, 0))


if __name__ == "__main__":
    unittest.main()

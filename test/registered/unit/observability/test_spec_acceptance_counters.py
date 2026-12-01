"""Live acceptance counters must share one population and survive report resets."""

import importlib.util
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from prometheus_client import CollectorRegistry

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _helper(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_unit_root = Path(__file__).resolve().parents[1]
_grammar = _helper(
    "_spec_grammar_helpers",
    _unit_root / "managers/test_batch_result_processor_spec_grammar.py",
)
_FakeBatch = _grammar._FakeBatch
_make_processor = _grammar._make_processor
_make_req = _grammar._make_req
_make_result = _grammar._make_result
_collector = _helper(
    "_spec_collector_helpers", Path(__file__).with_name("test_window_pool_metrics.py")
)._collector


class TestSpecAcceptanceCounters(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.registry = CollectorRegistry()
        self.collector = _collector(
            self.registry,
            labels={"model_name": "test", "dp_rank": "0", "moe_ep_rank": 1},
        )

    def value(self, metric, **extra):
        labels = {"model_name": "test", "dp_rank": "0", "moe_ep_rank": "1", **extra}
        return self.registry.get_sample_value("sglang:" + metric, labels)

    def test_exact_bins_and_same_population_totals(self):
        self.collector.observe_spec_acceptance_counts(
            {1: 20, 3: 10, 6: 5}, verify_width=6
        )
        self.assertEqual(self.value("spec_committed_tokens_total"), 80)
        self.assertEqual(self.value("spec_request_verifications_total"), 35)
        counts = [
            self.value("spec_accept_length_occurrences_total", accepted_length=str(i))
            for i in range(7)
        ]
        self.assertEqual(counts, [0, 20, 0, 10, 0, 0, 5])
        self.assertEqual(sum(counts), 35)
        self.assertEqual(sum(i * n for i, n in enumerate(counts)), 80)

    def test_weighted_mean_is_not_mean_of_rank_means(self):
        self.collector.observe_spec_acceptance_counts({4: 100}, verify_width=6)
        other_registry = CollectorRegistry()
        other = _collector(
            other_registry,
            labels={"model_name": "test", "dp_rank": "1", "moe_ep_rank": 1},
        )
        other.observe_spec_acceptance_counts({2: 10}, verify_width=6)
        n = self.value("spec_committed_tokens_total") + other_registry.get_sample_value(
            "sglang:spec_committed_tokens_total",
            {"model_name": "test", "dp_rank": "1", "moe_ep_rank": "1"},
        )
        d = self.value(
            "spec_request_verifications_total"
        ) + other_registry.get_sample_value(
            "sglang:spec_request_verifications_total",
            {"model_name": "test", "dp_rank": "1", "moe_ep_rank": "1"},
        )
        self.assertAlmostEqual(n / d, 420 / 110)
        self.assertNotEqual(n / d, 3)

    def test_width_changes_empty_batch_and_zero_length(self):
        self.collector.observe_spec_acceptance_counts({0: 1, 4: 2}, verify_width=4)
        self.collector.observe_spec_acceptance_counts({}, verify_width=6)
        self.collector.observe_spec_acceptance_counts({6: 3}, verify_width=6)
        self.assertEqual(self.value("spec_committed_tokens_total"), 26)
        self.assertEqual(self.value("spec_request_verifications_total"), 6)
        self.assertEqual(
            self.value("spec_accept_length_occurrences_total", accepted_length="5"), 0
        )

    def test_zero_bins_exist_before_first_decode_and_restart_is_fresh(self):
        registry = CollectorRegistry()
        with patch(
            "sglang.srt.observability.metrics_collector.get_spec",
            return_value=SimpleNamespace(speculative_num_draft_tokens=6),
        ):
            collector = _collector(
                registry,
                labels={"model_name": "fresh", "moe_ep_rank": 1},
                server_args=object(),
            )
        for length in range(7):
            self.assertEqual(
                registry.get_sample_value(
                    "sglang:spec_accept_length_occurrences_total",
                    {
                        "model_name": "fresh",
                        "moe_ep_rank": "1",
                        "accepted_length": str(length),
                    },
                ),
                0,
            )
        self.assertEqual(
            registry.get_sample_value(
                "sglang:spec_request_verifications_total",
                {"model_name": "fresh", "moe_ep_rank": "1"},
            ),
            0,
        )

    def test_running_request_contributes_before_request_finishes(self):
        proc = replace(_make_processor(), metrics_collector=self.collector)
        proc.metrics_reporter.is_stats_logging_rank = True
        req = _make_req(99)
        result = _make_result(4, [3], [101, 102, 103, 0])
        proc._resolve_spec_v2_tokens(result, _FakeBatch([req]), [True])
        self.assertFalse(req.finished())
        self.assertEqual(self.value("spec_committed_tokens_total"), 3)
        self.assertEqual(self.value("spec_request_verifications_total"), 1)

    def test_invalid_batch_is_rejected_before_any_updates(self):
        for counts, width in [({7: 1}, 6), ({-1: 1}, 6), ({2: -1}, 6), ({0: 1}, 0)]:
            with self.assertRaises(ValueError):
                self.collector.observe_spec_acceptance_counts(
                    counts, verify_width=width
                )
        self.assertEqual(self.value("spec_request_verifications_total"), 0)

    def test_actual_resolver_uses_grammar_retained_length(self):
        proc = replace(_make_processor(), metrics_collector=self.collector)
        proc.metrics_reporter.is_stats_logging_rank = True
        req = _make_req(terminate_after=2)
        result = _make_result(4, [3], [101, 102, 103, 0])
        self.assertEqual(
            proc._resolve_spec_v2_tokens(result, _FakeBatch([req]), [True]),
            [[101, 102]],
        )
        self.assertEqual(self.value("spec_committed_tokens_total"), 2)
        self.assertEqual(self.value("spec_request_verifications_total"), 1)
        self.assertEqual(
            self.value("spec_accept_length_occurrences_total", accepted_length="2"), 1
        )

    def test_actual_resolver_excludes_retired_rows_and_nonleader(self):
        proc = replace(_make_processor(), metrics_collector=self.collector)
        proc.metrics_reporter.is_stats_logging_rank = True
        reqs = [_make_req(99), _make_req(99)]
        result = _make_result(4, [3, 2], [101, 102, 103, 0, 201, 202, 0, 0])
        proc._resolve_spec_v2_tokens(result, _FakeBatch(reqs), [False, True])
        self.assertEqual(self.value("spec_committed_tokens_total"), 2)
        self.assertEqual(self.value("spec_request_verifications_total"), 1)
        proc.metrics_reporter.is_stats_logging_rank = False
        result = _make_result(4, [3], [101, 102, 103, 0])
        proc._resolve_spec_v2_tokens(result, _FakeBatch([_make_req(99)]), [True])
        self.assertEqual(self.value("spec_request_verifications_total"), 1)


if __name__ == "__main__":
    unittest.main()

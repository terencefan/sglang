"""CPU source-method checks for the exact KV-settled event population."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4] / "python/sglang/srt"


def method(relative, owner, name, extra=None):
    tree = ast.parse((ROOT / relative).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    node = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    context = dict(extra or {})
    # Execute only the requested method from this checked-out repository.
    exec(  # noqa: S102
        compile(
            ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])),
            relative,
            "exec",
        ),
        context,
    )
    return context[name]


class Counter:
    def __init__(self):
        self.value = 0

    def inc(self, n):
        self.value += n


class Occurrences:
    def labels(self, **labels):
        return Counter()


def collector():
    c = SimpleNamespace(
        labels={},
        spec_committed_tokens_total=Counter(),
        spec_request_verifications_total=Counter(),
        spec_accept_length_occurrences_total=Occurrences(),
        _spec_accept_length_children={},
    )
    observe = method(
        "observability/metrics_collector.py",
        "SchedulerMetricsCollector",
        "observe_spec_acceptance_counts",
    )
    c.observe_spec_acceptance_counts = lambda counts, verify_width: observe(
        c, counts, verify_width=verify_width
    )
    return c


class CPUList:
    is_cpu = True

    def __init__(self, data):
        self.data = data

    def tolist(self):
        return self.data


class KV:
    def __init__(self):
        self.committed = 0

    def commit_decode(self, n):
        self.committed += n


class SpecVerificationCounterTest(unittest.TestCase):
    def test_unequal_request_batches_and_zero_length_settlements(self):
        c = collector()
        observe = c.observe_spec_acceptance_counts
        observe({7: 1}, verify_width=7)
        observe({1: 9}, verify_width=7)
        self.assertEqual(c.spec_committed_tokens_total.value, 16)
        self.assertEqual(c.spec_request_verifications_total.value, 10)
        self.assertEqual(
            c.spec_committed_tokens_total.value
            / c.spec_request_verifications_total.value,
            1.6,
        )
        observe({0: 1}, verify_width=7)
        self.assertEqual(c.spec_committed_tokens_total.value, 16)
        self.assertEqual(c.spec_request_verifications_total.value, 11)
        self.assertEqual(c._spec_accept_length_children[0].value, 1)
        self.assertEqual(c._spec_accept_length_children[7].value, 1)

    def test_invalid_counts_do_not_change_counters(self):
        c = collector()
        for counts, width in [({-1: 1}, 7), ({8: 1}, 7), ({1: -1}, 7), ({1: 1}, 0)]:
            with self.assertRaises(ValueError):
                c.observe_spec_acceptance_counts(counts, verify_width=width)
        self.assertEqual(c.spec_request_verifications_total.value, 0)
        self.assertEqual(c.spec_committed_tokens_total.value, 0)

    def run_settlement(self, leader):
        c = collector()
        reqs = []
        for grammar in [None, None, object(), object(), None]:
            req = SimpleNamespace(
                kv=KV(),
                grammar=grammar,
                spec_verify_ct=0,
                spec_num_correct_drafts=0,
                spec_num_block_accept_tokens=0,
                spec_num_cap_tokens=0,
            )
            req.update_spec_correct_drafts_histogram = lambda *args: None
            req.update_spec_cap_lens_histogram = lambda *args: None
            reqs.append(req)
        result = SimpleNamespace(
            next_token_ids=CPUList(list(range(35))),
            accept_lens=CPUList([7, 7, 3, 7, 3]),
            num_non_draft_tokens_per_req=1,
            block_accept_lens=None,
            cap_lens=None,
            grammar_retained_tokens=[None, None, [99], [], None],
        )
        processor = SimpleNamespace(
            metrics_collector=c,
            metrics_reporter=SimpleNamespace(
                is_stats_logging_rank=leader,
                snapshot_spec_decode_metrics=lambda *args: None,
            ),
            model_worker=SimpleNamespace(
                on_verify_complete_cpu=lambda *args, **kw: None
            ),
            advance_grammar_fsm=lambda *args: None,
        )
        resolve = method(
            "managers/scheduler_components/batch_result_processor.py",
            "SchedulerBatchResultProcessor",
            "_resolve_spec_v2_tokens",
            {"_get_speculative_output_stride": lambda result: 7},
        )
        resolve(
            processor,
            result,
            SimpleNamespace(reqs=reqs),
            [True, False, True, True, True],
        )
        self.assertEqual([r.kv.committed for r in reqs], [7, 0, 1, 0, 3])
        self.assertEqual([r.spec_verify_ct for r in reqs], [1, 0, 1, 1, 1])
        return c

    def test_kv_commit_excludes_retired_rows_and_uses_grammar_retained_lengths(self):
        c = self.run_settlement(True)
        self.assertEqual(
            (
                c.spec_committed_tokens_total.value,
                c.spec_request_verifications_total.value,
            ),
            (11, 4),
        )
        self.assertEqual(
            {k: v.value for k, v in c._spec_accept_length_children.items()},
            {0: 1, 1: 1, 2: 0, 3: 1, 4: 0, 5: 0, 6: 0, 7: 1},
        )

    def test_non_reporting_rank_does_not_double_count(self):
        c = self.run_settlement(False)
        self.assertEqual(
            (
                c.spec_committed_tokens_total.value,
                c.spec_request_verifications_total.value,
            ),
            (0, 0),
        )


if __name__ == "__main__":
    unittest.main()

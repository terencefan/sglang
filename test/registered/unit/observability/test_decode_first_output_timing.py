"""CPU-only source-method tests for P/D handoff timing and wire clock units."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4] / "python/sglang/srt"


def method(file, cls, name, globals):
    tree = ast.parse((ROOT / file).read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    node = next(
        n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    node.decorator_list = []
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    namespace = dict(globals)
    # Only methods from this checked-out repository are compiled.
    exec(  # noqa: S102
        compile(
            ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])),
            str(file),
            "exec",
        ),
        namespace,
    )
    return namespace[name]


class DecodeFirstOutputTimingTest(unittest.TestCase):
    def test_decode_handoff_is_stamped_once_without_fake_gpu_prefill(self):
        mode = SimpleNamespace(DECODE="decode")
        queue = method(
            Path("observability/req_time_stats.py"),
            "SchedulerReqTimeStats",
            "set_wait_queue_entry_time",
            {"DisaggregationMode": mode},
        )
        state = SimpleNamespace(
            disagg_mode="decode",
            first_output_time=0.0,
            wait_queue_entry_time=0.0,
            enable_metrics=False,
            trace_ctx=SimpleNamespace(tracing_enable=False),
            prefill_finished_time=0.0,
        )
        state.set_retract_time = lambda ts: None
        queue(state, 30.0)
        queue(state, 45.0)
        self.assertEqual(state.first_output_time, 30.0)
        self.assertEqual(state.wait_queue_entry_time, 45.0)
        self.assertEqual(state.prefill_finished_time, 0.0)
        state.disagg_mode = "normal"
        state.first_output_time = 0.0
        state.wait_queue_entry_time = 0.0
        queue(state, 50.0)
        self.assertEqual(state.first_output_time, 0.0)

    def test_nonstreaming_handoff_wall_time_converts_once(self):
        resolve = method(
            Path("managers/tokenizer_manager.py"),
            "TokenizerManager",
            "_get_scheduler_first_token_time",
            {
                "_scheduler_time_stats": lambda x: x,
                "convert_realtime_to_time": lambda x: x - 410.0,
                "time": SimpleNamespace(perf_counter=lambda: 100.0),
            },
        )
        state = SimpleNamespace(
            obj=SimpleNamespace(stream=False),
            time_stats=SimpleNamespace(created_time=10.0),
        )
        self.assertEqual(
            resolve(
                state,
                SimpleNamespace(first_output_time=430.0, prefill_finished_time=None),
            ),
            20.0,
        )
        self.assertEqual(
            resolve(
                state,
                SimpleNamespace(first_output_time=None, prefill_finished_time=435.0),
            ),
            25.0,
        )
        self.assertIsNone(
            resolve(
                state,
                SimpleNamespace(first_output_time=None, prefill_finished_time=None),
            )
        )
        self.assertIsNone(
            resolve(
                state,
                SimpleNamespace(first_output_time=600.0, prefill_finished_time=None),
            )
        )
        state.obj.stream = True
        self.assertIsNone(
            resolve(
                state,
                SimpleNamespace(first_output_time=430.0, prefill_finished_time=None),
            )
        )

    def test_wire_stats_carry_wall_time_and_preserve_missing(self):
        serialize = method(
            Path("observability/req_time_stats.py"),
            "SchedulerReqTimeStats",
            "to_output_time_stats",
            {
                "SchedulerOutputTimeStats": lambda **kw: SimpleNamespace(**kw),
                "_stamped_realtime": lambda x: 410.0 + x if x else None,
                "_finished_wait": lambda *args: None,
            },
        )
        state = SimpleNamespace(
            enable_metrics=True,
            first_output_time=30.0,
            prefill_finished_time=0.0,
            forward_entry_time=0.0,
            storage_prefetch_wait_s=None,
            _storage_prefetch_wait=None,
            storage_staging_wait_s=None,
            _storage_staging_wait=None,
            get_queueing_time=lambda: 0.0,
        )
        out = serialize(state)
        self.assertEqual(out.first_output_time, 440.0)
        self.assertIsNone(out.prefill_finished_time)
        state.first_output_time = 0.0
        self.assertIsNone(serialize(state).first_output_time)
        state.enable_metrics = False
        self.assertIsNone(serialize(state))


if __name__ == "__main__":
    unittest.main()

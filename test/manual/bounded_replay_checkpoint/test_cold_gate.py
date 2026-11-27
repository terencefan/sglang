"""The new gate must reject regressions the previous 0.8 threshold admitted."""

from copy import deepcopy

import pytest

from cold_gate import compare


def arm(name):
    return {
        "arm": name,
        "bounded_replay": True,
        "serial": [
            {"n": n, "warmup": False, "prefill_seconds": 1.0, "cached_tokens": 0}
            for n in (4096, 8192, 32768, 8216)
            for _ in range(7)
        ],
        "bursts": [
            {
                "warmup": False,
                "input_tokens_per_second": 100.0,
                "rows": [{"cached_tokens": 0} for _ in range(8)],
            }
            for _ in range(7)
        ],
    }


def test_equal_cold_performance_passes_only_the_cold_gate():
    result = compare(arm("baseline"), arm("candidate"), arm("rollback"))
    assert result["cold_gate"]
    assert result["production_approved"] is False


def test_one_percent_throughput_loss_is_rejected():
    candidate = arm("candidate")
    for burst in candidate["bursts"]:
        burst["input_tokens_per_second"] = 99
    assert not compare(arm("baseline"), candidate, arm("rollback"))["cold_gate"]


def test_latency_regression_is_rejected_even_if_burst_improves():
    candidate = arm("candidate")
    for row in candidate["serial"]:
        row["prefill_seconds"] = 1.01
    for burst in candidate["bursts"]:
        burst["input_tokens_per_second"] = 110
    assert not compare(arm("baseline"), candidate, arm("rollback"))["cold_gate"]


def test_cache_contamination_and_insufficient_samples_are_rejected():
    candidate = arm("candidate")
    candidate["serial"][0]["cached_tokens"] = 1
    with pytest.raises(AssertionError):
        compare(arm("baseline"), candidate, arm("rollback"))
    candidate = arm("candidate")
    candidate["bursts"].pop()
    with pytest.raises(AssertionError):
        compare(arm("baseline"), candidate, arm("rollback"))


def test_faster_rollback_is_also_a_baseline():
    rollback = deepcopy(arm("rollback"))
    for burst in rollback["bursts"]:
        burst["input_tokens_per_second"] = 110
    assert not compare(arm("baseline"), arm("candidate"), rollback)["cold_gate"]

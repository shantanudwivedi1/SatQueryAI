"""Step executor (required/optional/skipped) and the one-at-a-time inference gate."""

import threading
import time

import pytest

from satquery.agent.errors import InferenceFailed, ModelBusy
from satquery.agent.executor import Step, run_steps
from satquery.agent.gate import InferenceGate
from satquery.agent.schemas import AnalyzeStatus, StepStatus


def ok(summary=None):
    return lambda: summary


def fail(error):
    def fn():
        raise error

    return fn


# --- Executor ------------------------------------------------------------------


def test_all_steps_succeed():
    result = run_steps([Step("a", ok({"x": 1})), Step("b", ok())])
    assert result.failure is None
    assert [r.status for r in result.records] == [StepStatus.OK, StepStatus.OK]
    assert result.records[0].summary == {"x": 1}
    assert all(r.ms is not None and r.ms >= 0 for r in result.records)


def test_optional_failure_adds_caveat_and_continues():
    result = run_steps(
        [
            Step("a", ok()),
            Step("extra", fail(InferenceFailed("no preview")), required=False),
            Step("c", ok()),
        ]
    )
    assert result.failure is None
    assert [r.status for r in result.records] == [StepStatus.OK, StepStatus.FAILED, StepStatus.OK]
    assert result.caveats == ["Optional step 'extra' failed: no preview"]


def test_required_failure_stops_and_skips_the_rest():
    result = run_steps(
        [
            Step("a", ok()),
            Step("b", fail(InferenceFailed("model gave nothing"))),
            Step("c", ok()),
            Step("d", ok(), required=False),
        ]
    )
    assert result.failure.status == AnalyzeStatus.INFERENCE_FAILED
    assert [r.status for r in result.records] == [
        StepStatus.OK,
        StepStatus.FAILED,
        StepStatus.SKIPPED,
        StepStatus.SKIPPED,
    ]
    assert result.records[1].error == "model gave nothing"


def test_unexpected_exception_is_internal_error_without_leaking_details():
    result = run_steps([Step("boom", fail(RuntimeError("/private/tmp/secret path")))])
    assert result.failure.status == AnalyzeStatus.INTERNAL_ERROR
    assert "/private/tmp" not in result.failure.message
    assert "/private/tmp" not in (result.records[0].error or "")


# --- Gate --------------------------------------------------------------------------


def test_gate_runs_one_call_at_a_time():
    gate = InferenceGate()

    def work():
        with gate.slot(max_waiting=10, timeout_s=10):
            time.sleep(0.05)

    threads = [threading.Thread(target=work) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert gate.max_active_seen == 1
    assert gate.active == 0


def test_gate_rejects_when_queue_is_full():
    gate = InferenceGate()
    holding, release = threading.Event(), threading.Event()

    def holder():
        with gate.slot(max_waiting=0, timeout_s=5):
            holding.set()
            release.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    holding.wait(5)
    with pytest.raises(ModelBusy, match="busy"), gate.slot(max_waiting=0, timeout_s=5):
        pass
    release.set()
    t.join()


def test_gate_times_out_instead_of_waiting_forever():
    gate = InferenceGate()
    holding, release = threading.Event(), threading.Event()

    def holder():
        with gate.slot(max_waiting=1, timeout_s=5):
            holding.set()
            release.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    holding.wait(5)
    with pytest.raises(ModelBusy, match="Waited"), gate.slot(max_waiting=1, timeout_s=0.1):
        pass
    release.set()
    t.join()


def test_gate_reports_wait_time():
    gate = InferenceGate()
    with gate.slot(max_waiting=1, timeout_s=1) as waited:
        assert 0 <= waited < 0.5

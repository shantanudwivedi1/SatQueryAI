"""Run steps in order, recording status, timing and a short summary for each.

- A required step that fails stops the run: later steps are marked "skipped",
  and the failure's status becomes the request's status.
- An optional step that fails adds a caveat and the run continues.
- An unexpected exception (a bug) becomes INTERNAL_ERROR. The details go to
  the server log, not to the user, so internal paths and stack traces do not leak.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from satquery.agent.errors import StepError
from satquery.agent.schemas import AnalyzeStatus, StepRecord, StepStatus

log = logging.getLogger(__name__)

StepFn = Callable[[], dict[str, Any] | None]


@dataclass
class Step:
    name: str
    fn: StepFn  # returns a small user-safe summary dict (or None)
    required: bool = True


@dataclass
class RunResult:
    records: list[StepRecord] = field(default_factory=list)
    failure: StepError | None = None
    caveats: list[str] = field(default_factory=list)


class InternalError(StepError):
    status = AnalyzeStatus.INTERNAL_ERROR


def run_steps(steps: list[Step]) -> RunResult:
    result = RunResult()
    for step in steps:
        if result.failure is not None:
            result.records.append(
                StepRecord(name=step.name, required=step.required, status=StepStatus.SKIPPED)
            )
            continue

        started = time.perf_counter()
        try:
            summary = step.fn() or {}
            error: StepError | None = None
        except StepError as exc:
            summary, error = {}, exc
        except Exception:  # a bug, not a user-facing condition
            log.exception("Unexpected error in step %s", step.name)
            summary = {}
            error = InternalError(f"Unexpected internal error in step '{step.name}'.")
        ms = round((time.perf_counter() - started) * 1000, 1)

        if error is None:
            result.records.append(
                StepRecord(
                    name=step.name,
                    required=step.required,
                    status=StepStatus.OK,
                    ms=ms,
                    summary=summary,
                )
            )
            continue

        result.records.append(
            StepRecord(
                name=step.name,
                required=step.required,
                status=StepStatus.FAILED,
                ms=ms,
                error=error.message,
            )
        )
        if step.required:
            result.failure = error
        else:
            result.caveats.append(f"Optional step '{step.name}' failed: {error.message}")
    return result

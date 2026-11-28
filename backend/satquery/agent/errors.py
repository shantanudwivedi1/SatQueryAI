"""One exception per orchestration outcome. Each carries the status it maps to."""

from satquery.agent.schemas import AnalyzeStatus


class StepError(Exception):
    status: AnalyzeStatus = AnalyzeStatus.INTERNAL_ERROR

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidInput(StepError):
    status = AnalyzeStatus.INVALID_INPUT


class UnsupportedTask(StepError):
    status = AnalyzeStatus.UNSUPPORTED_TASK


class ClarificationNeeded(StepError):
    status = AnalyzeStatus.NEEDS_CLARIFICATION


class ModelUnavailable(StepError):
    status = AnalyzeStatus.MODEL_UNAVAILABLE


class ModelBusy(StepError):
    status = AnalyzeStatus.MODEL_BUSY


class InferenceFailed(StepError):
    status = AnalyzeStatus.INFERENCE_FAILED

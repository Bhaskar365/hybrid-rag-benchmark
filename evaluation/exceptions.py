"""Custom exceptions for the evaluation pipeline."""


class EvaluationError(Exception):
    """Base exception for evaluation pipeline."""

class LLMError(EvaluationError):
    """LLM API or response errors."""


class ValidationError(EvaluationError):
    """Question validation errors."""


class GenerationError(EvaluationError):
    """Question generation errors."""


class CheckpointError(EvaluationError):
    """Checkpoint errors."""

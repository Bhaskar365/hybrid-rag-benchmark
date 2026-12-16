

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

QuestionType = Literal[
    "single_chunk",
    "multi_chunk",
    "conceptual",
    "comparison",
    "reasoning",
]

Difficulty = Literal["easy", "medium", "hard"]
RelevanceType = Literal["primary", "supporting"]

def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class GenerationStatus(str,Enum):
    PENDING = "pending"
    GENERATED = "generated"
    VALIDATED = "validated"
    REJECTED = "rejected"
    FAILED = "failed"


class RelevantChunk(BaseModel):
    chunk_id: str
    relevance: RelevanceType = "primary"
    rationale: str = ""


class EvaluationQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str
    ground_truth_answer: str
    question_type: QuestionType
    difficulty: Difficulty
    relevant_chunks: list[RelevantChunk]
    paper_ids: list[str]
    answerable_from_context: bool = True
    generation_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at:datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: GenerationStatus = GenerationStatus.PENDING

    @field_validator("question_id", mode="before")
    @classmethod
    def _ensure_uuid(cls, v):
        if not v or v == "string":
            return str(uuid.uuid4())
        try:
            return str(uuid.UUID(str(v)))
        except (ValueError, AttributeError, TypeError):
            return str(uuid.uuid4())


class EvaluationBatch(BaseModel):
    questions: list[EvaluationQuestion]


class Critique(BaseModel):
    answerable: bool = False
    answer_supported: bool = False
    chunks_correct: bool = False
    missing_information: bool = True
    outside_knowledge: bool = False
    quality_score: float = 0.0
    reason: str = ""

    @field_validator("quality_score", mode="before")
    @classmethod
    def coerce_quality_score(cls, value):
        """Reject out-of-range rather than guessing the scale.

        The old heuristic (>10 -> /100, >1 -> /10) turned a 4 on a 0-5 scale
        into 0.4, which then failed the 0.60 gate - a fabricated number
        deciding whether a question enters the dataset.
        """
        try:
            score = float(value)
        except (TypeError, ValueError):
            # from None: "could not convert string to float" says less than
            # this message does, and pydantic already wraps it verbosely.
            raise ValueError(
                f"quality_score must be numeric, got {value!r}") from None
        if not 0.0 <= score <= 1.0:
            raise ValueError(
                f"quality_score must be in [0.0, 1.0], got {score}. "
                "The system prompt specifies a 0-1 scale."
            )
        return score


class CritiqueBatch(BaseModel):
    critiques: list[Critique]


class GenerationMetrics(BaseModel):
    total_attempted: int = 0
    total_generated: int = 0
    total_valid: int = 0
    total_rejected: int = 0
    total_failed: int = 0

    total_exact_duplicates: int = 0
    total_semantic_duplicates: int = 0
    total_prefilter_rejected: int = 0
    total_multi_source_demoted: int = 0
    total_blind_answer_rejected: int = 0

    calibration_rejection_rate: float | None = None

    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    prefilter_reasons: dict[str, int] = Field(default_factory=dict)
    score_histogram: dict[str, int] = Field(default_factory=dict)

    start_time: datetime = Field(default_factory=_utcnow)
    end_time: datetime | None = None

    @property
    def success_rate(self) -> float:
        if self.total_generated == 0:
            return 0.0
        return self.total_valid / self.total_generated


    @property
    def duration_seconds(self) -> float:
        end = self.end_time or _utcnow()
        return (end - self.start_time).total_seconds()


class Checkpoint(BaseModel):
    questions: list[EvaluationQuestion]
    metrics: GenerationMetrics
    config: dict[str, Any]
    timestamp: datetime = Field(default_factory=_utcnow)


class AnswerJudgement(BaseModel):
    faithfulness: float
    answer_correctness: float
    completeness: float
    hallucinated: bool
    reason: str


    @field_validator("faithfulness", "answer_correctness", "completeness", mode="before")
    @classmethod
    def _clamp(cls, v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"score must be numeric, got {v!r}") from None
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"score must be in [0.0, 1.0], got {v}. "
                            "JUDGE_SYSTEM specifies a 0-1 scale.")
        return v


class BlindAnswer(BaseModel):
    answer: str = ""

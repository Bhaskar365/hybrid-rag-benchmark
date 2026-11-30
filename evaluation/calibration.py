

"""
Negative-control calibration for the critic.

Pairs real questions with UNRELATED chunks and confirms the critic rejects
them. A critic that approves these is rubber-stamping, which makes every downstream quality number meaningless.
"""

import logging
import random

from evaluation.question_validator import QuestionValidator
from evaluation.schemas import EvaluationQuestion
logger = logging.getLogger(__name__)

CALIBRATION_MIN_REJECTION_RATE = 0.80
CALIBRATION_SAMPLES = 25

def calibrate_critic(
        validator: QuestionValidator,
        questions: list[EvaluationQuestion],
        chunks: list[dict[str, any]],
        samples: int = CALIBRATION_SAMPLES,
        rng: random.Random | None = None,
        abort_on_failure: bool = True
) -> float|None:
    if not questions or len(chunks) < 2:
        return None

    rng = rng or random.Random(42)
    probes = rng.sample(questions, min(samples, len(samples)))
    rejected = evaluated = 0

    logger.info("Calibrating critic with %d negative controls...", len(probes))

    for question in probes:
        declared = { item.chunk_id for item in question.relevant_chunks }
        candidates = [ c for c in chunks if c['chunk_id'] not in declared ]
        if not candidates:
            continue
        unrelated = rng.choice(candidates)
        try:
            critique = validator.validate(question, [unrelated])
        except Exception as error:
            logger.warning("Calibration probe failed: %s", error)
            continue

        evaluated += 1
        if not QuestionValidator._is_valid(critique):
            rejected += 1

    if evaluated == 0:
        return None

    rate = rejected / evaluated
    logger.info(
        "Critic calibration: rejected %d/%d negative controls (%.0f%%)",
        rejected, evaluated, rate * 100,
    )

    if rate < CALIBRATION_MIN_REJECTION_RATE:
        message = {
            f"CRITIC IS RUBBER-STAMPING: it accepted {evaluated - rejected}/"
            f"{evaluated} questions paired with UNRELATED chunks. Pass rates "
            f"from this critic are meaningless. Use a stronger critic model."
        }

        if abort_on_failure:
            raise RuntimeError(message)
        logger.error(message)
    
    return rate
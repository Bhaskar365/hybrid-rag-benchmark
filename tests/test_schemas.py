
import pytest
from pydantic import ValidationError

from evaluation.schemas import Critique


def test_quality_score_rejects_out_of_range():
    with pytest.raises(ValidationError):
        Critique(answerable=True, answer_supported=True, chunks_correct=True,
                 missing_information=False, outside_knowledge=False,
                 quality_score=7, reason="0-10 scale leaked through")


def _critique(**over):
    base = dict(answerable=True, answer_supported=True, chunks_correct=True,
                missing_information=False, outside_knowledge=False, quality_score=8, reason="ok")
    return Critique(**{**base, **over})


@pytest.mark.parametrize("bad", [7, 85, -0.1, 1.5, "high"])
def test_out_of_range_quality_score_rejected(bad):
    with pytest.raises(ValidationError):
        _critique(quality_score=bad)

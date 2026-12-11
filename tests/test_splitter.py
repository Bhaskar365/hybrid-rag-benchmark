
"""
Tests for evaluation/splitter.py
"""

import random
from typing import Counter

import pytest

from evaluation.splitter import stratified_split

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class Q:
    """Minimal stand-in. The splitter only needs .question_type."""

    __slots__ = ("question_type", "tag")

    def __init__(self, question_type:str, tag:int=0):
        self.question_type = question_type
        self.tag = tag

    def __repr__(self) -> str:
        return f"Q({self.question_type}, {self.tag})"
        

def make(**counts) -> list[Q]:
    """make(single_chunk=40, comparison=4) -> 44 questions with unique tags."""
    out: list[Q] = []
    tag = 0
    for qtype, n in counts.items():
        for _ in range(n):
            out.append(Q(qtype, tag))
            tag += 1
    return out


def mix(questions) -> dict:
    return dict(Counter(q.question_type for q in questions))


class TestDevIsNeverStarved:
    """
    The old implementation allocated an absolute TEST_SIZE (150) first and
    DEV_SIZE (250) from the remainder. With fewer than 400 questions, dev
    absorbed the entire shortfall - at 27 validated questions test took all
    27 and eval_dev.jsonl was written as 0 bytes in old test results due to lack of critic calibration code.
    """

    def test_small_input_still_fills_both_halves(self):
        dev, test = stratified_split(make(single_chunk=27), 0.375, random.Random(42))
        assert dev, "dev must not be empty"
        assert test, "test must not be empty"


    @pytest.mark.parametrize("n", [20, 27, 50, 137, 400])
    def test_both_halves_nonempty_across_sizes(self, n):
        dev, test = stratified_split(make(single_chunk=n), 0.375, random.Random(1))
        assert len(dev) > 0 and len(test) > 0

    def test_nothing_is_discarded(self):
        questions = make(single_chunk=37, multi_chunk=11, comparison=5)
        dev, test = stratified_split(questions, 0.375, random.Random(42))
        assert len(dev) + len(test) == len(questions)

    def test_no_question_appears_in_both_halves(self):
        questions = make(single_chunk=40, multi_chunk=20)
        dev, test = stratified_split(questions, 0.5, random.Random(7))
        dev_tags = { q.tag for q in dev }
        test_tags = { q.tag for q in test }
        assert dev_tags.isdisjoint(test_tags)
        assert len(dev_tags | test_tags) == len(questions)


class TestStratification:

    def test_rare_type_is_never_starved(self):
        """
        This is the point of stratification. With naive shuffle-and-slice a
        4-item type lands entirely in one half with non-trivial probability.
        Proportional allocation splits it 2/2 for every seed.
        """

        questions = make(single_chunk=40, comparison=4)

        for seed in range(50):
            dev, test = stratified_split(questions, 0.5, random.Random(seed))
            assert mix(test).get("comparison", 0) == 2, f"seed={seed}"
            assert mix(dev).get("comparison", 0) == 2, f"seed={seed}"

    def test_every_type_present_in_both_halves(self):
        questions = make(
            single_chunk=40, multi_chunk=25, conceptual=15,
            comparison=10, reasoning=10
        )
        dev, test = stratified_split(questions, 0.375, random.Random(42))
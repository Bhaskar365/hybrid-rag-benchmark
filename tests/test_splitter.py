
"""
Tests for evaluation/splitter.py
"""

import random
from typing import Counter

import pytest

from evaluation.schemas import EvaluationQuestion, RelevantChunk
from evaluation.splitter import _allocate, stratified_split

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

        for qtype in ("single_chunk", "multi_chunk", "conceptual", "comparison", "reasoning"):
            assert mix(dev).get(qtype, 0) > 0, f"{qtype} missing from dev"
            assert mix(test).get(qtype, 0) > 0, f"{qtype} missing from test"


    def test_proportions_are_preserved(self):
        """Each half should carry roughly the corpus mix, within rounding."""
        questions = make(
            single_chunk=400, multi_chunk=250, conceptual=150,
            comparison=100, reasoning=100
        )
        n = len(questions)
        dev,test = stratified_split(questions, 0.375, random.Random(42))

        for qtype, total in mix(questions).items():
            expected = total / n
            for half in (dev, test):
                actual = mix(half).get(qtype, 0) / len(half)
                assert abs(actual-expected) < 0.02 (
                    f"{qtype}: expected ~{expected:.3f}, got {actual:.3f}"
                )

    def test_single_type_corpus_is_handled(self):
        dev, test = stratified_split(make(single_chunk=100), 0.375, random.Random(3))
        assert len(test) == 38
        assert len(dev) == 62


class TestDeterminism:

    def test_same_seed_gives_the_same_split(self):
        questions = make(single_chunk=40, multi_chunk=20, comparison=8)

        a_dev, a_test = stratified_split(questions, 0.375, random.Random(42))
        b_dev, b_test = stratified_split(questions, 0.375, random.Random(42))

        assert [ q.tag for q in a_dev ] == [ q.tag for q in b_dev ]
        assert [ q.tag for q in a_test ] == [ q.tag for q in b_test ]

    
    def test_difference_seeds_give_different_splits(self):
        """Guards against the rng argument being ignored."""
        questions = make(single_chunk=60, multi_chunk=40)

        a_dev, _ = stratified_split(questions, 0.375, random.Random(1))
        b_dev, _ = stratified_split(questions, 0.375, random.Random(2))

        assert [ q.tag for q in a_dev ] != [ q.tag for q in b_dev ]

    
    def test_input_sequence_is_not_mutated(self):
        """The splitter shuffles its own buckets, never the caller's list."""
        questions = make(single_chunk=20, multi_chunk=10)
        before = [ q.tag for q in questions ]

        stratified_split(questions, 0.375, random.Random(42))

        assert [ q.tag for q in questions ] == before



class TestEdgeCases:

    def test_empty_input(self):
        assert stratified_split([], 0.375, random.Random(1)) == ([], []) 

    @pytest.mark.parametrize("n", [1,2,3,4,5])
    def test_tiny_inputs_do_not_crash(self, n):
        dev, test = stratified_split(make(single_chunk=n), 0.5, random.Random(1))
        assert len(dev) + len(test) == n

    def test_small_input_warns(self, caplog):
        with caplog.at_level("WARNING"):
            stratified_split(make(single_chunk=5), 0.5, random.Random(1))
        assert "unreliable" in caplog.text

    def test_one_question_goes_somewhere(self):
        dev, test = stratified_split(make(single_chunk=1), 0.5, random.Random(1))
        assert len(dev) + len(test) == 1


class TestAllocate:
    """
    Largest-remainder allocation. Tested directly because an off-by-one here
    silently biases the split, and the public function's assertions would
    not localise the fault.
    """

    def test_sums_to_target(self):
        alloc = _allocate({"a": 40, "b": 25, "c": 15, "d": 10, "e": 10 }, 38)
        assert sum(alloc.values()) == 38


    def test_proportional(self):
        alloc = _allocate({"a": 80, "b": 20}, 50)
        assert alloc == { "a": 40, "b": 10 }


    def test_never_exceeds_pool_capacity(self):
        """Asking for more of a type than exists must not over-allocate."""
        alloc = _allocate({ "a": 1, "b": 100 }, 50)
        assert alloc["a"] <= 1
        assert sum(alloc.values()) == 50


    def test_target_above_total_is_clamped(self):
        alloc = _allocate({ "a": 3, "b": 4}, 99)
        assert alloc == {"a": 3, "b": 4}


    def test_no_positional_bias(self):
        """
        round() + truncate dumped the rounding loss onto whichever key was
        last in the dict. Largest-remainder must not favour insertion order.
        """
        forward = _allocate({"a": 10, "b": 10, "c": 10}, 11)
        reverse = _allocate({"c": 10, "b": 10, "a": 10}, 11)
        assert sorted(forward.values()) == sorted(reverse.values()) == [3,4,4]


    @pytest.mark.parametrize("target", [0,-1,-100])
    def test_non_positive_target(self, target):
        assert _allocate({"a": 5, "b": 5}, target) == {"a": 0, "b": 0}

    def test_empty_pools(self):
        assert _allocate({}, 10) == {}

    def test_all_pools_empty(self):
        assert _allocate({"a": 0, "b": 0}, 10) == { "a": 0, "b": 0 }

    @pytest.mark.parametrize("seed", range(20))
    def test_property_sums_and_bounds(self, seed):
        """Random pools: allocation must sum to min(target, total) and never exceed any pool."""
        rng = random.Random(seed)
        counts = {f"t{i}": rng.randint(0, 50) for i in range(rng.randint(1, 6))}
        total = sum(counts.values())
        target = rng.randint(0, total+10)

        alloc = _allocate(counts, target)

        assert sum(alloc.values()) == min(target, total)
        for key, value in alloc.items():
            assert 0 <= value <= counts[key]

class TestRealEvaluationQuestion:
    """
    The other tests duck-type on .question_type. This one uses the real model
    so a field rename cannot pass silently.
    """

    @staticmethod
    def _question(qtype:str, i:int):
        return EvaluationQuestion(
            question=f"What is concept {i}?",
            ground_truth_answer=f"Concept {i} is a thing.",
            question_type=qtype,
            difficulty="medium",
            relevant_chunks=[RelevantChunk(chunk_id=f"doc_c{i}")],
            paper_ids=["doc"],
        )

    def test_splits_real_question(self):
        questions = (
            [self._question("single_chunk", i) for i in range(20)] 
            + [self._question("comparison", 100+i) for i in range(6)]
        )
        dev, test = stratified_split(questions, 0.5, random.Random(42))

        assert len(dev) + len(test) == 26
        assert sum(1 for q in test if q.question_type == "comparison") == 3
        assert sum(1 for q in dev if q.question_type == "comparison") == 3


    def test_question_ids_survive_the_split(self):
        questions = [ self._question("single_chunk", i) for i in range(10) ]
        original = { q.question_id for q in questions }

        dev,test = stratified_split(questions, 0.5, random.Random(1))

        assert { q.question_id for q in dev + test } == original
    
    
    
    

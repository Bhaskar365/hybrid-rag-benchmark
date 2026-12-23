

import pytest

from evaluation.metrics import dcg_at_k, ndcg_at_k, recall_at_k, reciprocal_rank


class TestRecallAtK:
    def test_perfect_recall(self):
        assert recall_at_k(["a", "b", "c"], {"a", "b"}, 3) == 1.0

    def test_partial_recall(self):
        assert recall_at_k(["a", "x", "y"], {"a", "b"}, 3) == 0.5

    def test_k_truncates(self):
        assert recall_at_k(["x", "a"], {"a"}, 1) == 0.0

    def test_empty_relevant_returns_zero(self):
        assert recall_at_k(["a"], set(), 5) == 0.0

    def test_duplicates_cannot_exceed_one(self):
        # a fusion retriever emitting duplicates must not inflate recall
        assert recall_at_k(["a", "a", "a"], {"a", "b"}, 3) == 0.5


class TestReciprocalRank:
    @pytest.mark.parametrize("retrieved,expected", [
        (["a", "x", "y"], 1.0),
        (["x", "a", "y"], 0.5),
        (["x", "y", "a"], 1 / 3),
        (["x", "y", "z"], 0.0),
    ])
    def test_rank_positions(self, retrieved, expected):
        assert reciprocal_rank(retrieved, {"a"}) == pytest.approx(expected)


class TestNdcgAtK:
    def test_perfect_ranking_is_one(self):
        relevance = {"a": 2, "b": 1}
        assert ndcg_at_k(["a", "b"], relevance, 2) == pytest.approx(1.0)

    def test_inverted_ranking_scores_lower(self):
        relevance = {"a": 2, "b": 1}
        assert ndcg_at_k(["b", "a"], relevance, 2) < 1.0

    def test_no_relevant_retrieved_is_zero(self):
        assert ndcg_at_k(["x", "y"], {"a": 2}, 2) == 0.0

    def test_never_exceeds_one(self):
        assert ndcg_at_k(["a", "a", "a"], {"a": 2}, 3) <= 1.0

    def test_discount_matches_formula(self):
        assert dcg_at_k(["a"], {"a": 2}, 1) == pytest.approx(2.0)

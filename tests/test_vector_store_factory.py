
"""
Tests for core/vector_store_factory.py and evaluation/llm_client.py.

Two tests here replace earlier versions that passed for the wrong reasons:

- test_rate_limiter_waits_for_min_interval replaces a wall-clock assertion
  (`assert elapsed >= 0.9` after a real time.sleep), which was flaky under CI
  load and made the suite a second slower for no coverage gain.

- test_generate_questions_retries_then_succeeds replaces a test that asserted
  invoke.call_count == 3 while describing "retry 3 times". The real path is
  2 retry attempts producing 3 calls across two different code paths.
"""

import time
from unittest.mock import Mock, patch

import pytest

import core.vector_store_factory as vsf
from core.vector_store_factory import VectorStoreFactory
from evaluation.exceptions import LLMError
from evaluation.llm_client import LLMClient, RateLimiter


@pytest.fixture(autouse=True)
def _clear_factory_cache():
    """setup_function() does not apply to methods inside test classes, so the
    original module-level hook never ran for TestRateLimiter/TestLLMClient."""
    VectorStoreFactory.clear_cache()
    yield
    VectorStoreFactory.clear_cache()

# ---------------------------------------------------------------------------
# VectorStoreFactory
# ---------------------------------------------------------------------------



@patch("core.vector_store_factory.HuggingFaceEmbeddings")
def test_faiss_factory_creation(_mock_emb):
    store = vsf.VectorStoreFactory.create(store_type="faiss")
    assert isinstance(store, vsf.FAISSVectorStore)

@patch("core.vector_store_factory.HuggingFaceEmbeddings")
@patch(
    "core.vector_store_factory.PineconeVectorStoreWrapper",
    side_effect=Exception("no creds"),
)

def test_pinecone_fallback(_mock_pc, _mock_emb):
    """store_type=pinecone with a failing init must degrade to FAISS."""
    store = vsf.VectorStoreFactory.create(store_type="pinecone")
    assert isinstance(store, vsf.FAISSVectorStore)

@patch("core.vector_store_factory.HuggingFaceEmbeddings")
def test_cache_returns_the_same_instance(_mock_emb):
    a = VectorStoreFactory.create(store_type="faiss")
    b = VectorStoreFactory.create(store_type="faiss")
    assert a is b

@pytest.mark.xfail(
    reason="VectorStoreFactory.create still builds HuggingFaceEmbeddings before "
           "checking its own cache. Flips to pass once the cache-key-first "
           "reordering is applied (scan.md H11).",
    strict=False,
)

@patch("core.vector_store_factory.HuggingFaceEmbeddings")
def test_cache_hit_does_not_build_an_embedding_model(mock_emb):
    """create() instantiates HuggingFaceEmbeddings before checking its own
    cache, so a cache hit still pays for model construction."""
    VectorStoreFactory.create(store_type="faiss")
    calls_after_first = mock_emb.call_count

    VectorStoreFactory.create(store_type="faiss")
    assert mock_emb.call_count == calls_after_first

# ---------------------------------------------------------------------------
# RateLimiter
# ---------------------------------------------------------------------------

class TestRateLimiter:

    def test_first_acquire_does_not_sleep(self, monkeypatch):
        slept = []
        monkeypatch.setattr(time, "sleep", slept.append)
        monkeypatch.setattr(time, "monotonic", lambda: 0.0)

        RateLimiter(requests_per_minute=60).acquire()
        assert slept == []

    def test_rate_limiter_waits_for_min_interval(self, monkeypatch):
        """No wall-clock dependency: assert on the requested sleep duration.

        requests_per_minute=60 -> min_interval 1.0s. The second acquire comes
        0.1s after the first, so it must request a 0.9s sleep.
        """
        slept = []
        monkeypatch.setattr(time, "sleep", slept.append)

        clock = iter([0.0, 0.0, 0.1, 0.1])
        monkeypatch.setattr(time, "monotonic", lambda: next(clock))

        limiter = RateLimiter(requests_per_minute=60)
        limiter.acquire()
        limiter.acquire()

        assert slept, "second acquire should have slept"
        assert abs(slept[0] - 0.9) < 1e-6, f"expected ~0.9s, got {slept[0]}"

    def test_no_sleep_when_interval_already_elapsed(self, monkeypatch):
        slept = []
        monkeypatch.setattr(time, "sleep", slept.append)

        clock = iter([0.0, 0.0, 5.0, 5.0])
        monkeypatch.setattr(time, "monotonic", lambda: next(clock))

        limiter = RateLimiter(requests_per_minute=60)
        limiter.acquire()
        limiter.acquire()

        assert slept == []

    def test_min_interval_derives_from_rpm(self):
        assert RateLimiter(requests_per_minute=30).min_interval == pytest.approx(2.0)
        assert RateLimiter(requests_per_minute=60).min_interval == pytest.approx(1.0)

# ---------------------------------------------------------------------------
# LLMClient
# ---------------------------------------------------------------------------

class TestLLMClient:

    @patch("evaluation.llm_client.SentenceTransformer")
    @patch("evaluation.llm_client.LLMFactory.create")
    def test_generate_questions_retries_then_succeeds(
        self, mock_create, _mock_st, tmp_path, monkeypatch
    ):
        """Pin the REAL call pattern, and keep logs/ out of the repo.

        with_structured_output returns the same mock, so the structured and
        raw clients are one object. Attempt 1: structured invoke raises ->
        _manual_parse invokes again -> also raises -> the retry decorator
        catches. Attempt 2: structured invoke succeeds.

        That is 3 invoke calls across 2 retry attempts via two different code
        paths - not "three retries", which is what the original test claimed.
        """
        monkeypatch.chdir(tmp_path)          # _save_llm_failure writes logs/

        mock_instance = Mock()
        mock_instance.with_structured_output.return_value = mock_instance
        mock_instance.invoke.side_effect = [
            Exception("Timeout"),            # attempt 1: structured
            Exception("Timeout"),            # attempt 1: manual-JSON fallback
            Mock(questions=[]),              # attempt 2: structured -> success
        ]
        mock_create.return_value = mock_instance

        result = LLMClient().generate_questions("system", "user")

        assert mock_instance.invoke.call_count == 3
        assert result is not None

    @patch("evaluation.llm_client.SentenceTransformer")
    @patch("evaluation.llm_client.LLMFactory.create")
    def test_generate_questions_raises_after_exhausting_retries(
        self, mock_create, _mock_st, tmp_path, monkeypatch
    ):

        monkeypatch.chdir(tmp_path)

        mock_instance = Mock()
        mock_instance.with_structured_output.return_value = mock_instance
        mock_instance.invoke.side_effect = Exception("Timeout")
        mock_create.return_value = mock_instance

        with pytest.raises(LLMError, match="Failed after"):
            LLMClient().generate_questions("system", "user")

    @patch("evaluation.llm_client.SentenceTransformer")
    @patch("evaluation.llm_client.LLMFactory.create")
    def test_embed_empty_list_returns_empty(self, _mock_create, _mock_st):
        """Must short-circuit before touching the embedding model."""
        assert LLMClient().embed([]) == []


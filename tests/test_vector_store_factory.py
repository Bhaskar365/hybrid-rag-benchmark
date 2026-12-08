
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
from unittest.mock import patch

import pytest

from core.vector_store_factory import FAISSVectorStore, VectorStoreFactory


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
    store = VectorStoreFactory.create(store_type="faiss")
    assert isinstance(store, FAISSVectorStore)


@patch("core.vector_store_factory.HuggingFaceEmbeddings")
@patch(
    "core.vector_store_factory.PineconeVectorStoreWrapper",
    side_effect=Exception("no creds")
)
def test_pinecone_fallback(_mock_pc, _mock_emb):
    """store_type=pinecone with a failing init must degrade to FAISS."""
    store = VectorStoreFactory.create(store_type="pinecone")
    assert isinstance(store, FAISSVectorStore)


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
# -------------------------------------------------------------

class TestRateLimiter:

    def test_first_acquire_does_not_sleep(self, monkeypatch):
        slept = []
        monkeypatch.setattr(time, "sleep", slept.append)



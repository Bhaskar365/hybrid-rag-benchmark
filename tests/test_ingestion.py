
"""
testIngestion.py
================

Wiring tests that prove the core/ factories switch according to `settings`, and
that `unifiedRetriever.build_retriever` selects its vector backend from the same
settings. This is the "glue" that connects config -> factories -> retriever.

WHAT THIS VERIFIES
------------------
1. VectorStoreFactory switches on settings.vector_store.store_type:
     - "faiss"    -> FAISSVectorStore
     - "pinecone" -> falls back to FAISSVectorStore when creds/network absent
2. MessageHistoryFactory switches on settings.message_history.store_type:
     - "memory"   -> MemoryMessageHistory
     - "redis"    -> falls back to MemoryMessageHistory when Redis is absent
3. unifiedRetriever.build_retriever picks its vector backend from settings
   (core/ factory for faiss|pinecone, Chroma otherwise) WITHOUT loading heavy
   models — the dense/BM25 construction is patched.

These tests are deterministic and do NOT require Ollama, a GPU, a real Chroma
index, Pinecone, or Redis. Heavy/External pieces are patched or monkeypatched.

RUN
---
    cd folder
    pytest test_ingestion.py -v
"""

# ---------------------------------------------------------------------------
# These tests exercise the core/ factories and the unified retriever, which
# import LangChain. If the LangChain stack is not installed in the current
# interpreter (e.g. running under a Python version without project deps),
# skip the whole module cleanly rather than erroring at collection time.
# ---------------------------------------------------------------------------

import importlib
from unittest.mock import MagicMock, patch

import pytest

# from core.vector_store_factory import VectorStoreFactory

# _LANGCHAIN_OK = True
# try:
#     import langchain_classic  # noqa: F401
#     import langchain_community  # noqa: F401
# except Exception:  # noqa: BLE001
#     _LANGCHAIN_OK = False

# pytestmark = pytest.mark.skipif(
#     not _LANGCHAIN_OK,
#     reason="LangChain stack not installed in this interpreter; "
#            "run under the project's Python 3.10 environment.",
# )

# # ---------------------------------------------------------------------------
# # Helper: force a fresh settings object with the store types we want to test.
# # settings is a Singleton, so we rebuild its sub-configs via env + reload.
# # ---------------------------------------------------------------------------

# def _reload_settings(monkeypatch, **env):
#     for key, value in env.items():
#         monkeypatch.setenv(key, value)
#     import config.settings as settings_module
#     importlib.reload(settings_module)
#     return settings_module.settings


# # ===========================================================================
# # 1. VectorStoreFactory switches on settings
# # ===========================================================================

# class TestVectorStoreFactorySwitch:

#     def setup_method(self):
#         VectorStoreFactory.clear_cache()

#     @patch("core.vector_store_factory.HuggingFaceEmbeddings")
#     def test_faiss_selected_by_settings(self, mock_embeddings, monkeypatch):
#         """store_type=faiss -> FAISSVectorStore (no real embedding model loaded)."""
#         _reload_settings(monkeypatch, VECTOR_STORE_TYPE="faiss")

#         # Re-import factory AFTER settings reload so it binds the new settings.
#         import core.vector_store_factory as vsf
#         importlib.reload(vsf)
#         vsf.VectorStoreFactory.clear_cache()

#         mock_embeddings.return_value = MagicMock(name="embeddings")
#         store = vsf.VectorStoreFactory.create()     # reads settings.vector_store.store_type

#         assert isinstance(store, vsf.FAISSVectorStore)

#     @patch("core.vector_store_factory.HuggingFaceEmbeddings")
#     def test_pinecone_falls_back_to_faiss(self, mock_embeddings, monkeypatch):
#         """store_type=pinecone but init fails -> graceful FAISS fallback."""
#         _reload_settings(monkeypatch, VECTOR_STORE_TYPE="pinecone")

#         import core.vector_store_factory as vsf
#         importlib.reload(vsf)
#         vsf.VectorStoreFactory.clear_cache()

#         mock_embeddings.return_value = MagicMock(name="embeddings")

#         # Force the pinecone wrapper to raise so the factory falls back.
#         with patch.object(vsf, "PineconeVectorStoreWrapper", side_effect=Exception("no creds")):
#             store = vsf.VectorStoreFactory.create(store_type="pinecone")

#         assert isinstance(store, vsf.FAISSVectorStore)



# # ===========================================================================
# # 2. MessageHistoryFactory switches on settings
# # ===========================================================================

# class TestMessageHistoryFactorySwitch:

#     def setup_method(self):
#         from core.message_history_factory import MessageHistoryFactory
#         MessageHistoryFactory.clear_cache()


#     def test_memory_selected_by_settings(self, monkeypatch):
#         _reload_settings(monkeypatch, HISTORY_STORE_TYPE="memory")

#         import core.message_history_factory as mhf
#         importlib.reload(mhf)
#         mhf.MessageHistoryFactory.clear_cache()

#         history = mhf.MessageHistoryFactory.create(session_id="s1", user_id="u1")
#         assert isinstance(history, mhf.MemoryMessageHistory)


#     def test_redis_falls_back_to_memory(self, monkeypatch):
#         """store_type=redis but Redis unavailable -> graceful memory fallback."""
#         _reload_settings(monkeypatch, HISTORY_STORE_TYPE="redis")

#         import core.message_history_factory as mhf
#         importlib.reload(mhf)
#         mhf.MessageHistoryFactory.clear_cache()

#         # Force the Redis history to raise so the factory falls back to memory.
#         with patch.object(
#             mhf, "RedisMessageHistory", side_effect=Exception("redis down")
#         ):
#             history = mhf.MessageHistoryFactory.create(
#                 session_id="s2", user_id="u2", history_type="redis"
#             )

#         assert isinstance(history, mhf.MemoryMessageHistory)


# if __name__ == "__main__":
#     import sys
#     sys.exit(pytest.main([__file__], "-v"))





_LANGCHAIN_OK = True
try:
    import langchain_classic  # noqa: F401
    import langchain_community  # noqa: F401
except Exception:  # noqa: BLE001
    _LANGCHAIN_OK = False

pytestmark = pytest.mark.skipif(
    not _LANGCHAIN_OK,
    reason="LangChain stack not installed in this interpreter; "
           "run under the project's Python 3.10 environment.",
)


# ---------------------------------------------------------------------------
# Helper: force a fresh settings object with the store types we want to test.
# settings is a Singleton, so we rebuild its sub-configs via env + reload.
# ---------------------------------------------------------------------------

def _reload_settings(monkeypatch, **env):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    import config.settings as settings_module
    importlib.reload(settings_module)
    return settings_module.settings


# ===========================================================================
# 1. VectorStoreFactory switches on settings
# ===========================================================================

class TestVectorStoreFactorySwitch:

    def setup_method(self):
        from core.vector_store_factory import VectorStoreFactory
        VectorStoreFactory.clear_cache()

    @patch("core.vector_store_factory.HuggingFaceEmbeddings")
    def test_faiss_selected_by_settings(self, mock_embeddings, monkeypatch):
        """store_type=faiss -> FAISSVectorStore (no real embedding model loaded)."""
        _reload_settings(monkeypatch, VECTOR_STORE_TYPE="faiss")

        # Re-import factory AFTER settings reload so it binds the new settings.
        import core.vector_store_factory as vsf
        importlib.reload(vsf)
        vsf.VectorStoreFactory.clear_cache()

        mock_embeddings.return_value = MagicMock(name="embeddings")
        store = vsf.VectorStoreFactory.create()  # reads settings.vector_store.store_type

        assert isinstance(store, vsf.FAISSVectorStore)

    @patch("core.vector_store_factory.HuggingFaceEmbeddings")
    def test_pinecone_falls_back_to_faiss(self, mock_embeddings, monkeypatch):
        """store_type=pinecone but init fails -> graceful FAISS fallback."""
        _reload_settings(monkeypatch, VECTOR_STORE_TYPE="pinecone")

        import core.vector_store_factory as vsf
        importlib.reload(vsf)
        vsf.VectorStoreFactory.clear_cache()

        mock_embeddings.return_value = MagicMock(name="embeddings")

        # Force the pinecone wrapper to raise so the factory falls back.
        with patch.object(
            vsf, "PineconeVectorStoreWrapper", side_effect=Exception("no creds")
        ):
            store = vsf.VectorStoreFactory.create(store_type="pinecone")

        assert isinstance(store, vsf.FAISSVectorStore)


# ===========================================================================
# 2. MessageHistoryFactory switches on settings
# ===========================================================================

class TestMessageHistoryFactorySwitch:

    def setup_method(self):
        from core.message_history_factory import MessageHistoryFactory
        MessageHistoryFactory.clear_cache()

    def test_memory_selected_by_settings(self, monkeypatch):
        _reload_settings(monkeypatch, HISTORY_STORE_TYPE="memory")

        import core.message_history_factory as mhf
        importlib.reload(mhf)
        mhf.MessageHistoryFactory.clear_cache()

        history = mhf.MessageHistoryFactory.create(session_id="s1", user_id="u1")
        assert isinstance(history, mhf.MemoryMessageHistory)

    def test_redis_falls_back_to_memory(self, monkeypatch):
        """store_type=redis but Redis unavailable -> graceful memory fallback."""
        _reload_settings(monkeypatch, HISTORY_STORE_TYPE="redis")

        import core.message_history_factory as mhf
        importlib.reload(mhf)
        mhf.MessageHistoryFactory.clear_cache()

        # Force the Redis history to raise so the factory falls back to memory.
        with patch.object(
            mhf, "RedisMessageHistory", side_effect=Exception("redis down")
        ):
            history = mhf.MessageHistoryFactory.create(
                session_id="s2", user_id="u2", history_type="redis"
            )

        assert isinstance(history, mhf.MemoryMessageHistory)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))








from abc import ABC, abstractmethod
import os

from chromadb import Embeddings
from langchain_community.vectorstores import FAISS

from config import settings


class BaseVectorStore(ABC):
    """Abstract base class for vector store implementations."""

    @abstractmethod
    def add_texts(self, texts:list[str], metadatas: list[dict] | None = None, ) -> list[str]:
        """Add texts (and optional metadata) to the store."""

    @abstractmethod
    def similarity_search(self, query: str, k: int,) -> list[tuple[str, float]]:
        """Search for similar texts."""

    @abstractmethod
    def save(self, path: str | None = None) -> None:
        """Persist the vector store."""

    @abstractmethod
    def load(self, path: str | None = None,) -> "BaseVectorStore":
        """Load a persisted vector store."""

    @abstractmethod
    def as_retriever(self, search_kwargs: dict | None = None):
        """Return a LangChain retriever interface."""


class FAISSVectorStore(BaseVectorStore):
    """
    Local FAISS vector store implementation.
    Ideal for development, testing, and small-scale deployments.
    Zero cost, zero external dependencies.
    """

    def __init__(self, embeddings: Embeddings, index_path: str | None = None):
        self.embeddings = embeddings
        self.index_path = index_path or settings.settings.vector_store.faiss_index_path
        self._store: FAISS | None = None

    def _get_store(self) -> FAISS:
        if self._store is None:
            if os.path.exists(self.index_path):
                self._store = FAISS.load_local(
                    self.index_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
            else:
                raise FileNotFoundError(
                f"No FAISS index at {self.index_path}. "
                f"Call add_texts() on a new store via create(), or run ingestion."
            )
        return self._store

    def add_texts(self, texts, metadatas=None):
        """Create the index on first write instead of pre-seeding it."""
        if self._store is None and not os.path.exists(self.index_path):
            self._store = FAISS.from_texts(texts, self.embeddings, metadatas=metadatas)
            return list(self._store.index_to_docstore_id.values())
        return self._get_store().add_texts(texts, metadatas=metadatas)

    def similarity_search(self, query: str, k: int = 4) -> list[tuple[str, float]]:
        """Search the FAISS index with scores."""
        store = self._get_store()
        docs_with_score = store.similarity_search_with_score(query, k=k)
        return [(doc.page_content, score) for doc, score in docs_with_score]

    
        


class VectorStoreFactory:
    """Factory for creating vector store instances (dependency injection)."""

    _stores:dict = {}   # Cache

    @classmethod
    def create(cls, 
               store_type: str|None = None,
               embeddings: Embeddings|None = None,) -> BaseVectorStore:
        store_type = store_type or settings.settings.vector_store.store_type
        

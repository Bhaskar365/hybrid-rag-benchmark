
from abc import ABC, abstractmethod

from chromadb import Embeddings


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
        
        


class VectorStoreFactory:
    """Factory for creating vector store instances (dependency injection)."""

    _stores:dict = {}   # Cache

    @classmethod
    def create(cls, 
               store_type: str|None = None,
               embeddings: Embeddings|None = None,) -> BaseVectorStore:

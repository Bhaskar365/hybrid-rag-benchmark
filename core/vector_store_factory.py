
import logging
import os
import time
from abc import ABC, abstractmethod

from chromadb import Embeddings
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from config.settings import settings

logger = logging.getLogger(__name__)

try:
    from langchain_pinecone import PineconeVectorStore
    from pinecone import Pinecone, ServerlessSpec
    PINECONE_AVAILABLE = True
except ImportError:
    PINECONE_AVAILABLE = False
    Pinecone = None
    PineconeVectorStore = None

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
        self.index_path = index_path or settings.vector_store.faiss_index_path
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


    def save(self, path: str|None=None) -> None:
        """Save the FAISS index to disk."""
        save_path = path or self.index_path
        directory = os.path.dirname(save_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._get_store().save_local(save_path)
        print(f"FAISS index saved to {save_path}")


    def load(self, path=None):
        """Load the FAISS index from disk."""
        load_path = path or self.index_path
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"No FAISS index at {load_path}")
        self._store = FAISS.load_local(load_path, self.embeddings, allow_dangerous_deserialization=True,)
        logger.info("FAISS index loaded from %s", load_path)
        return self


    def as_retriever(self, search_kwargs: dict|None=None):
        """Return the LangChain retriever interface."""
        return self._get_store().as_retriever(search_kwargs=search_kwargs)


class PineconeVectorStoreWrapper(BaseVectorStore):
    """Production Pinecone vector store implementation."""

    def __init__(self, embeddings: Embeddings):
        if not PINECONE_AVAILABLE:
            raise ImportError(
                "Pinecone packages not installed. "
                "Run: pip install pinecone-client langchain-pinecone"
            )

        self.embeddings = embeddings
        self.config = settings.vector_store
        self._pc: Pinecone | None = None
        self._index = None
        self._store: PineconeVectorStore | None = None
        self._initialize()

    def _initialize(self):
        """Initialize Pinecone connection and ensure index exists."""

        print("Initializing Pinecone Vector Store...")

        self._pc = Pinecone(
            api_key=self.config.pinecone_api_key,
            environment=self.config.pinecone_environment
        )

        existing_indexes = [ idx.name for idx in self._pc.list_indexes() ]

        if self.config.pinecone_index_name not in existing_indexes:
            print(f"Creating Pinecone index: {self.config.pinecone_index_name}")
            self._pc.create_index(
                name=self.config.pinecone_index_name,
                dimension=self.config.pinecone_dimension,
                metric=self.config.pinecone_metric,
                spec=ServerlessSpec(
                    cloud=self.config.pinecone_cloud,
                    region=self.config.pinecone_region
                )
            )

            while not self._pc.describe_index(self.config.pinecone_index_name).status["ready"]:
                time.sleep(1)
                print("Waiting for index to be ready...")

        self._index = self._pc.Index(self.config.pinecone_index_name)
        self._store = PineconeVectorStore(index=self._index, embedding=self.embeddings)
        print(f"Connected to Pinecone index: {self.config.pinecone_index_name}")

    def add_texts(self, texts: list[str], metadatas: list[dict] | None = None) -> list[str]:
        """Add texts to Pinecone."""
        return self._store.add_texts(texts, metadatas=metadatas)

    def similarity_search(self, query:str, k:int=4) -> list[tuple[str, float]]:
        """Search Pinecone with scores."""
        docs_with_scores = self._store.similarity_search_with_score(query, k=4)
        return [(doc.page_content, score) for doc, score in docs_with_scores]

    def load(self,path:str|None=None) -> "PineconeVectorStoreWrapper":
        """Re-initialize the connection (Pinecone is always cloud-loaded)."""
        self._initialize()
        return self

    def as_retriever(self, search_kwargs: dict | None = None):
        """Return LangChain retriever interface."""
        return self._store.as_retriever(search_kwargs=search_kwargs)

    def delete_all(self):
        """Delete all vectors from index (use with caution)."""
        self._index.delete(delete_all=True)
        print("All vectors deleted from Pinecone index")


class VectorStoreFactory:
    """Factory for creating vector store instances (dependency injection)."""

    _stores:dict = {}   # Cache

    @classmethod
    def create(cls,
               store_type: str|None = None,
               embeddings: Embeddings|None = None,) -> BaseVectorStore:
        store_type = store_type or settings.vector_store.store_type

        if embeddings is None:
            embeddings = HuggingFaceEmbeddings(
                model_name=settings.embedding.model_name,
                model_kwargs={ "device": settings.embedding.device }
            )
            emb_key = f"default::{settings.embedding.model_name}::{settings.embedding.device}"
        else:
            emb_key = getattr(embeddings, "model_name", None) or f"obj::{id(embeddings)}"

        cache_key = f"{store_type}_{emb_key}"
        if cache_key in cls._stores:
            return cls._stores[cache_key]

        if embeddings is None:
            embeddings = cls.get_embeddings()

        if store_type == "pinecone":
            try:
                store = PineconeVectorStoreWrapper(embeddings)
                cls._stores[cache_key] = store
                return store
            except Exception as e:
                print(f"Pinecone init failed: {e}; falling back to FAISS")
                store_type = "faiss"
                cache_key = f"faiss_{emb_key}"
                if cache_key in cls._stores:
                    return cls._stores[cache_key]

        store = FAISSVectorStore(embeddings)
        cls._stores[cache_key] = store
        return store

    @classmethod
    def get_embeddings(cls) -> Embeddings:
        """Get default embedding model."""
        return HuggingFaceEmbeddings(
            model_name=settings.embedding.model_name,
            model_kwargs={ "device": settings.embedding.device }
        )

    @classmethod
    def clear_cache(cls):
        """Clear the store cache (useful for testing)."""
        cls._stores.clear()



from ingestion.vectorstore import load_documents, load_vectorstore
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

import os
from dotenv import load_dotenv

load_dotenv()

CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL", "BAAI/bge-reranker-v2-m3")
VECTOR_K = 20
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "5"))

_db = None
_vector_retriever = None
_documents = None
_bm25_retriever = None
_hybrid_retriever = None
_cross_encoder = None
_reranker = None
_retriever = None


BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.5"))
DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.5"))


def get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = HuggingFaceCrossEncoder(model_name=CROSS_ENCODER_MODEL)
    return _cross_encoder


def get_reranker(top_n:int=RERANK_TOP_N):
    return CrossEncoderReranker(model=get_cross_encoder(), top_n=top_n)


def get_documents():
    """Pickled document corpus used to build the BM25 index."""
    global _documents
    if _documents is None:
        _documents = load_documents()
    return _documents


def get_db():
    """Chroma vector store, loaded once."""
    global _db
    if _db is None:
        _db = load_vectorstore()
    return _db


def get_vector_retriever():
    """Dense similarity retriever over Chroma."""
    global _vector_retriever
    if _vector_retriever is None:
        _vector_retriever = get_db().as_retriever(
            search_type="similarity",
            search_kwargs={ "k": VECTOR_K }
        )
    return _vector_retriever


def get_bm25_retriever():
    """Sparse BM25 retriever over the pickled corpus."""
    global _bm25_retriever
    if _bm25_retriever is None:
        _bm25_retriever = BM25Retriever.from_documents(
            get_documents(),
            k=VECTOR_K
        )
    return _bm25_retriever


def get_hybrid_retriever():
    """BM25 + dense ensemble via LangChain's weighted reciprocal rank fusion"""

    global _hybrid_retriever
    if _hybrid_retriever is None:
        _hybrid_retriever = EnsembleRetriever(
            retrievers=[ get_vector_retriever(), get_bm25_retriever() ],
            weights=[BM25_WEIGHT, DENSE_WEIGHT]
        )
    return _hybrid_retriever


def get_retriever():
    """Full pipeline: hybrid retrieval followed by cross-encoder rerank."""
    global _retriever
    if _retriever is None:
        _retriever = ContextualCompressionRetriever(
            base_compressor=get_reranker(top_n=RERANK_TOP_N),
            base_retriever=get_hybrid_retriever()
        )
    return _retriever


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


def get_retriever():
    """Full pipeline: hybrid retrieval followed by cross-encoder rerank."""
    global _retriever
    if _retriever is None:
        _retriever = ContextualCompressionRetriever(
            base_compressor=get_reranker(top_n=RERANK_TOP_N)
        )




import logging
from functools import cached_property

from langchain_classic.retrievers import ContextualCompressionRetriever

from evaluation.config import K_VALUES
from retrieval.retriever import (
    get_bm25_retriever,
    get_hybrid_retriever,
    get_reranker,
    get_retriever,
    get_vector_retriever,
)

logger = logging.getLogger(__name__)

MAX_K = max(K_VALUES)

class RetrieverAdapter:
    """Lazy load property"""

    @cached_property
    def vector_retriever(self):
        return get_vector_retriever()

    @cached_property
    def bm25_retriever(self):
        return get_bm25_retriever()

    @cached_property
    def rrf_retriever(self):
        return get_hybrid_retriever()

    @cached_property
    def cross_encoder_retriever(self):
        return ContextualCompressionRetriever(
            base_compressor=get_reranker(top_n=MAX_K),
            base_retriever=get_hybrid_retriever(),
        )

    @staticmethod
    def _extract_chunk_ids(docs, k):
        ids = [
            d.metadata['chunk_id']
            for d in docs
            if d.metadata.get('chunk_id')
        ]

        if len(ids) < len(docs):
            logger.warning("%d retrieved docs had no chunk_id", len(docs) - len(ids))
        return ids[:k]

    def vector_only(self, query, k=20):
        return self._extract_chunk_ids(self.vector_retriever.invoke(query), k)

    def bm25_only(self, query, k=20):
        return self._extract_chunk_ids(self.bm25_retriever.invoke(query), k)

    def rrf(self, query, k=20):
        return self._extract_chunk_ids(self.rrf_retriever.invoke(query), k)

    def cross_encoder(self, query, k=20):
        return self._extract_chunk_ids(self.cross_encoder_retriever.invoke(query), k)


if __name__ == "__main__":
    adapter = RetrieverAdapter()


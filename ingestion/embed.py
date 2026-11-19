

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from config.settings import settings


@lru_cache(maxsize=1)
def get_embedding():
    return HuggingFaceEmbeddings(
            model_name=settings.embedding.model_name,
            model_kwargs={ "device": settings.embedding.device },
            encode_kwargs={ "normalize_embeddings": True }
    )


import logging
import os
import pickle
import shutil
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma

from evaluation.chunk_loader import load_chunks
from evaluation.config import CHUNKS_FILE
from ingestion.embed import get_embedding

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("VECTOR_DB_PATH", PROJECT_ROOT / "vector_db"))


def _bm25_path() -> Path:
    raw = os.getenv("BM25_DOCUMENT_PATH") or "vector_db/documents.pkl"
    if not raw:
        raise ValueError("BM25_DOCUMENT_PATH is not set in .env or .pkl file does not exist")
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path



def create_vectorstore(documents, reset:bool=False):
    DB_PATH.mkdir(parents=True, exist_ok=True)

    ids = [d.metadata["chunk_id"] for d in documents]
    if len(set(ids)) != len(ids):
        dupes = [i for i,c in Counter(ids).items() if c > 1]
        raise ValueError(f"Duplicate chunk_ids would overwrite data: {dupes[:5]}")

    index_exists = (DB_PATH / "chroma.sqlite3").exists()

    if reset and index_exists:
        print(f"Deleting existing index at {DB_PATH}")
        shutil.rmtree(DB_PATH)
        DB_PATH.mkdir(parents=True, exist_ok=True)

    elif index_exists:
        existing = set(
            Chroma(persist_directory=str(DB_PATH),
                   embedding_function=get_embedding()).get(include=[])['ids']
        )
        stale = existing - set(ids)
        if stale:
            raise RuntimeError(
                f"{len(stale)} vectors in the index are not in the current corpus "
                f"(e.g. {sorted(stale)[:3]}). Upsert cannot remove them. "
                f"Re-run with --reset."
            )

    print(f"Saving {len(documents)} chunks")

    db = Chroma.from_documents(
        documents=documents,
        embedding=get_embedding(),
        ids=ids,
        persist_directory=str(DB_PATH),
        collection_metadata={"hnsw:space": "cosine"},
    )

    bm25_path = _bm25_path()
    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    with open(bm25_path, "wb") as f:
        pickle.dump(documents, f)

    print("Vector database created; BM25 corpus saved.")
    return db


def load_vectorstore():
    if not (DB_PATH / "chroma.sqlite3").exists():
        raise FileNotFoundError(
            f"No Chroma index at {DB_PATH}. Run: python -m ingestion.ingest"
        )
    db = Chroma(persist_directory=str(DB_PATH), embedding_function=get_embedding())
    if db._collection.count() == 0:
        raise RuntimeError(f"Chroma index at {DB_PATH} is empty.")
    return db



def load_documents():
    path = _bm25_path()
    if not path.exists():
        raise FileNotFoundError(f"BM25 corpus not found at {path}. Run ingestion.")
    with open(path, "rb") as f:
        return pickle.load(f)


def verify_corpus_consistency() -> None:
    """Chroma, documents.pkl and chunks.jsonl must agree on the chunk_id set.

    Chroma upserts and never deletes, so it drifts into a superset of the
    corpus and nothing else in the pipeline notices.
    """

    db_ids = set(load_vectorstore().get(include=[])['ids'])
    pkl_ids = { d.metadata["chunk_id"] for d in load_documents() }
    jsonl_ids = { c['chunk_id'] for c in load_chunks(CHUNKS_FILE) }

    if db_ids == pkl_ids == jsonl_ids:
        logger.info("Corpus consistent: %d chunks across all three stores", len(db_ids))
        return

    raise RuntimeError(
        f"Corpus divergence - chroma={len(db_ids)} pkl={len(pkl_ids)} "
        f"jsonl={len(jsonl_ids)}\n"
        f"  orphaned in chroma : {len(db_ids - jsonl_ids)}\n"
        f"  missing from chroma: {len(jsonl_ids - db_ids)}\n"
        f"Re-ingest with: python -m ingestion.ingest --reset"
    )


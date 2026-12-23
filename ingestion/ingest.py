

import argparse
import json
import logging
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredExcelLoader,
    UnstructuredWordDocumentLoader,
)

from ingestion.chunk import split_documents
from ingestion.vectorstore import create_vectorstore

logger = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
CHUNKS_FILE = PROJECT_ROOT / "data" / "chunks.jsonl"
EXCLUDE_NAMES = {"PAPERS.md", "README.md"}

def load_docs(folder=DOCS_DIR):

    docs = []
    configs = [
        ("**/*.pdf", PyPDFLoader),
        ("**/*.txt", TextLoader),
        ("**/*.md", TextLoader),
        ("**/*.docx", UnstructuredWordDocumentLoader),
        ("**/*.xlsx", UnstructuredExcelLoader)
    ]

    folder = Path(folder)
    failed = []

    for pattern, loader_cls in configs:
        for file_path in sorted(folder.glob(pattern)):
            if file_path.name in EXCLUDE_NAMES:
                continue
            try:
                loaded = loader_cls(str(file_path)).load()
            except Exception as e:
                failed.append((file_path.name, str(e)))
                logger.error("Skipping %s: %s", file_path.name, e)
                continue
            for doc in loaded:
                doc.metadata = _build_metadata(doc, file_path, folder)
            docs.extend(loaded)

    if failed:
        logger.warning("%d file(s) failed to load: %s", len(failed), [f for f, _ in failed])
    if not docs:
        raise RuntimeError(f"No documents loaded from {folder}")

    return docs


def make_document_id(relative_path: Path) -> str:
    """Path-aware so docs/a/paper.pdf and docs/b/paper.pdf do not collide.
    A collision produces identical chunk_ids, and create_vectorstore passes
    ids= to Chroma, so one document silently overwrites the other."""
    stem = "-".join(relative_path.with_suffix("").parts)
    return stem.lower().replace(" ", "-")



def _build_metadata(doc, file_path: Path, root: Path) -> dict:
    page = doc.metadata.get("page")
    rel = file_path.relative_to(root)
    return {
        "document_id": make_document_id(rel),
        "filename": file_path.name,
        "file_type": file_path.suffix.lower(),
        "page_number": (page + 1) if isinstance(page, int) else 1,
        "source": str(file_path),
    }

def save_chunks_jsonl(chunks):
    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        for chunk in chunks:
            record = {
                "chunk_id": chunk.metadata.get("chunk_id"),
                "document_id": chunk.metadata.get("document_id"),
                "filename": chunk.metadata.get("filename"),
                "file_type": chunk.metadata.get("file_type"),
                "page_number": chunk.metadata.get("page_number"),
                "source": chunk.metadata.get("source"),
                "text": (chunk.page_content
                         .replace("\u2028", "\n")
                         .replace("\u2029", "\n")),
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")



if __name__ == "__main__":

    logging.basicConfig(
              level=logging.INFO,
              format="%(asctime)s | %(levelname)s | %(message)s",
              )

    parser = argparse.ArgumentParser()
    parser.add_argument("--reset",
                        action="store_true",
                        help="Delete the existing index first. Without this, chunks "
                               "removed from a shortened document remain as stale vectors.")



    args = parser.parse_args()

    document = load_docs()
    chunks = split_documents(document)

    save_chunks_jsonl(chunks)
    create_vectorstore(chunks, reset=args.reset)

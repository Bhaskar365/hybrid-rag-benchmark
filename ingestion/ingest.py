

import argparse
import json
import logging
from pathlib import Path

from ingestion.vectorstore import create_vectorstore
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredExcelLoader
)


logger = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
CHUNKS_FILE = PROJECT_ROOT / "data" / "chunks.jsonl"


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
                "text": chunk.page_content,
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")



if __name__ == "__main__":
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

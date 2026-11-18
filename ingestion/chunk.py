
from collections import defaultdict
import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter


logger = logging.getLogger(__name__)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]
)


def split_documents(documents):
    chunks = splitter.split_documents(documents)
    counters = defaultdict(int)

    for chunk in chunks:
        document_id = chunk.metadata.get("document_id", "unknown")
        chunk_number = counters[document_id]
        chunk_id = f"{document_id}_c{chunk_number}"
        chunk.metadata['chunk_id'] = chunk_id
        counters[document_id] += 1

    return chunks


"""
Maximum recall the reranked path can ever reach.

The cross-encoder reorders the fused candidate set; it cannot add to it. So
the union's recall is an upper bound on reranked recall at any k.
"""


import argparse
from pathlib import Path

from evaluation.config import TEST_PATH
from evaluation.run_evaluation import load_dataset
from retrieval.retriever import VECTOR_K, get_hybrid_retriever


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=TEST_PATH)
    args = ap.parse_args()

    dataset = [ q for q in load_dataset(args.dataset) if q.answerable_from_context ]
    retriever = get_hybrid_retriever()

    hits = total = 0
    sizes = []

    for q in dataset:
        docs = retriever.invoke(q.question)
        ids = { d.metadata.get("chunk_id") for d in docs }
        rel = { c.chunk_id for c in q.relevant_chunks }
        hits += len(ids & rel)
        total += len(rel)
        sizes.append(len(docs))

    print(f"VECTOR_K          : {VECTOR_K}")
    print(f"candidates/query  : min={min(sizes)} mean={sum(sizes)/len(sizes):.1f} max={max(sizes)}")
    print(f"union recall      : {hits/total:.4f}   <- ceiling for reranked recall")
    print(f"questions         : {len(dataset)}")

if __name__ == "__main__":
    main()



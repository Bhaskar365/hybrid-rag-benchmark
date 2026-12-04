
import argparse
from pathlib import Path




from evaluation.config import K_VALUES, RESULTS_DIR, TEST_PATH
from evaluation.run_evaluation import load_dataset
from ingestion.vectorstore import verify_corpus_consistency

def parse_args():
    parser = argparse.ArgumentParser(description="Score retrievers with Recall@k / nDCG@k / MRR. No LLM required.")

    parser.add_argument(
        "--dataset",
        type=Path,
        default=TEST_PATH,
        help=f"Eval JSONL to score (default: {TEST_PATH})"
    )

    parser.add_argument(
        "--limit",
        "-n",
        type=int,
        default=None,
        help="Score only the first N questions. Use a small value (5-10) for a smoke test.",
    )

    parser.add_argument(
        "--retrievers",
        "-r",
        default="all",
        help=(
            "Comma-separated subset of: dense,bm25,hybrid,hybrid_reranked. "
            "Default 'all'. 'dense,bm25' avoids downloading the 1.3 GB "
            "cross-encoder."
        )
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=RESULTS_DIR,
        help=f"Output directory (default: {RESULTS_DIR})",
    )

    parser.add_argument(
        "--tag",
        default="",
        help="Suffix for output filenames, e.g. --tag smoke -> dense_results_smoke.json",
    )

    return parser.parse_args()

def main():
    args = parse_args()
    
    verify_corpus_consistency()

    if not args.dataset.exists():
        raise FileNotFoundError(
            f"{args.dataset} not found. Run the dataset builder "
            f"(scripts/generate_dataset.py) first, or pass --dataset."
        )

    dataset = load_dataset(args.dataset)
    total = len(dataset)

    if args.limit is not None:
        dataset = dataset[: args.limit]

    answerable = sum(1 for q in dataset if q.answerable_from_dataset)

    
    print(f"Dataset:    {args.dataset}")
    print(f"Questions:  {len(dataset)} of {total}")
    print(f"Scored: {answerable} answerable"
         f"({len(dataset) - answerable} unanswerable, excluded from)"
         f"retrieval metrics)")
    print(f"K_VALUES:   {K_VALUES}")

    adapter = RetrieverAdapter()

    

if __name__ == "__main__":
    main()



import argparse
import json
from pathlib import Path
import time

from evaluation.config import K_VALUES, RESULTS_DIR, TEST_PATH
from evaluation.retriever_adapter import RetrieverAdapter
from evaluation.run_evaluation import aggregate, evaluate, load_dataset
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

    available = {
        "dense": adapter.vector_only,
        "bm25": adapter.bm25_only,
        "hybrid": adapter.rrf,
        "hybrid_reranked": adapter.cross_encoder
    }

    if args.retrievers == "all":
        selected = available
    else:
        names = [ n.strip() for n in args.retrievers.split(",") if n.strip() ]
        unknown = [ n for n in names if n not in available ]
        if unknown:
            raise SystemExit(f"Unknown retriever(s): {unknown}. "
                             f"Choose from list {list(available)}")

        selected = { n:available[n] for n in names }

    print(f"Retrievers: {list(selected)}\n")

    suffix = f"_{args.tag}" if args.tag else ""
    comparison = {}

    for name, retriever in selected.items():
        print(f"========== {name} ==========")
        started = time.perf_counter()

        results = evaluate(dataset, retriever)
        summary = aggregate(results)

        elapsed = time.perf_counter() - started
        scored = len(results)

        summary["n_questions"] = scored
        summary["n_loaded"] = len(dataset)
        summary["n_excluded_unanswerable"] = len(dataset) - scored
        summary["seconds"] = round(elapsed, 2)
        summary["seconds_per_question"] = round(elapsed / max(1, scored), 3)

        returned = [len(r["retrieved"]) for r in results]
        summary["min_returned"] = min(returned) if returned else 0
        summary["max_returned"] = max(returned) if returned else 0
        if summary["max_returned"] < max(K_VALUES):
            print(
                f"  WARNING: returned at most {summary['max_returned']} docs "
                f"but K_VALUES goes to {max(K_VALUES)}. Metrics above "
                f"k={summary['max_returned']} are capped by configuration."
            )

        comparison[name] = summary
        save_json(results, args.out / f"{name}_results{suffix}.json")
        print(json.dumps(summary, indent=2))
        print()

    save_json(comparison, args.out / f"{name}_results{suffix}.json")
    print(f"Wrote {args.out / f'comparison{suffix}.json'}")


def save_json(data,path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)

if __name__ == "__main__":
    main()


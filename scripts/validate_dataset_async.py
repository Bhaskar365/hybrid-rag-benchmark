"""
Async counterpart to validate_dataset.py.

Runs validation in parallel against OpenRouter via AsyncLLMClient. Semaphore
+ rate limiter keep concurrency inside the free-tier quota. The sync caller
in validate_dataset.py is unchanged; this script is additive.

Usage:
    python -m scripts.validate_dataset_async
    python -m scripts.validate_dataset_async --concurrency 5 --rpm 20
    python -m scripts.validate_dataset_async --benchmark

Env (`.env`):
    LLM_PROVIDER=openrouter
    OPENROUTER_API_KEY=sk-or-v1-...
    GENERATION_MODEL=meta-llama/llama-3.3-70b-instruct:free
    CRITIC_MODEL=meta-llama/llama-3.3-70b-instruct:free
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path
import sys
import time

from evaluation.chunk_loader import build_chunk_lookup, load_chunks
from evaluation.config import CHUNKS_FILE, GENERATED_DIR, LLM_REQUESTS_PER_MINUTE
from evaluation.dataset_builder import DatasetBuilder
from evaluation.llm_client_async import AsyncLLMClient
from evaluation.schemas import EvaluationQuestion

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger(__name__)


def load_questions(path: Path) -> list[EvaluationQuestion]:
    questions: list[EvaluationQuestion] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            questions.append(EvaluationQuestion.model_validate(json.loads(line)))
    return questions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Async validate RAG dataset")
    
    parser.add_argument(
        "--input",
        type=Path,
        default=GENERATED_DIR / "raw_questions.jsonl",
        help="Input JSONL of raw questions.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=GENERATED_DIR / "validated_questions.jsonl",
        help="Output JSONL for validated-only questions.",
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="Max concurrent LLM calls (semaphore).",
    )

    parser.add_argument(
        "--rpm",
        type=int,
        default=LLM_REQUESTS_PER_MINUTE,
        help="Requests per minute budget (rate limiter)."
    )

    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Also run the sync validator and print a wall-clock comparison.",
    )

    parser.add_argument("--verbose", "-v", action="store_true")
    return parser.parse_args()


async def run_async(questions: list[EvaluationQuestion], chunk_lookup: dict, concurrency: int, rpm: int) -> list[tuple]:
    client = AsyncLLMClient(max_concurrency=concurrency, requests_per_minute=rpm)
    return await client.validate_batch(questions, chunk_lookup)


def run_sync(questions: list[EvaluationQuestion], chunk_lookup: dict) -> list[tuple]:
    builder = DatasetBuilder()
    return builder.validator.validate_batch(questions, chunk_lookup)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)]
    )

    chunks = load_chunks(CHUNKS_FILE)
    chunk_lookup = build_chunk_lookup(chunks)
    questions = load_questions(args.input)

    logger.info(
        "Loaded %d chunks, %d questions. concurrency=%d rpm=%d",
        len(chunks),
        len(questions),
        args.concurrency,
        args.rpm,
    )

    # ------------------------------------------------------------------
    # Async run
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    results = asyncio.run(
        run_async(questions, chunk_lookup, args.concurrency, args.rpm)
    )
    async_elapsed = time.perf_counter() - t0

    valid = [ q for q, _c, ok in results if ok ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    DatasetBuilder.save_jsonl(valid, args.output)

    logger.info("async: %d/%d valid in %.2fs", len(valid), len(questions), async_elapsed)

    for q, critique, is_valid in results[:3]:
        logger.info("  %s | %.2f | %s", is_valid, critique.quality_score, critique.reason)


    if args.benchmark:
        logger.info("benchmark: running sync validator for comparison...")
        t0 = time.perf_counter()
        sync_results = run_sync(questions, chunk_lookup)
        sync_elapsed = time.perf_counter() - t0
        sync_valid = sum(1 for _, _, ok in sync_results if ok)

        speedup = sync_elapsed / async_elapsed if async_elapsed > 0 else float("inf")
        print()
        print("=" * 60)
        print(f"{'Mode':<10}{'Valid':>8}{'Total':>8}{'Wall-clock':>15}")
        print("-" * 60)
        print(f"{'sync':<10}{sync_valid:>8}{len(questions):>8}{sync_elapsed:>12.2f}s")
        print(f"{'async':<10}{len(valid):>8}{len(questions):>8}{async_elapsed:>12.2f}s")
        print("-" * 60)
        print(f"speedup:   {speedup:.2f}x")
        print("=" * 60)


if __name__ == "__main__":
    main()




import argparse
import logging
import sys

from evaluation.chunk_loader import load_chunks
from evaluation.config import CHUNKS_FILE, TARGET_QUESTIONS, GenerationConfig
from evaluation.dataset_builder import DatasetBuilder

def setup_logging(verbose:bool=False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level,
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout)]
                        )

def parse_args():
    parser = argparse.ArgumentParser(description="Generate RAG evaluation dataset")

    parser.add_argument(
        "--target","-t",
        type=int,
        default=TARGET_QUESTIONS,
        help=f"Target number of questions (default: {TARGET_QUESTIONS})"
    )

    parser.add_argument(
        "--chunks","-c",
        type=str,
        default=str(CHUNKS_FILE),
        help="Path to chunks JSONL file"
    )

    parser.add_argument(
        "--resume", "-r",
        action="store_true",
        help="Resume from latest checkpoint"
    )

    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Disable checkpointing"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )

    return parser.parse_args()

def main():

    args = parse_args()
    setup_logging(args.verbose)

    logger = logging.getLogger(__name__)
    logger.info(f"Loading chunks from {args.chunks}...")

    try:
        chunks = load_chunks(args.chunks)
        logger.info(f"Loaded {len(chunks)} chunks")

    except Exception as e:
        logger.error(f"Failed to load chunks: {e}")
        sys.exit(1)

    if len(chunks) == 0:
        logger.error("No chunks loaded!")
        sys.exit(1)

    config = GenerationConfig(target_questions=args.target, enable_checkpointing=not args.no_checkpoint)
    logger.info(f"Configuration: {config}")
    builder = DatasetBuilder(config=config, seed=args.seed)

    try:
        dev_set, test_set = builder.build(chunks=chunks, resume_from_checkpoint=args.resume)

        logger.info(f"Dev set: {len(dev_set)} questions")
        logger.info(f"Test set: {len(test_set)} questions")

    except KeyboardInterrupt:
        logger.info("\nInterrupted by user. Progress saved to checkpoint.")
        sys.exit(0)

    except Exception as e:
        logger.exception("Generation failed")
        sys.exit(1)
    

if __name__ == "__main__":
    main()


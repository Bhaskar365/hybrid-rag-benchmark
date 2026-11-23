
import os

from pathlib import Path
from dotenv import load_dotenv
from dataclasses import dataclass

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(PROJECT_ROOT / "data")
CHUNKS_FILE = Path(DATA_DIR / "chunks.jsonl")
EVAL_DIR = Path(DATA_DIR / "evaluation")
GENERATED_DIR = EVAL_DIR / "generated"
FINAL_DIR = EVAL_DIR / "final"
RESULTS_DIR = EVAL_DIR / "results"
DEV_FILENAME = "eval_dev.jsonl"
TEST_FILENAME = "eval_test.jsonl"
DEV_PATH = FINAL_DIR / DEV_FILENAME
TEST_PATH = FINAL_DIR / TEST_FILENAME
GENERATION_MODEL = "llama3.2:3b"
CRITIC_MODEL     = "llama3.2:3b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Generation Parameters
TARGET_QUESTIONS = 400
GENERATION_BATCH_SIZE = 3
OVER_GENERATION_FACTOR = 5.0
MAX_GENERATION_ATTEMPTS = 2000
VALIDATION_BATCH_SIZE = 1

# Rate limiting
LLM_REQUESTS_PER_MINUTE = 30
LLM_RETRY_ATTEMPTS = 3
LLM_RETRY_DELAY_SECONDS = 2.0

# Quality Threshold
SEMANTIC_DUPLICATE_THRESHOLD = 0.90
MIN_QUALITY_SCORE = 0.60

QUESTION_DISTRIBUTION = {
    "single_chunk": 0.40,
    "multi_chunk": 0.25,
    "conceptual": 0.15,
    "comparison": 0.10,
    "reasoning": 0.10,
}

# data split
DEV_FRACTION = 0.625
TEST_FRACTION = 0.375

K_VALUES = [1,3,5,10]

CHECKPOINT_INTERVAL = 50
ENABLE_CHECKPOINTING = True

USE_BLIND_ANSWER_CHECK = True
ANSWER_AGREEMENT_THRESHOLD = 0.45

def ensure_dirs() -> None:
    for directory in (GENERATED_DIR, FINAL_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

try:
    ensure_dirs()
except OSError as e:
    import warnings

    warnings.warn(
        f"Could not create output directories under {EVAL_DIR}: {e}. "
        f"Set RAG_OUTPUT_DIR to a writable path.",
        RuntimeWarning,
        stacklevel=2,
    )


@dataclass(frozen=True)
class GenerationConfig:

    target_questions: int = TARGET_QUESTIONS
    over_generation_factor: float = OVER_GENERATION_FACTOR
    max_attempts: int = MAX_GENERATION_ATTEMPTS
    batch_size: int = GENERATION_BATCH_SIZE
    min_quality_score: float = MIN_QUALITY_SCORE
    checkpoint_interval: int = CHECKPOINT_INTERVAL
    enable_checkpointing: bool = ENABLE_CHECKPOINTING
    semantic_duplicate_threshold: float = SEMANTIC_DUPLICATE_THRESHOLD




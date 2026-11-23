
from collections import Counter, defaultdict
import logging
import math
import random
from typing import Callable

from evaluation.checkpoint_manager import CheckpointManager
from evaluation.chunk_sampler import ChunkSampler
from evaluation.config import GenerationConfig
from evaluation.deduplicator import QuestionDuplicator
from evaluation.llm_client import LLMClient
from evaluation.question_generator import QuestionGenerator
from evaluation.question_validator import QuestionValidator
from evaluation.schemas import EvaluationQuestion, GenerationMetrics

logger = logging.getLogger(__name__)

UNANSWERABLE_FRACTION = 0.10
MULTI_SOURCE_TYPES = {"multi_chunk", "comparison", "reasoning"}


def _distribute(distribution: dict[str, float], n:int) -> list[str]:
    if n <=0 or not distribution:
        return []

    exact = { key: n * ratio for key,ratio in distribution.items() }
    alloc = { key: int(math.floor(value)) for key, value in exact.items() }
    remainder = n - sum(alloc.values())
    order = sorted(distribution, key=lambda k: exact[k] - alloc[k], reverse=True)

    for i in range(remainder):
        alloc[order[i % len(order)]] += 1

    return [key for key, count in alloc.items() for _ in range(count)]


class ProgressCallback:
    def __init__(self):
        self._callbacks: list[Callable] = []

    def register(self, callback: Callable):
        self._callbacks.append(callback)

    def notify(self, **kwargs):
        for callback in self._callbacks:
            try:
                callback(**kwargs)
            except Exception as e:
                logger.error(f"Callback notification error: {e}")


class DatasetBuilder:
    def __init__(self, config: GenerationConfig|None = None, seed:int|None=42, validate_inline:bool=False):
        self._llm = LLMClient()
        self.config = config or GenerationConfig()
        self._seed = seed
        self._rng = random.Random(seed)
        self._validate_inline = validate_inline

        self.sampler = ChunkSampler(seed=seed)
        self.generator = QuestionGenerator(llm=self._llm)
        self.validator = QuestionValidator(llm=self._llm)
        self.deduplicator = QuestionDuplicator(semantic_threshold=self.config.semantic_duplicate_threshold, seed=seed, llm=self._llm)
        self.checkpoint_manager = CheckpointManager()
        self.metrics = GenerationMetrics()
        self.progress = ProgressCallback()
        self._chunk_lookup: dict[str, dict[str, any]] = {}
        self._accepted_counts: dict[str, int] = defaultdict(int)
        self._prefilter_reasons: Counter = Counter()

    def verify_multi_source(self, questions, chunk_lookup):

        targets = [ q for q in questions if len(q.relevant_chunks) > 1 ]
        if not targets:
            return questions

        logger.info("Verifying %d multi-source questions require every chunk", len(targets))

        for question in targets:
            sufficient = [
                item.chunk_id
                for item in question.relevant_chunks
                if (chunk:=chunk_lookup.get(item.chunk_id))
                and self.validator.answerable_from_single_chunk(question, chunk)
            ]

            if not sufficient:
                continue

            keep = sufficient[0]
            original_type = question.question_type
            question.relevant_chunks = [
                item for item in question.relevant_chunks if item.chunk_id == keep
            ]

            if question.question_type in MULTI_SOURCE_TYPES:
                question.question_type = "single_chunk"

            question.generation_metadata["multi_source_verification"] = {
                "single_chunk_sufficient": sufficient,
                "demoted_from": original_type,
                "pruned_to": keep
            }

            self.metrics.total_multi_source_demoted += 1

        logger.info("Demoted/pruned %d questions", self.metrics.total_multi_source_demoted)
        return questions


    def build(self, chunks, resume_from_checkpoint:bool = True):

        logger.info("Starting dataset generation with config: %s", self.config)

        self._chunk_lookup = {
            c["chunk_id"]: c for c in chunks if "chunk_id" in c
        }

        logger.info("Chunk lookup contains %d chunks", len(self._chunk_lookup))

        raw_questions: list[EvaluationQuestion] = []

        if resume_from_checkpoint:
            try:
                checkpoint = self.checkpoint_manager.load()


    




    



import hashlib
import logging
import random
import re
from typing import Set

from evaluation.llm_client import LLMClient
from evaluation.schemas import EvaluationQuestion


logger = logging.getLogger(__name__)

class QuestionDuplicator:
    def __init__(self, semantic_threshold:float=0.90, seed: int|None=None, llm: LLMClient|None=None):
        self.semantic_threshold = semantic_threshold
        self._rng = random.Random(seed)
        self.llm = llm or LLMClient()


    @staticmethod
    def normalized_question(question:str) -> str:
        question = question.lower()
        question = re.sub(r"\s+", " ", question)
        question = re.sub(r"[^\w\s]", "", question)
        return question.strip()


    def exact_duplicate(self, questions: list[EvaluationQuestion]) -> list[EvaluationQuestion]:
        seen: Set[str] = set()
        unique = []

        for question in questions:
            normalized = self.normalized_question(question.question)
            hash_key = hashlib.md5(normalized.encode()).hexdigest()

            if hash_key is not seen:
                seen.add(hash_key)
                unique.append(question)

        removed = len(questions) - len(unique)

        if removed > 0:
            logger.info(f"Removed {removed} exact duplicates")

        return unique


    def semantic_deduplicate(self, questions: list[EvaluationQuestion], batch_size:int=100) -> list[EvaluationQuestion]:
        if len(questions) <= 1:
            return questions

        logger.info(f"Computing embeddings for {len(questions)} questions...")

        texts = [q.question for q in questions]
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            embeddings = self.llm


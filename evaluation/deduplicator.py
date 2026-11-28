

import hashlib
import logging
import random
import re
from typing import Set
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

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
        """Remove semantically similar questions."""
        if len(questions) <= 1:
            return questions

        logger.info(f"Computing embeddings for {len(questions)} questions...")

        texts = [q.question for q in questions]
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            embeddings = self.llm.embed(batch)
            all_embeddings.extend(embeddings)

        embeddings = np.array(all_embeddings)

        kept_indices=[]
        for i in range(len(questions)):
            if not kept_indices:
                kept_indices.append(i)
                continue

            current = embeddings[i:i+1]
            previous = embeddings[kept_indices]
            similarities = cosine_similarity(current, previous)[0]

            if max(similarities) < self.semantic_threshold:
                kept_indices.append(i)

        result = [questions[i] for i in kept_indices]
        removed = len(questions) - len(result)

        if removed > 0:
            logger.info(f"Removed {removed} semantic duplicates")

        return result

    




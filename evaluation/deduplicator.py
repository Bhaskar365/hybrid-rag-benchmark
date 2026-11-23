

import random

from evaluation.llm_client import LLMClient


class QuestionDuplicator:
    def __init__(self, semantic_threshold:float=0.90, seed: int|None=None, llm: LLMClient|None=None):
        self.semantic_threshold = semantic_threshold
        self._rng = random.Random(seed)
        self.llm = llm or LLMClient()

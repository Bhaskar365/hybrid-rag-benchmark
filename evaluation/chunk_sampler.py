

import random


class ChunkSampler:
    def __init__(self, seed: int|None=None):
        self._rng = random.Random(seed)
        self._paper_cache_by_input: dict[int, tuple[list[dict[str, any]], dict[str, list[dict[str, any]]]]] = {}
        self._paper_cache: tuple[int, dict[str, list[dict[str, any]]]] | None = None
        self._filtered = False

    def group_by_paper(self, chunks: list[dict[str, any]]) -> dict[str, list[dict[str, any]]]:
        fingerprint = (len(chunks), id(chunks))
        if self._paper_cache and self._paper_cache[0] == fingerprint:
            return self._paper_cache[1]

    

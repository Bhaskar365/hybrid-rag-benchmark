

from collections import defaultdict
import logging
import random

logger = logging.getLogger(__name__)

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

        key = id(chunks)
        cached = self._paper_cache_by_input.get(key)

        if cached is not None and cached[0] is chunks:
            return cached[1]

        groups: dict[str, list[dict[str, any]]] = defaultdict(list)

        for chunk in chunks:
            doc_id = chunk.get("document_id")
            if doc_id:
                groups[doc_id].append(chunk)

        result = dict(groups)
        self._paper_cache = (fingerprint, result)
        self._paper_cache_by_input[key] = (chunks, result)
        return result


    def sample_single_chunks(self, chunks: list[dict[str, any]], n:int, exclude_ids: set|None = None) -> list[dict[str, any]]:

        chunks = self._usable(chunks)

        if not chunks:
            logger.warning("No chunks available for sampling")
            return []    

        exclude_ids = exclude_ids or set()

        available = [c for c in chunks if c.get("chunk_id") and c["chunk_id"] not in exclude_ids]

        if len(available) < n:
            logger.warning(
                f"Requested {n} chunks but only {len(available)} available "
                f"({len(exclude_ids)} excluded)"
            )

            self._rng.shuffle(available)
            return available

        return self._rng.sample(available, n)
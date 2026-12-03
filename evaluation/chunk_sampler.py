

from collections import defaultdict
import logging
import random

from evaluation.chunk_quality import filter_source_chunks

logger = logging.getLogger(__name__)

class ChunkSampler:
    def __init__(self, seed: int|None=None):
        self._rng = random.Random(seed)
        self._paper_cache_by_input: dict[int, tuple[list[dict[str, any]], dict[str, list[dict[str, any]]]]] = {}
        self._paper_cache: tuple[int, dict[str, list[dict[str, any]]]] | None = None
        self._filtered = False

    
    def group_by_paper(self, chunks: list[dict[str, any]]) -> dict[str, list[dict[str, any]]]:
        """ Group chunks by document_id, cached per input list. """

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


    def sample_multi_chunk_groups(self, 
                                   chunks: list[dict[str, any]], 
                                   n:int, 
                                   group_size:int=2, prefer_contagious:bool=True) -> list[list[dict[str,any]]]:
        
        """Sample n groups of chunks from the same paper."""

        chunks = self._usable(chunks)
        by_paper = self.group_by_paper(chunks)

        for paper_id in by_paper:
            by_paper[paper_id].sort(
                key=lambda c: (
                    c.get("page_number", 0),
                    c.get("chunk_id", "")
                )
            )

        eligible = [
            paper_chunks
            for paper_chunks in by_paper.values()
            if len(paper_chunks) >= group_size
        ]
        
        if not eligible:
            logger.warning(f"No papers with >= {group_size} chunks found")
            return []

        groups: list[list[dict[str, any]]] = []
        max_attempts = n * 10
        attempts = 0

        while len(groups) < n and attempts < max_attempts:
            attempts += 1
            paper_chunks = self._rng.choice(eligible)

            if prefer_contagious:
                max_start = max(0, len(paper_chunks) - group_size)
                start = self._rng.randint(0, max_start)
                group = paper_chunks[start:start + group_size]
            else:
                group = self._rng.sample(paper_chunks, group_size)

            if not group:
                continue

            group_key = tuple(sorted(chunk["chunk_id"] for chunk in group))

            existing_keys = {
                tuple(sorted(chunk["chunk_id"] for chunk in existing_group))
                for existing_group in groups
            }

            if group_key not in existing_keys:
                groups.append(group)

        if len(groups) < n:
            logger.warning(f"Only generated {len(groups)} of {n} requested groups")

        return groups

    def _usable(self, chunks):
        """Reference lists and table dumps make unanswerable questions."""

        usable, reasons = filter_source_chunks(chunks)
        if not self._filtered:
            logger.info("Source filter: %d/%d chunks usable as sources %s", len(usable), len(chunks), reasons or "")
            self._filtered = True

        return usable
        

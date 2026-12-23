
import math


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = set(_dedupe(retrieved)[:k]) & set(relevant)
    return len(hits) / len(relevant)



def _dedupe(retrieved: list[str]) -> list[str]:
    """Preserve rank order, drop repeats. Fusion retrievers can emit duplicates."""
    seen, out = set(), []
    for cid in retrieved:
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out



def ndcg_at_k(retrieved: list[str], relevance: dict[str, int], k: int,) -> float:

    actual = dcg_at_k(retrieved, relevance, k)
    ideal_relevances = sorted(relevance.values(), reverse=True)

    ideal = 0.0

    for index, rel in enumerate(ideal_relevances[:k]):
        ideal += rel/ math.log2(index + 2)

    if ideal == 0:
        return 0.0

    result = actual / ideal if ideal > 0 else 0.0
    return min(result, 1.0)



def dcg_at_k(retrieved: list[str], relevance: dict[str, int], k: int) -> float:
    score = 0.0
    for index, chunk_id in enumerate(_dedupe(retrieved)[:k]):
        score += relevance.get(chunk_id, 0) / math.log2(index + 2)
    return score


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for rank, chunk_id in enumerate(_dedupe(retrieved), start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0



def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> int:
    return int(any(cid in relevant for cid in _dedupe(retrieved)[:k]))

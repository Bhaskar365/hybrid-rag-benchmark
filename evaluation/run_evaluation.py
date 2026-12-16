
from collections import defaultdict

from evaluation.config import K_VALUES
from evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from evaluation.schemas import EvaluationQuestion


def load_dataset(path) -> list[EvaluationQuestion]:
    with open(path, encoding="utf-8") as f:
        return [
            EvaluationQuestion.model_validate_json(line)
            for line in f if line.strip()
        ]


def evaluate(dataset, retriever):
    all_results = []
    max_k = max(K_VALUES)

    answerable = [ q for q in dataset if q.answerable_from_context ]
    excluded = len(dataset) - len(answerable)
    if excluded:
        print(f"Excluding {excluded} unanswerable question(s); scoring"
              f"{len(answerable)} of {len(dataset)}")

    dataset = answerable
    for index, item in enumerate(dataset):
        retrieved = retriever(item.question, max_k)

        relevant = {c.chunk_id for c in item.relevant_chunks}
        relevance_map = { c.chunk_id: (2 if c.relevance == "primary" else 1) for c in item.relevant_chunks }

        result = {
            "question_id": item.question_id,
            "retrieved": retrieved,
            "relevant": sorted(relevant),
        }

        for k in K_VALUES:
            result[f"recall@{k}"] = recall_at_k(retrieved, relevant, k)
            result[f"ndcg@{k}"] = ndcg_at_k(retrieved, relevance_map, k)

        result["reciprocal_rank"] = reciprocal_rank(retrieved, relevant)
        all_results.append(result)

        print(f"Evaluated {index + 1}/{len(dataset)}")

    return all_results


def aggregate(results):
    metrics = defaultdict(list)

    for result in results:
        for key, value in result.items():

            if(
                key.startswith("recall@")
                or key.startswith("ndcg@")
                or key == "reciprocal_rank"
            ):

                metrics[key].append(value)

    summary = {}
    for key, values in metrics.items():
        summary[key] = (
            sum(values) / len(values)
        )

    return summary

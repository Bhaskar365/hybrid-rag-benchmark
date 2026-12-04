
from evaluation.schemas import EvaluationQuestion


def load_dataset(path) -> list[EvaluationQuestion]:
    with open(path, encoding="utf-8") as f:
        return [
            EvaluationQuestion.model_validate_json(line)
            for line in f if line.strip()
        ]


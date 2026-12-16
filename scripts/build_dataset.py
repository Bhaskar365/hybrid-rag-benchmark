
from evaluation.config import FINAL_DIR, GENERATED_DIR
from evaluation.dataset_builder import DatasetBuilder
from scripts.validate_dataset import load_questions


def main():
    questions = load_questions(GENERATED_DIR / "validated_questions.jsonl")
    builder = DatasetBuilder()

    dev, test = builder.split(questions)

    builder.save_jsonl(dev, FINAL_DIR / "resplit_dev.jsonl")
    builder.save_jsonl(test, FINAL_DIR / "resplit_test.jsonl")

    print(f"re-split {len(questions)} questions -> "
          f"dev={len(dev)} test={len(test)} "
          f"(resplit_dev.jsonl / resplit_test.jsonl)")


if __name__ == "__main__":
    main()

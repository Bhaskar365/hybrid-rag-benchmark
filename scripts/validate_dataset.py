


from evaluation.chunk_loader import build_chunk_lookup, load_chunks
from evaluation.config import CHUNKS_FILE, GENERATED_DIR

import json

from evaluation.dataset_builder import DatasetBuilder
from evaluation.schemas import EvaluationQuestion

def load_questions(path):
    questions = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            questions.append(EvaluationQuestion.model_validate(json.loads(line)))
    
    return questions

def main():

    chunks = load_chunks(CHUNKS_FILE)
    chunk_lookup = build_chunk_lookup(chunks)
    questions = load_questions(GENERATED_DIR / "raw_questions.jsonl")
    builder = DatasetBuilder()

    results = builder.validator.validate_batch(questions, chunk_lookup)
    for q, critique, is_valid in results[:3]:
        print(is_valid, "|", critique.reason)
    output = (GENERATED_DIR / "validated_questions.jsonl")
    valid = [q for q, critique, is_valid in results if is_valid]
    builder.save_jsonl(valid, output)

    print(f"Valid questions: {len(valid)}")

if __name__ == "__main__":
    main()
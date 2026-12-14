
from functools import lru_cache
import json
import re

from langchain_ollama import ChatOllama

from config import settings
from evaluation.config import RESULTS_DIR, TEST_PATH
from evaluation.llm_client import extract_json_text
import retrieval.rag as rag_module

REFUSAL = "I could not find the answer in the provided documents."

JUDGE_PROMPT = """You are a strict RAG evaluator.
Score the SYSTEM ANSWER using ONLY the CONTEXT and the REFERENCE ANSWER.
No outside knowledge.

Return ONLY JSON (no markdown):
{{"faithfulness": <0.0-1.0>,          
  "unsupported_claims": ["..."],     
  "answer_correctness": <0.0-1.0>,   
  "reason": "..."}}

QUESTION:
{question}

CONTEXT:
{context}

SYSTEM ANSWER:
{answer}

REFERENCE ANSWER:
{reference}
"""

@lru_cache(maxsize=1)
def get_judge():
    return ChatOllama(
        model=settings.settings.llm.critic_model,
        temperature=0.0,
        base_url=settings.settings.llm.base_url
    )


def evaluate_faithfulness(dataset):
    rows = []
    for i, item in enumerate(dataset, 1):
        rag_module.clear_session(f"faith-{item['question_id']}")
        result = rag_module.ask_full(item['question'], session_id=f"faith-{item['question_id']}")
        answer = result['answer']
        docs = result["context"]
        context = "\n\n".join(
            f"[{d.metadata.get("citation_id", "?")}] {d.page_content}" for d in docs
        )

        if answer.strip().startswith(REFUSAL):
            rows.append({"question_id": item["question_id"], "refused": True,
                         "faithfulness": None, "answer_correctness": None})
            print(f"[{i}/{len(dataset)}] refused")
            continue

        verdict = parse_json(get_judge().invoke(JUDGE_PROMPT.format(
            question=item["question"], context=context,
            answer=answer, reference=item["ground_truth_answer"]
        )).content)

        rows.append({"question_id": item["question_id"], "refused": False, **verdict})
        print(f"[{i}/{len(dataset)}] faith={verdict.get('faithfulness')} "
              f"corr={verdict.get('answer_correctness')}")
    return rows


def parse_json(raw) -> dict:
    text = extract_json_text(raw)
    if m := re.search(r"\{.*\}", text, re.S):
        return json.loads(m.group(0))
    raise ValueError(f"No JSON object found in response: {text[:200]!r}")


def summarize(rows):
    scored = [r for r in rows if r.get("faithfulness") is not None]
    n = len(scored) or 1
    return {
        "n_scored": len(scored),
        "n_refused": sum(1 for r in rows if r.get("refused")),
        "mean_faithfulness": sum(r["faithfulness"] for r in scored) / n,
        "mean_answer_correctness": sum(r.get("answer_correctness", 0.0) for r in scored) / n,
        "hallucination_rate": sum(1 for r in scored if r.get("unsupported_claims")) / n
    }


def load_dataset(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    if not TEST_PATH.exists():
        raise FileNotFoundError(f"{TEST_PATH} not found — build the dataset first.")
    rows = evaluate_faithfulness(load_dataset(TEST_PATH))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "faithfulness_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary = summarize(rows)
    (RESULTS_DIR / "faithfulness_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

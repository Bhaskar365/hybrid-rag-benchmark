
import argparse
import json
from pathlib import Path
import re

from evaluation.config import K_VALUES, RESULTS_DIR, TEST_PATH
from evaluation.llm_client import LLMClient
from evaluation.metrics import recall_at_k
from evaluation.run_evaluation import load_dataset

import retrieval.rag as rag_module

REFUSAL = "I could not find the answer in the provided documents."


JUDGE_SYSTEM = """You are a strict RAG answer evaluator.
You are given: a QUESTION, the CONTEXT that was retrieved, the SYSTEM ANSWER,
and a REFERENCE ANSWER.

Score 0.0-1.0 (never 0-10, never 0-100):
- faithfulness: fraction of the SYSTEM ANSWER's claims directly supported by CONTEXT.
- answer_correctness: agreement of SYSTEM ANSWER with REFERENCE ANSWER.
- completeness: how much of the REFERENCE ANSWER's key points the SYSTEM ANSWER covers.
- hallucinated: true if any claim is unsupported by or contradicts CONTEXT.
Judge ONLY against CONTEXT and REFERENCE ANSWER. Do not use outside knowledge.
Return structured output only."""


def parse_args():
    parser = argparse.ArgumentParser(
        description="LLM-as-judge evaluation of generated answers. Requires an LLM."
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=TEST_PATH,
        help=f"Eval JSONL to score (default: {TEST_PATH})",
    )

    parser.add_argument(
        "--limit",
        "-n",
        type=int,
        default=None,
        help="Score only the first N questions. Each question costs 2 LLM calls "
             "(1 answer + 1 judge), so start with 3-5.",
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=RESULTS_DIR,
        help=f"Output directory (default: {RESULTS_DIR})",
    )

    parser.add_argument(
        "--tag",
        default="",
        help="Suffix for output filenames, e.g. --tag smoke"
    )

    return parser.parse_args()


def evaluate_generation(dataset):
    client = LLMClient()
    rows, max_k = [], max(K_VALUES)

    for i, item in enumerate(dataset, 1):
        session = f"eval-gen-{item.question_id}"
        rag_module.clear_session(session)

        result = rag_module.ask_full(item.question, session_id=session)
        answer = result["answer"]
        context_docs = result["context"]

        retrieved_ids = [d.metadata.get('chunk_id') for d in context_docs]
        relevant_ids = { c.chunk_id for c in item.relevant_chunks }

        cited = extract_citations(answer)
        valid_citation_ids = { d.metadata.get("citation_id") for d in context_docs }

        cited_chunk_ids = {
            d.metadata.get("chunk_id")
            for d in context_docs
            if d.metadata.get("citation_id") in cited
        }

        citation_validity = (len(cited & valid_citation_ids)/len(cited)) if cited else 1.0

        citation_grounding = (
            len(cited_chunk_ids & relevant_ids) / len(cited_chunk_ids)
            if cited_chunk_ids else 0.0
        )

        refused = answer.strip().startswith(REFUSAL)
        should_answer = item.answerable_from_context
        refusal_correct = int(refused!=should_answer)

        if refused and not should_answer:
            judged = {
                "faithfulness": 1.0,
                "answer_correctness": 1.0,
                "completeness": 1.0,
                "hallucinated": False,
                "reason": "Correct refusal on unanswerable question"
            }

        else:
            j = client.judge_answer(
                JUDGE_SYSTEM, build_judge_prompt(item, answer, context_docs)
            )
            judged = j.model_dump()

        row = {
            "question_id": item.question_id,
            "answer": answer,
            "refused": refused,
            "refusal_correct": refusal_correct,
            "citation_validity": citation_validity,
            "citation_grounding": citation_grounding,
            f"context_recall@{max_k}": recall_at_k(retrieved_ids, relevant_ids, max_k),
            ** {
                k: judged[k]
                for k in ("faithfulness", "answer_correctness", "completeness", "hallucinated")
            },
            "reason": judged["reason"]
        }
        rows.append(row)

        print(
            f"[{i}/{len(dataset)}] faith={row['faithfulness']:.2f} "
            f"corr={row['answer_correctness']:.2f} cite={citation_grounding:.2f}"
        )
    return rows

        

def build_judge_prompt(item, answer, context_docs) -> str:
    context = "\n\n".join(
        f"[{d.metadata.get("citation_id", "?")}] {d.page_content}" for d in context_docs
    )

    return (
        f"QUESTION:\n{item.question}\n\n"
         f"CONTEXT:\n{context}\n\n"
        f"SYSTEM ANSWER:\n{answer}\n\n"
        f"REFERENCE ANSWER:\n{item.ground_truth_answer}\n\n"
        "Evaluate the SYSTEM ANSWER strictly."
    )


def extract_citations(answer:str) -> set[int]:
    return { int(n) for n in re.findall(r"\[(\d+)\]", answer) }


def aggregate(rows):
    if not rows:
        raise ValueError(
            "No rows to aggregate. Every question either failed or was "
            "skipped - check the log above."
        )

    numeric = [ "faithfulness", "answer_correctness", "completeness", "citation_validity", "citation_grounding", "refusal_correct" ]
    summary = { k:sum(r[k] for r in rows) / len(rows) for k in numeric }
    summary["hallucination_rate"] = sum(1 for r in rows if r["hallucinated"]) / len(rows)
    summary["n"] = len(rows)
    return summary


def main():
    args = parse_args()

    if not args.dataset.exists():
        raise FileNotFoundError(f"{args.dataset} not found. Build the dataset first.")

    dataset = load_dataset(args.dataset)
    total = len(dataset)
    if args.limit is not None:
        dataset = dataset[:args.limit]
    
    print(f"Dataset:   {args.dataset}")
    print(f"Questions: {len(dataset)} of {total}")
    print(f"LLM calls: ~{len(dataset) * 2} (1 answer + 1 judge per question)\n")

    rows = evaluate_generation(dataset)

    suffix = f"_{args.tag}" if args.tag else ""
    args.out.mkdir(parents=True, exist_ok=True)

    with open(args.out /  f"generation_results{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, default=str)

    summary = aggregate(rows)
    with open(args.out / f"generation_summary{suffix}.json", "w", encoding="utf-8") as f:
        json.dumps(summary, f, indent=2)

    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()




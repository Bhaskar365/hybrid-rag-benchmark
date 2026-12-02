
import logging

from evaluation.exceptions import GenerationError
from evaluation.llm_client import LLMClient
from evaluation.schemas import EvaluationBatch, GenerationStatus


logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are generating a benchmark dataset for evaluating
a Retrieval-Augmented Generation (RAG) system.

The benchmark will be used to measure retrieval quality.

STRICT RULES:

1. Questions must be answerable using ONLY the supplied chunks.
2. Do not use outside knowledge.
3. Every important claim in the ground-truth answer must be supported by the supplied chunks.
4. Identify the minimum chunks required to answer the question.
5. Do not copy sentences directly from the source.
6. Questions should resemble realistic user questions.
7. Avoid questions that are too trivial.
8. Avoid yes/no questions.
9. Avoid questions whose answer is not contained in the supplied context.
10. For multi-chunk questions, at least two chunks must contribute meaningful information.
11. Do not invent chunk IDs.
12. Return structured output only.
13. Each question must have a unique question_id (use UUID format).
14. Set answerable_from_context to True for all questions."""



QUESTION_TYPE_INSTRUCTIONS = {
    "single_chunk":
        "Ask a focused factual question answerable from the chunk below.",
    "multi_chunk":
        "Ask a question that REQUIRES combining information from at least two "
        "of the chunks below. It must not be answerable from any single chunk "
        "alone.",
    "conceptual":
        "Ask a conceptual 'what is / why / how does' question that tests "
        "understanding of an idea explained in the chunk, not just a fact.",
    "comparison":
        "Ask a question that compares or contrasts two methods, results, or "
        "ideas described in the chunks below. The comparison must be grounded "
        "in text that is actually present; do not invent a contrast.",
    "reasoning":
        "Ask a question that requires inference or multi-step reasoning across "
        "the chunks below, not a directly stated fact.",
}


MAX_CHUNK_CHARS = 1500

def _truncate(text: str | None, limit:int = MAX_CHUNK_CHARS):
    """Bound chunk text so prompts do not inflate the KV cache."""

    if text is None:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit] + " [...truncated]"


def format_chunks(chunks: list[dict]) -> str:
    """Format chunks for the generation prompt.

    _truncate bounds each chunk so a malformed input cannot inflate the KV
    cache. Chunks are 1500 chars by design, but nothing enforces that at
    prompt-build time.
    """

    parts = []
    for i, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise TypeError(
                    f"Invalid chunk at index {i}: expected dict, "
                    f"got {type(chunk).__name__}. value={chunk!r}"
                )

            for key in ("chunk_id", "document_id", "text"):
                if key not in chunk:
                    raise KeyError(f"Chunk at index {i} missing '{key}': {chunk!r}")

            parts.append(
                f"""
CHUNK ID : {chunk["chunk_id"]}
PAPER ID : {chunk["document_id"]}
TITLE: {chunk.get("title", "")}
SECTION: {chunk.get("section", "")}
TEXT:
{_truncate(chunk["text"])}
"""
            )

            return "\n".join(parts) 



def build_prompt(chunks: list[dict], num_questions: int, question_type: str) -> str:

    context = format_chunks(chunks)
    type_instruction = QUESTION_TYPE_INSTRUCTIONS.get(question_type, "Ask a clear question answerable from the chunks.")

    return f"""
Generate exactly {num_questions} evaluation question(s).

Question type: {question_type}
INSTRUCTION FOR THIS TYPE: {type_instruction}

SOURCE CHUNKS:
{context}

Return ONLY a JSON object matching this exact structure:

{{
  "questions": [
    {{
      "question_id": "UUID string",
      "question": "string",
      "ground_truth_answer": "string",
      "question_type": "{question_type}",
      "difficulty": "easy|medium|hard",
      "relevant_chunks": [
        {{
          "chunk_id": "chunk ID from the supplied context",
          "relevance": "primary|supporting",
          "rationale": "Why this chunk is necessary to answer the question"
        }}
      ],
      "paper_ids": [
        "document ID from the supplied context"
      ],
      "answerable_from_context": true
    }}
  ]
}}

STRICT REQUIREMENTS:

- The top-level object MUST contain "questions".
- "questions" MUST always be an array.
- Even when generating exactly one question, return:
  {{"questions": [{{...}}]}}
- Do NOT return a question object directly.
- Do NOT use "relevant_chunk_ids".
- Use "relevant_chunks" exactly as specified above.
- Every relevant_chunks item must contain:
  chunk_id, relevance, rationale.
- Use only chunk IDs actually present in the supplied context.
- paper_ids must contain the document_id values of the supplied chunks.
- answerable_from_context MUST be true.
- Every important claim in the answer must be directly supported by the supplied chunks.
- For multi_chunk questions, at least TWO chunks must contribute meaningful information.
- Do not use outside knowledge.
- Do not invent information.
- Use UUID format for question_id.
"""



class QuestionGenerator:
    def __init__(self, llm:LLMClient|None = None):
        self.llm = llm or LLMClient()


    def generate(self, chunks: list[dict[str,any]], num_questions:int, question_type:str) -> EvaluationBatch:
        """Generate questions with comprehensive error handling."""

        if not chunks:
            raise GenerationError("No chunks provided for generation")

        if num_questions<=0:
            raise GenerationError(f"Invalid num_questions: {num_questions}")

        prompt = build_prompt(chunks=chunks, num_questions=num_questions, question_type=question_type)

        try:
            batch = self.llm.generate_questions(SYSTEM_PROMPT, prompt)
            for question in batch.questions:
                if question.question_type != question_type:
                    logger.warning(
                        "model returned type=%s, requested=%s; keeping requested",
                        question.question_type, question_type
                    )
                question.question_type = question_type
                question.generation_metadata["requested_type"] = question_type
                question.status = GenerationStatus.GENERATED
            return batch

        except Exception as e:
            raise GenerationError(f"Failed to generate questions: {e}") from e

    

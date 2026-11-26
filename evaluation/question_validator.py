
import logging

from evaluation.exceptions import ValidationError
from evaluation.llm_client import LLMClient
from evaluation.question_generator import _truncate
from evaluation.schemas import Critique, EvaluationQuestion


logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are a strict evaluator validating a RAG benchmark question.

Evaluate the question using ONLY the supplied source context.

Determine:

1. answerable:
   True if the question can be answered using the supplied chunks.
   False otherwise.

2. answer_supported:
   True if the ground-truth answer is fully supported by the supplied chunks.
   False if important claims are unsupported.

3. chunks_correct:
   True if all declared relevant chunks genuinely support answering
   the question.

4. missing_information:
   True if important information required to answer the question
   is missing from the supplied context.

5. outside_knowledge:
   True if the ground-truth answer requires information not present
   in the supplied chunks.

6. quality_score:
   A number between 0.00 and 1.00 representing the overall quality
   of the benchmark question.

   0.00 = unusable
   0.50 = mediocre
   0.80 = good
   1.00 = excellent

7. reason:
   Briefly explain your evaluation.

Be strict.

Reject questions that are ambiguous, trivial, unsupported,
or dependent on external knowledge.

IMPORTANT:
quality_score MUST be a decimal with two places between 0.00 and 1.00.
Write 0.85, not 85 and not 8.5.
Write 1.00, not 1.
NEVER use a 0-10 or 0-100 scale.
"""


SINGLE_CHUNK_PROBE_SYSTEM_PROMPT = """
Decide whether the question can be fully answered using ONLY the single
source chunk provided.

Return ONLY valid JSON:

{"reason": "<one short sentence>", "answerable": <true or false>}

Be strict: answer true only if the chunk alone contains everything needed.
"""

def build_validation_prompt(question, chunks) -> str:
   context = "\n\n".join(
      f"CHUNK ID: {c['chunk_id']}\nTEXT:\n{c['text']}" for c in chunks
   )
   relevant_chunk_ids = [x.chunk_id for x in question.relevant_chunks]

   return (
      f"QUESTION:\n{question.question}\n\n"
      f"GROUND TRUTH ANSWER:\n{question.ground_truth_answer}\n\n"
      f"DECLARED RELEVANT CHUNKS:\n{relevant_chunk_ids}\n\n"
      f"QUESTION TYPE: {question.question_type}\n\n"
      f"SOURCE CONTEXT:\n{context}\n\n"
      "Evaluate this benchmark question strictly"
   )




class QuestionValidator:
   def __init__(self, llm: LLMClient|None=None):
      self.llm = llm or LLMClient()
      self.SYSTEM_PROMPT = SYSTEM_PROMPT


   def validate(self, question: EvaluationQuestion, chunks: list[dict[str, any]]) -> Critique:      
      prompt = self.build_validation_prompt(question, chunks)
      
      try:
         critique = self.llm.critique_question(self.SYSTEM_PROMPT, prompt)
         return critique
      
      except Exception as e:
         raise ValidationError(f"Validation failed for question {question.question_id}: {e}")
   

   def build_validation_prompt(self, question, chunks) -> str:
      return build_validation_prompt(question, chunks)


   def answerable_from_single_chunk(self, question, chunk: dict[str, any]) -> bool:
      prompt = (
         f"SINGLE SOURCE CHUNK:\n\nTEXT:\n{_truncate(chunk['text'])}\n\n"
         f"QUESTION:\n\n{question.question}"
      )

      try:
         data = self.llm.probe_json(SINGLE_CHUNK_PROBE_SYSTEM_PROMPT, prompt)
      except Exception as error:
         logger.warning("Single-chunk probe failed: %s", error)
         return False
      return bool(data.get("answerable"), False)


   def validate_batch(self, 
                      questions: list[EvaluationQuestion], 
                      chunk_lookup: dict[str, dict[str, any]]) -> list[tuple[EvaluationQuestion, Critique, bool]]:
      results = []

      for question in questions:
         try:
            source_chunks = [
               chunk_lookup[item.chunk_id]
               for item in question.relevant_chunks
               if item.chunk_id in chunk_lookup
            ]

            if not source_chunks:
               critique = Critique(
                  answerable=False,
                  answer_supported=False,
                  chunks_correct=False,
                  missing_information=True,
                  outside_knowledge=False,
                  quality_score=0.0,
                  reason="No valid source chunks found",
               )

               results.append((question, critique, False))

            critique = self.validate(question, source_chunks)

            results.append((question, critique))

         except Exception as e:
            critique = Critique(
                    answerable=False,
                    answer_supported=False,
                    chunks_correct=False,
                    missing_information=False,
                    outside_knowledge=False,
                    quality_score=0.0,
                    reason=f"Validation error: {str(e)}",
                )
            results.append((question, critique, False))
            logger.warning("Validation error on %s: %s", question.question_id, e)

      return results


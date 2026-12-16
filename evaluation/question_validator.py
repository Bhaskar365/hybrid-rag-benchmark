
import logging

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from evaluation.config import ANSWER_AGREEMENT_THRESHOLD, MIN_QUALITY_SCORE, USE_BLIND_ANSWER_CHECK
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


BLIND_ANSWER_SYSTEM_PROMPT = """
Answer the question using ONLY the supplied source text.

Return ONLY valid JSON:

{"answer": "<your answer, one or two sentences>"}

If the source text does not contain the answer, return:

{"answer": "NOT_IN_CONTEXT"}

Do not use outside knowledge. No markdown, no text outside the JSON.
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
      """Validate a single question."""
      prompt = self.build_validation_prompt(question, chunks)

      try:
         critique = self.llm.critique_question(self.SYSTEM_PROMPT, prompt)
         return critique

      except Exception as e:
         # from e matters most here: this wraps the LLM call, so the cause
         # may be a timeout, a refused connection, a parse failure or a code
         # bug. The message alone gives no line number to start from.
         raise ValidationError(
            f"Validation failed for question {question.question_id}: {e}") from e


   def build_validation_prompt(self, question, chunks) -> str:
      return build_validation_prompt(question, chunks)


   def answerable_from_single_chunk(self, question, chunk: dict[str, any]) -> bool:
      """128-token probe - a third the cost of a full 384-token critique."""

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
               continue

            critique = self.validate(question, source_chunks)
            is_valid = self._is_valid(critique)

            if is_valid and USE_BLIND_ANSWER_CHECK:
               agreement, model_answer = self.blind_answer_agreement(question, source_chunks)

               question.generation_metadata.setdefault("validation", {}).update({
                  "blind_answer_agreement": agreement,
                  "blind_answer": model_answer
               })

               if agreement < ANSWER_AGREEMENT_THRESHOLD:
                  is_valid = False

            results.append((question, critique, is_valid))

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

   @staticmethod
   def _is_valid(critique: Critique, min_quality_score:float = MIN_QUALITY_SCORE) -> bool:
      return (
         critique.answerable
         and critique.answer_supported
         and critique.chunks_correct
         and not critique.missing_information
         and not critique.outside_knowledge
         and critique.quality_score >= min_quality_score
      )


   def blind_answer_agreement(self, question, chunks) -> tuple[float, str]:
      """Returns (cosine_similarity, model_answer).

        Fails OPEN (1.0) on infrastructure error so a transient failure does not
        silently reject a good question - the opposite of the quality gates,
        which fail closed.
        """
      prompt = self.build_blind_prompt(question, chunks)

      try:
         answer = self.llm.answer_blind(BLIND_ANSWER_SYSTEM_PROMPT, prompt)
      except Exception as error:
         logger.warning("Blind answer failed - skipping check: %s", error)
         return 1.0, ""

      if not answer or answer.strip().upper() == "NOT_IN_CONTEXT":
         return 0.0, answer or ""

      vectors = np.array(self.llm.embed([answer, question.ground_truth_answer]))
      return float(cosine_similarity(vectors[0:1], vectors[1:2])[0][0]), answer


   @staticmethod
   def build_blind_prompt(question, chunks) -> str:
      """Chunks plus the question, and deliberately NOT the proposed answer.

        build_validation_prompt includes GROUND TRUTH ANSWER; this one must not.
        Withholding it is the whole point - the model has to write its own
        answer, so agreement is evidence rather than assent.
        """
      context = "\n\n".join(
         f"CHUNK ID: {c['chunk_id']}\nText:\n{_truncate(c['text'])}"
         for c in chunks
      )
      return (
         f"SOURCE TEXT:\n{context}\n\n"
         f"QUESTION:\n{question.question}"
      )

   @staticmethod
   def failure_tags(critique: Critique) -> list[str]:
      tags:list[str] = []

      if not critique.answerable:
            tags.append("not_answerable")
      if not critique.answer_supported:
            tags.append("answer_unsupported")
      if not critique.chunks_correct:
            tags.append("chunks_incorrect")
      if critique.missing_information:
            tags.append("missing_information")
      if critique.outside_knowledge:
            tags.append("outside_knowledge")
      if critique.quality_score < MIN_QUALITY_SCORE:
            tags.append("low_quality_score")
      return tags


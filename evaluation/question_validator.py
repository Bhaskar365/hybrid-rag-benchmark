
import logging

from evaluation.llm_client import LLMClient
from evaluation.question_generator import _truncate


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




class QuestionValidator:
   def __init__(self, llm: LLMClient|None=None):
      self.llm = llm or LLMClient()
      self.SYSTEM_PROMPT = SYSTEM_PROMPT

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

   
      


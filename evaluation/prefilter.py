
import difflib
import re

from evaluation.schemas import EvaluationQuestion

META_PHRASES = (
    "the chunk", "the chunks", "the text above", "the passage", "the context",
    "chunk id", "the source", "the document above", "according to the text",
    "in the provided",
)

MIN_QUESTION_CHARS = 25
MAX_QUESTION_CHARS = 400
MIN_ANSWER_CHARS = 10
MAX_ANSWER_CHARS = 800
VERBATIM_RATIO = 0.90
MIN_TERM_OVERLAP = 0.15


def _best_sentence_overlap(answer:str, chunk_text:str) -> float:
    best = 0.0
    for sentence in re.split(r"(?<=[.!?])\s+", chunk_text):
        if len(sentence) < 20:
            continue
        ratio = difflib.SequenceMatcher(None, answer.lower(), sentence.lower()).ratio()
        best = max(best, ratio)
    return best


def prefilter_reason(question: EvaluationQuestion, chunk_lookup: dict[str, dict[str, any]]) -> str|None:
    q = question.question.strip()
    a = question.ground_truth_answer.strip()

    if not q or not a:
        return "empty_field"
    if not (MIN_QUESTION_CHARS <= len(q) <= MAX_QUESTION_CHARS):
        return "question_length"
    if not (MIN_ANSWER_CHARS <= len(a) <= MAX_ANSWER_CHARS):
        return "answer_length"
    if not q.endswith("?"):
        return "not_a_question"    

    lowered = q.lower()
    if any(phrase in lowered for phrase in META_PHRASES):
        return "meta_reference"
    if re.match(r"^(is|are|does|do|did|can|will|was|were|has|have)\b", lowered):
        return "yes_no_question"

    source_text = " ".join(
        chunk_lookup[item.chunk_id]["text"]
        for item in question.relevant_chunks
        if item.chunk_id in chunk_lookup
    )

    if not source_text:
        return "no_source_chunks"

    if _best_sentence_overlap(a, source_text) > VERBATIM_RATIO:
        return "answer_is_copied_sentence"

    q_terms = set(re.findall(r"\w{4,}", lowered))
    src_terms = set(re.findall(r"\w{4,}", source_text.lower()))
    if q_terms and len(q_terms & src_terms) / len(q_terms) < MIN_TERM_OVERLAP:
        return "question_ungrounded_in_source"

    return None
    


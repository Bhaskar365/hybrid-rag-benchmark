
from evaluation.llm_client import LLMClient


MAX_CHUNK_CHARS = 1500

def _truncate(text: str | None, limit:int = MAX_CHUNK_CHARS):
    if text is None:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit] + " [...truncated]"


class QuestionGenerator:
    def __init__(self, llm:LLMClient|None = None):
        self.llm = llm or LLMClient()

    

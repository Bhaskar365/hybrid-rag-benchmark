

from functools import wraps
import json
import logging
import threading
import time
from typing import Callable, TypeVar

from evaluation.config import EMBEDDING_MODEL, LLM_REQUESTS_PER_MINUTE, LLM_RETRY_ATTEMPTS, LLM_RETRY_DELAY_SECONDS
from evaluation.exceptions import LLMError
from evaluation.schemas import AnswerJudgement, Critique, EvaluationBatch
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.language_models import BaseChatModel
from langchain_core.exceptions import OutputParserException
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from config.settings import LLMConfig, settings

from functools import lru_cache

from json_repair import repair_json

try:
    from langchain_ollama import ChatOllama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

T = TypeVar("T")

logger = logging.getLogger(__name__)

load_dotenv()

@lru_cache(maxsize=1)
def _get_embedding_model(name:str) -> SentenceTransformer:
    return SentenceTransformer(name)


def strip_thinking(text:str) -> str:
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        text = text.rsplit("<think>", 1)[0]
    return text.strip()


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, list) else str(block) for block in content
        )
    return str(content)


def parse_json_safety(text:str) -> dict:
    text = strip_thinking(_content_to_text(text))
    
    if not text or not text.strip():
        raise ValueError("Empty model output")
    
    data = json.loads(repair_json(text))
    
    if isinstance(data, list):
        data = { "questions": data }
    elif isinstance(data,list) and "question" in data and "questions" not in data:
        data = { "questions" : [data] }

    if not isinstance(data, dict):
        raise ValueError(f"Model output is not a JSON object: {type(data).__name__}")

    if isinstance(data.get("questions"), list):
        data["questions"] = [ i for i in data["questions"] if isinstance(i, dict)]

    return data



@lru_cache(max_size=1)
def get_rate_limiter() -> RateLimiter:

    return RateLimiter(LLM_REQUESTS_PER_MINUTE)


def retry_with_backoff(max_attempts: int = LLM_RETRY_ATTEMPTS, 
                       base_delay: int = LLM_RETRY_DELAY_SECONDS, 
                       exceptions: tuple = (Exception,),) -> Callable:


    def decorator(func: Callable[...,T]) -> Callable[..., T]:

        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception = None
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    logger.warning("attempt %d/%d failed: %s", attempt + 1, max_attempts, e)
                    if attempt < max_attempts - 1:
                        time.sleep(base_delay * (2 ** attempt))
            raise LLMClient(f"Failed after {max_attempts} attempts: {last_exception}") from last_exception
        return wrapper
    return decorator


class RateLimiter:

    def __init__(self, requests_per_minute:int = 30):
        self.min_interval = 60.0 / requests_per_minute
        self.last_request_rate: float | None = None
        self._lock = threading.Lock()
        self._last: float | None = None


    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            if self._last is not None:
                wait = self.min_interval - (now - self._last)
                if wait > 0:
                    time.sleep(wait)
            self._last = time.monotonic()


class LLMFactory:

    @staticmethod
    def create(config: LLMConfig|None=None) -> BaseChatModel:
        config = config or settings.llm
        if config.provider == "openrouter":
            return LLMFactory._create_openrouter_client(config)

        return LLMFactory._create_ollama_client(config)


    @staticmethod
    def _create_openrouter_client(config: LLMConfig) -> ChatOpenAI:
        if not config.api_key:
            raise ValueError("OpenRouter API key required")

        return ChatOpenAI(
            model=config.generation_model,
            temperature=config.temperature,
            api_key=config.api_key,
            base_url=config.base_url
        )

    
    @staticmethod
    def _create_ollama_client(config: LLMConfig) -> ChatOllama:
        if not OLLAMA_AVAILABLE:
            raise ImportError("langchain-ollama not installed")

        return ChatOllama(
            model=config.generation_model,
            temperature=config.temperature,
            base_url=config.base_url
        )

class LLMClient:
    def __init__(self):
        self.config = settings.llm
        self.client = LLMFactory.create(self.config)
        self.embedding_client = _get_embedding_model(EMBEDDING_MODEL)

        self.structured_client, self._gen_structured = self._try_structured_output(self.client, EvaluationBatch) 
        self.structured_critic_client, self._crit_structured = self._try_structured_output(self.critic_client, Critique)

        self.structured_judge_client, self._judge_structured = self._try_structured_output(self.critic_client, AnswerJudgement)
        self.rate_limiter = get_rate_limiter()


    def _try_structured_output(self, client: BaseChatModel, schema: type[any]):
        try:
            return client.with_structured_output(schema), True
        except Exception as e:
            print(f"Structured output unavailable ({e}); using manual JSON parse.")
            return client, False


    def _parse_dict(self, client: BaseChatModel, system_prompt:str, user_prompt:str):
        response = client.invoke([
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_prompt }
        ])

        return parse_json_safety(response.content)

    @retry_with_backoff(exceptions=(Exception, OutputParserException))
    def probe_json(self, system_prompt:str, user_prompt:str):

        self.rate_limiter.acquire()
        return self._parse_dict(self.critic_client, system_prompt, user_prompt)


    @retry_with_backoff(exceptions=(Exception, OutputParserException))
    def generate_questions(self, system_prompt: str, user_prompt: str):
        self.rate_limiter.acquire()

        if self._gen_structured:
            try:
                result = self.structured_client.invoke([
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ])
                if result is None:
                    return OutputParserException("structured output returned no parsed object")
                return result
            except Exception:
                logger.debug("structured output failed; falling back to manual JSON")
                return self._manual_parse(self.client, system_prompt, user_prompt, EvaluationBatch)

        return self._manual_parse(self.client, system_prompt, user_prompt, EvaluationBatch)


    


    def embed(self, texts:list[str]) -> list[list[float]]:
        if not texts:
            return []

        try:
            embeddings = self.embedding_client.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False,
                batch_size=32
            )
            return embeddings.tolist()
        
        except (RuntimeError, OSError, ValueError) as e:
            raise LLMError(f"Embedding generation failed: {e}") from e

    
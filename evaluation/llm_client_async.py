

import asyncio
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Type

from langchain_core.exceptions import OutputParserException
from langchain_openai import ChatOpenAI

from config import settings
from config.settings import LLMConfig
from evaluation.config import LLM_REQUESTS_PER_MINUTE, LLM_RETRY_ATTEMPTS, LLM_RETRY_DELAY_SECONDS
from evaluation.exceptions import LLMError
from evaluation.llm_client import parse_json_safety
from evaluation.question_generator import SYSTEM_PROMPT
from evaluation.question_validator import QuestionValidator
from evaluation.schemas import Critique, EvaluationBatch, EvaluationQuestion

logger = logging.getLogger(__name__)

class AsyncRateLimiter:
    def __init__(self, requests_per_minute: int = LLM_REQUESTS_PER_MINUTE):
        self.min_interval = 60.0 / requests_per_minute
        self._last: float|None = None
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if self._last is not None:
                elapsed = now - self._last
                if elapsed < self.min_interval:
                    await asyncio.sleep(self.min_interval - elapsed)
            self._last = time.monotonic()


def build_validation_prompt(question, chunks) -> str:
    """Module level so the async client can import it without constructing a
    QuestionValidator (which would build a synchronous LLMClient)."""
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
        "Evaluate this benchmark question strictly."
    )


class AsyncLLMClient:
    def __init__(
        self,
        config: LLMConfig|None = None,
        max_concurrency: int = 10,
        requests_per_minute: int = LLM_REQUESTS_PER_MINUTE,
    ):
        self.config = config or settings.llm

        if self.config.provider != "openrouter":
            raise ValueError(
                "AsyncLLMClient requires provider='openrouter'. "
                "Set LLM_PROVIDER=openrouter and OPENROUTER_API_KEY in .env."
            )
        if not self.config.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set.")

        self.client = ChatOpenAI(
            model=self.config.generation_model,
            temperature=self.config.temperature,
            api_key=self.config.api_key,
            base_url=self.config.base_url,
        )
        self.critic_client = ChatOpenAI(
            model=self.config.critic_model,
            temperature=self.config.temperature,
            api_key=self.config.api_key,
            base_url=self.config.base_url,
        )

        self.structured_gen = self.client.with_structured_output(EvaluationBatch)
        self.structured_crit = self.critic_client.with_structured_output(Critique)

        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.rate_limiter = AsyncRateLimiter(requests_per_minute)



    async def _retry(self, call):
        """Async retry with exponential backoff."""
        last: Exception|None = None
        for attempt in range(LLM_RETRY_ATTEMPTS):
            try:
                return await call()
            except (Exception, OutputParserException) as e:  # noqa: BLE001
                last = e
                if attempt < LLM_RETRY_ATTEMPTS - 1:
                    await asyncio.sleep(LLM_RETRY_DELAY_SECONDS * (2 ** attempt))
        raise LLMError(f"Failed after {LLM_RETRY_ATTEMPTS} attempts: {last}")


    async def _ainvoke_structured(
        self,
        runnable,
        raw_client: ChatOpenAI,
        schema_cls: Type[Any],
        system_prompt: str,
        user_prompt: str,
    ):
        """
        Try structured output; on failure fall back to manual JSON parse.
        Free-tier OpenRouter models often lack function-calling, so the
        fallback is important.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        await self.rate_limiter.acquire()
        try:
            return await runnable.ainvoke(messages)
        except Exception:  
            logger.debug("structured output failed; falling back to manual JSON")
            enhanced = (
                f"{system_prompt}\n\n"
                "CRITICAL: Respond with ONLY a valid JSON object. "
                "No markdown, no explanations.\n"
                f"Schema: {schema_cls.model_json_schema()}"
            )
            await self.rate_limiter.acquire()
            resp = await raw_client.ainvoke(
                [
                    {"role": "system", "content": enhanced},
                    {"role": "user", "content": user_prompt},
                ]
            )
            return schema_cls.model_validate(parse_json_safety(resp.content))


    async def generate_questions(self, system_prompt: str, user_prompt: str) -> EvaluationBatch:
        async with self.semaphore:
            try:
                return await self._retry(
                    lambda: self._ainvoke_structured(self.structured_gen, self.client, EvaluationBatch, system_prompt, user_prompt,)
                )
            except Exception as e:
                self._log_failure(system_prompt, user_prompt, e)
                raise

    async def critique_question(self, system_prompt: str, user_prompt: str) -> Critique:
        async with self.semaphore:
            try:
                return await self._retry(
                    lambda: self._ainvoke_structured(self.structured_crit, self.critic_client, Critique, system_prompt, user_prompt,)
                )
            except Exception as e:
                self._log_failure(system_prompt, user_prompt, e)
                raise

    def build_validation_prompt(self, question, chunks) -> str:
        return build_validation_prompt(question, chunks)


    async def validate_batch(
        self,
        questions: list[EvaluationQuestion],
        chunk_lookup: dict[str, dict[str, Any]],
    ) -> list[tuple[EvaluationQuestion, Critique, bool]]:
        """
        Validate questions in parallel. Concurrency is capped by the
        semaphore + rate limiter, so this safely stays under OpenRouter
        free-tier quotas while still being much faster than the sync path.
        """


        build_prompt = build_validation_prompt
        # build_prompt = QuestionValidator().build_validation_prompt

        async def _one(
            q: EvaluationQuestion,
        ) -> tuple[EvaluationQuestion, Critique, bool]:
            source_chunks = [
                chunk_lookup[item.chunk_id]
                for item in q.relevant_chunks
                if item.chunk_id in chunk_lookup
            ]
            if not source_chunks:
                return (
                    q,
                    Critique(
                        answerable=False,
                        answer_supported=False,
                        chunks_correct=False,
                        missing_information=True,
                        outside_knowledge=False,
                        quality_score=0.0,
                        reason="No valid source chunks found",
                    ),
                    False,
                )
            try:
                prompt = build_prompt(q, source_chunks)
                critique = await self.critique_question(SYSTEM_PROMPT, prompt)

                ok = QuestionValidator._is_valid(critique)
                return q, critique, ok
            except Exception as e:  # noqa: BLE001
                return (
                    q,
                    Critique(
                        answerable=False,
                        answer_supported=False,
                        chunks_correct=False,
                        missing_information=False,
                        outside_knowledge=False,
                        quality_score=0.0,
                        reason=f"Validation error: {e}",
                    ),
                    False,
                )

        return list(await asyncio.gather(*(_one(q) for q in questions)))



    @staticmethod
    def _log_failure(system_prompt: str, user_prompt: str, exc: Exception) -> None:
        log_dir = Path("logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }
        with open(log_dir / "llm_failures.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


__all__ = ["AsyncLLMClient", "AsyncRateLimiter"]


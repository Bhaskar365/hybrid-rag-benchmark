
import json
import logging
import math
import random
from collections import Counter, defaultdict, deque
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from config.settings import settings
from evaluation.calibration import calibrate_critic
from evaluation.checkpoint_manager import CheckpointManager
from evaluation.chunk_sampler import ChunkSampler
from evaluation.config import (
    ANSWER_AGREEMENT_THRESHOLD,
    DEV_PATH,
    FINAL_DIR,
    GENERATED_DIR,
    PROJECT_ROOT,
    QUESTION_DISTRIBUTION,
    TEST_FRACTION,
    TEST_PATH,
    GenerationConfig,
)
from evaluation.deduplicator import QuestionDuplicator
from evaluation.llm_client import LLMClient
from evaluation.prefilter import prefilter_reason
from evaluation.question_generator import QuestionGenerator
from evaluation.question_validator import QuestionValidator
from evaluation.schemas import (
    EvaluationQuestion,
    GenerationMetrics,
    GenerationStatus,
    RelevantChunk,
)
from evaluation.splitter import stratified_split

logger = logging.getLogger(__name__)

UNANSWERABLE_FRACTION = 0.10
MULTI_SOURCE_TYPES = {"multi_chunk", "comparison", "reasoning"}


def _distribute(distribution: dict[str, float], n:int) -> list[str]:
    if n <=0 or not distribution:
        return []

    exact = { key: n * ratio for key,ratio in distribution.items() }
    alloc = { key: int(math.floor(value)) for key, value in exact.items() }
    remainder = n - sum(alloc.values())
    order = sorted(distribution, key=lambda k: exact[k] - alloc[k], reverse=True)

    for i in range(remainder):
        alloc[order[i % len(order)]] += 1

    return [key for key, count in alloc.items() for _ in range(count)]


class ProgressCallback:
    def __init__(self):
        self._callbacks: list[Callable] = []

    def register(self, callback: Callable):
        self._callbacks.append(callback)

    def notify(self, **kwargs):
        for callback in self._callbacks:
            try:
                callback(**kwargs)
            except Exception as e:
                logger.error(f"Callback notification error: {e}")


class DatasetBuilder:
    def __init__(self, config: GenerationConfig|None = None, seed:int|None=42, validate_inline:bool=False):
        self._llm = LLMClient()
        self.config = config or GenerationConfig()
        self._seed = seed
        self._rng = random.Random(seed)
        self._validate_inline = validate_inline

        self.sampler = ChunkSampler(seed=seed)
        self.generator = QuestionGenerator(llm=self._llm)
        self.validator = QuestionValidator(llm=self._llm)
        self.deduplicator = QuestionDuplicator(semantic_threshold=self.config.semantic_duplicate_threshold, seed=seed, llm=self._llm)
        self.checkpoint_manager = CheckpointManager()
        self.metrics = GenerationMetrics()
        self.progress = ProgressCallback()
        self._chunk_lookup: dict[str, dict[str, any]] = {}
        self._accepted_counts: dict[str, int] = defaultdict(int)
        self._prefilter_reasons: Counter = Counter()

    def verify_multi_source(self, questions, chunk_lookup):

        targets = [ q for q in questions if len(q.relevant_chunks) > 1 ]
        if not targets:
            return questions

        logger.info("Verifying %d multi-source questions require every chunk", len(targets))

        for question in targets:
            sufficient = [
                item.chunk_id
                for item in question.relevant_chunks
                if (chunk:=chunk_lookup.get(item.chunk_id))
                and self.validator.answerable_from_single_chunk(question, chunk)
            ]

            if not sufficient:
                continue

            keep = sufficient[0]
            original_type = question.question_type
            question.relevant_chunks = [
                item for item in question.relevant_chunks if item.chunk_id == keep
            ]

            if question.question_type in MULTI_SOURCE_TYPES:
                question.question_type = "single_chunk"

            question.generation_metadata["multi_source_verification"] = {
                "single_chunk_sufficient": sufficient,
                "demoted_from": original_type,
                "pruned_to": keep
            }

            self.metrics.total_multi_source_demoted += 1

        logger.info("Demoted/pruned %d questions", self.metrics.total_multi_source_demoted)
        return questions


    def _generate_multi_chunk_batch(self, chunks: list[dict[str, any]], batch_size:int, qtype:str) -> list[EvaluationQuestion]:
        """Generate and validate multi-chunk questions."""

        GROUP_SIZE_BY_TYPE = {
            "multi_chunk": 2,
            "comparison": 2,
            "conceptual": 3,
            "reasoning": 3
        }

        group_size = GROUP_SIZE_BY_TYPE.get(qtype, 2)
        groups = (
            self.sampler.sample_multi_chunk_groups(chunks, batch_size, group_size,)
        )
        valid_questions: list[EvaluationQuestion] = []

        for group_index, group in enumerate(groups):
            if not group:
                continue

            self._save_debug_log(
                "multi_chunk_group", {
                    "group_index": group_index,
                    "question_type": qtype,
                    "group_size": len(group),
                    "chunks": group,
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }
            )

            try:
                batch = self.generator.generate(chunks=group, num_questions=1, question_type=qtype,)
                generated_questions = batch.questions

                self._save_debug_log(
                    "generation_success",
                    {
                        "question_type": qtype,
                        "group": group,
                        "generated_questions": [
                            q.model_dump(mode="json")
                            for q in generated_questions
                        ]
                    }
                )

                self.metrics.total_generated += len(generated_questions)

                if not self._validate_inline:
                    valid_questions.extend(generated_questions)
                    continue

                validated = self._validate_batch(generated_questions)
                valid_questions.extend(validated)

            except Exception as e:
                self.metrics.total_failed += 1
                self._save_debug_log(
                    "generation_failure",
                    {
                        "question_type": qtype,
                        "group": group,
                        "error": str(e),
                        "exception_type": type(e).__name__,
                    },
                )
                logger.exception(
                    f"Failed to generate "
                    f"multi-chunk question: {e}"
                )
                continue

        return valid_questions


    def _generate_single_chunk_batch(self,
                                     chunks: list[dict[str, any]],
                                     batch_size: int,
                                     used_chunk_ids: set) -> list[EvaluationQuestion]:
        if not chunks:
            return []

        sampled = self.sampler.sample_single_chunks(chunks, batch_size * 2, exclude_ids=used_chunk_ids)

        if len(sampled) < batch_size:
            sampled = self.sampler.sample_single_chunks(chunks, batch_size)

        if not sampled:
            logger.warning("No chunks were sampled.")
            return []

        sampled = sampled[:batch_size]

        batch = self.generator.generate(chunks=sampled, num_question=len(sampled), question_type="single_chunk")

        generated_questions = batch.questions
        self.metrics.total_generated += len(generated_questions)

        if not self._validate_inline:
            return generated_questions

        logger.debug(
            f"Generated {len(generated_questions)} "
            f"single-chunk questions"
        )

        valid = self._validate_batch(generated_questions)

        for question in valid:
            for relevant_chunk in (
                question.relevant_chunks
            ):
                if hasattr(relevant_chunk, "chunk_id"):
                    used_chunk_ids.add(relevant_chunk.chunk_id)

        return valid


    def _validate_batch(self, questions: list[EvaluationQuestion]) -> list[EvaluationQuestion]:
        if not questions:
            return []

        results = self.validator.validate_batch(questions, self._chunk_lookup)
        valid: list[EvaluationQuestion] = []
        reasons: Counter = Counter()
        scores: Counter = Counter()

        for question, critique, is_valid in results:
            scores[f"{critique.quality_score:.2f}"] += 1

            if is_valid:
                question.status = GenerationStatus.GENERATED
                valid.append(question)
                self.metrics.total_valid += 1
                continue

            question.status = GenerationStatus.REJECTED
            self.metrics.total_rejected += 1

            validation_meta = question.generation_metadata.get("validation", {})
            agreement = validation_meta.get("blind_answer_agreement")

            if(agreement is not None and agreement < ANSWER_AGREEMENT_THRESHOLD and self.validator._is_valid(critique)):
                self.metrics.total_blind_answer_rejected += 1
                reasons["blind_answer_disagreement"] += 1
                logger.info(
                        "Rejected %s on blind-answer disagreement (%.2f < %.2f): %r",
                        question.question_id, agreement, ANSWER_AGREEMENT_THRESHOLD,
                        validation_meta.get("blind_answer", "")[:120],
                    )
                continue

            for tag in self.validator.failure_tags(critique):
                reasons[tag] += 1

            logger.info(
                    "Rejected %s (score=%.2f): %s",
                    question.question_id, critique.quality_score, critique.reason,
                )

        for tag, count in reasons.items():
            self.metrics.rejection_reasons[tag] = (
                self.metrics.rejection_reasons.get(tag, 0) + count
            )

        for bucket, count in scores.items():
            self.metrics.score_histogram[bucket] = (
                self.metrics.score_histogram.get(bucket, 0) + count
            )

        logger.info("Rejection reasons this batch: %s", dict(reasons))

        if scores:
            top_score, top_count = scores.most_common(1)[0]
            if top_count / sum(scores.values()) > 0.60:
                logger.error(
                    "%d/%d critiques returned quality_score=%s. The critic is "
                    "emitting a constant, not evaluating. Treat the pass rate "
                    "as invalid.",
                    top_count, sum(scores.values()), top_score
                )

        return valid

    def _generate_incremental(self, chunks, target, existing_questions):
        starting_count = len(existing_questions)
        valid_questions = list(existing_questions)

        attempts = 0
        since_checkpoint = 0
        used_chunk_ids:set = set()

        desired = max(1, int(target * self.config.over_generation_factor))
        max_attempts = min(self.config.max_attempts, desired)

        goal = self.config.target_questions if self._validate_inline else desired

        type_queue = deque(_distribute(QUESTION_DISTRIBUTION, max_attempts))
        self._rng.shuffle(type_queue)

        logger.info(
            "Generating %d questions (goal %d, budget %d attempts, inline=%s, mix %s)",
            target, goal, max_attempts, self._validate_inline,
            {k: f"{v:.0%}" for k, v in QUESTION_DISTRIBUTION.items()},
        )

        try:
            while len(valid_questions) < goal and type_queue:
                qtype = type_queue.popleft()
                attempts += 1
                self.metrics.total_attempted += 1

                remaining = goal - len(valid_questions)
                batch_size = min(self.config.batch_size, max(1, remaining))

                logger.debug("Attempt %d: type=%s batch_size=%d", attempts, qtype, batch_size)

                try:
                    if qtype == "single_chunk":
                        new_valid = self._generate_single_chunk_batch(chunks=chunks, batch_size=batch_size, used_chunk_ids=used_chunk_ids)
                    else:
                        new_valid = self._generate_multi_chunk_batch(chunks=chunks, batch_size=batch_size, qtype=qtype)

                    if new_valid:
                        valid_questions.extend(new_valid)
                        since_checkpoint += len(new_valid)
                        for q in new_valid:
                            self._accepted_counts[q.question_type] += 1

                    if (self.config.enable_checkpointing and since_checkpoint >= self.config.checkpoint_interval):
                        self._save_checkpoint(valid_questions)
                        since_checkpoint = 0

                    self.progress.notify(
                        valid_count=len(valid_questions),
                        target=goal,
                        attempts=attempts,
                        success_rate=len(valid_questions) / max(1, attempts)
                    )

                except Exception as e:
                    self.metrics.total_failed += 1
                    logger.exception("Batch failed on attempt %d: %s", attempts, e)
                    continue

        except KeyboardInterrupt:
            logger.warning("interrupted; saving checkpoint before exit")
            self._save_checkpoint(valid_questions)
            raise

        finally:
            if self.config.enable_checkpointing and valid_questions:
                self._save_checkpoint(valid_questions)

        if not type_queue and len(valid_questions) < goal:
            logger.warning(
                "Attempt budget exhausted (%d) with %d/%d. Raise "
                "OVER_GENERATION_FACTOR or check the rejection reasons.",
                max_attempts, len(valid_questions), goal,
            )

        logger.info("Achieved type mix: %s", dict(Counter(q.question_type for q in valid_questions)))
        return valid_questions[starting_count:]


    def validate(self, questions, chunk_lookup) -> list[EvaluationQuestion]:
        if not questions:
            return []

        self._chunk_lookup = chunk_lookup or self._chunk_lookup
        valid: list[EvaluationQuestion] = []
        batch_size = max(1, self.config.batch_size)
        total_batches = (len(questions) + batch_size-1) // batch_size

        logger.info("Validating %d questions in %d batches of %d", len(questions), total_batches, batch_size)

        for index in range(0, len(questions), batch_size):
            batch = questions[index: index + batch_size]
            batch_number = index // batch_size + 1

            try:
                valid.extend(self._validate_batch(batch))
            except Exception as error:
                self.metrics.total_failed += len(batch)
                logger.exception("Validation batch %d/%d failed: %s", batch_number, total_batches, error)
                continue

            logger.info("Validation batch %d/%d done - %d valid so far", batch_number, total_batches, len(valid))

        logger.info("Validation accepted %d/%d (%.1f%%)", len(valid), len(questions), 100.0 * len(valid) / max(1, len(questions)))

        return valid


    def build(self, chunks, resume_from_checkpoint:bool = True):

        logger.info("Starting dataset generation with config: %s", self.config)
        self._chunk_lookup = {
            c["chunk_id"]: c for c in chunks if "chunk_id" in c
        }

        logger.info("Chunk lookup contains %d chunks", len(self._chunk_lookup))
        raw_questions: list[EvaluationQuestion] = []

        if resume_from_checkpoint:
            try:
                checkpoint = self.checkpoint_manager.load()
            except Exception as e:
                logger.warning("Could not load checkpoint: %s", e)
                checkpoint = None
            if checkpoint:
                logger.info("Resuming from checkpoint with %d questions", len(checkpoint.questions))
                raw_questions = list(checkpoint.questions)
                self.metrics = checkpoint.metrics

        remaining = self.config.target_questions - len(raw_questions)

        if remaining > 0:
            raw_questions.extend(self._generate_incremental(chunks=chunks, target=remaining, existing_questions=raw_questions))

        self.save_jsonl(raw_questions, GENERATED_DIR / "raw_questions.jsonl")

        after_exact = self.deduplicator.exact_deduplicate(raw_questions)
        self.metrics.total_exact_duplicates = len(raw_questions) - len(after_exact)

        deduped = self.deduplicator.semantic_deduplicate(after_exact)
        self.metrics.total_semantic_duplicates = len(after_exact) - len(deduped)

        logger.info(
            "Dedup: %d -> %d (exact %d, semantic %d @ threshold %.2f)",
            len(raw_questions), len(deduped),
            self.metrics.total_exact_duplicates,
            self.metrics.total_semantic_duplicates,
            self.config.semantic_duplicate_threshold,
        )

        filtered = self.prefilter(deduped, self._chunk_lookup)
        self.save_jsonl(filtered, GENERATED_DIR / "prefiltered_questions.jsonl")

        self.metrics.calibration_rejection_rate = calibrate_critic(
            self.validator,
            filtered,
            chunks,
            rng=self._rng,
            abort_on_failure=True
        )

        filtered = self.verify_multi_source(filtered, self._chunk_lookup)

        if self._validate_inline:
            logger.info("validate_inline=True - skipping the batched critique pass")
            valid_questions = filtered
        else:
            valid_questions = self.validate(filtered, self._chunk_lookup)

        self.save_jsonl(valid_questions, GENERATED_DIR / "validated_questions.jsonl")

        if len(valid_questions) < self.config.target_questions:
            logger.warning("Only %d of %d target questions survived the gates", len(valid_questions), self.config.target_questions)

        valid_questions = valid_questions[:self.config.target_questions]
        n_unans = int(len(valid_questions) * UNANSWERABLE_FRACTION)

        if n_unans:
            unans = self._build_unanswerable_slice(valid_questions, chunks, n_unans)
            valid_questions.extend(unans)
            logger.info("Added %d synthetic unanswerable questions", len(unans))

        dev_set, test_set = self.split(valid_questions)
        self.metrics.end_time = datetime.now(timezone.utc)
        self.metrics.prefilter_reasons = dict(self._prefilter_reasons)
        self._save_datasets(dev_set, test_set)
        self._log_final_metrics()
        return dev_set, test_set


    @staticmethod
    def save_jsonl(questions: list[EvaluationQuestion], path:Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for question in questions:
                f.write(question.model_dump_json() + "\n")


    def split(self, questions):
        return stratified_split(questions, TEST_FRACTION, self._rng)

    def _save_checkpoint(self, questions: list[EvaluationQuestion]):
        logger.info(
            f"Saving checkpoint with "
            f"{len(questions)} questions"
        )

        self.checkpoint_manager.save(questions=questions, metrics=self.metrics, config=asdict(self.config))


    def prefilter(self, questions, chunk_lookup):
        survivors, reasons = [], Counter()
        for question in questions:
            tag = prefilter_reason(question, chunk_lookup)
            if tag is None:
                survivors.append(question)
                continue

            question.status = GenerationStatus.REJECTED
            question.generation_metadata['prefilter_rejection'] = tag
            reasons[f"prefilter_{tag}"] += 1
            self.metrics.total_rejected += 1
            self.metrics.total_prefilter_rejected += 1

        self._prefilter_reasons.update(reasons)

        logger.info(
            "Pre-filter: %d -> %d (%d rejected at zero LLM cost) %s",
            len(questions), len(survivors), len(questions) - len(survivors),
            dict(reasons),
        )

        return survivors


    def _build_unanswerable_slice(self, questions, chunks, n):
        """Questions whose declared chunks genuinely do not contain the answer.
        Reuses the negative-control construction: take a validated question and
        swap in an unrelated chunk as the declared source. The question stays
        well-formed; only the grounding is removed.
        """
        out = []
        for q in self._rng.sample(questions, min(n, len(questions))):
            declared = { c.chunk_id for c in q.relevant_chunks }
            candidates = [ c for c in chunks if c['chunk_id'] not in declared ]
            if not candidates:
                continue
            unrelated = self._rng.choice(candidates)
            clone = q.model_copy(deep=True)
            clone.question_id = str(uuid4())
            clone.relevant_chunks = [RelevantChunk(chunk_id=unrelated['chunk_id'])]
            clone.answerable_from_context = False
            clone.generation_metadata['synthetic_unanswerable'] = True
            out.append(clone)
        return out


    def _save_datasets(self, dev_set: list[EvaluationQuestion], test_set: list[EvaluationQuestion]):
        """Save final datasets and metadata."""
        FINAL_DIR.mkdir(parents=True, exist_ok=True)
        self.save_jsonl(dev_set, DEV_PATH)
        self.save_jsonl(test_set, TEST_PATH)

        metadata = {
            "dev_size": len(dev_set),
            "test_size": len(test_set),
            "total": len(dev_set) + len(test_set),
            "seed": self._seed,
            "generation_model": settings.llm.generation_model,
            "critic_model": settings.llm.critic_model,
            "metrics": self.metrics.model_dump(),
            "config": asdict(self.config),
            "achieved_distribution": dict(self._accepted_counts),
            "corpus_chunks": len(self._chunk_lookup)
        }

        with open(FINAL_DIR / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=str)

        logger.info(f"Saved datasets to {FINAL_DIR}")


    def _log_final_metrics(self):
        """Log final generation statistics."""

        logger.info("=" * 50)
        logger.info("GENERATION COMPLETE")
        logger.info("=" * 50)

        logger.info(
            f"Total attempted: "
            f"{self.metrics.total_attempted}"
        )

        logger.info(
            f"Total generated: "
            f"{self.metrics.total_generated}"
        )

        logger.info(
            f"Total valid: "
            f"{self.metrics.total_valid}"
        )

        logger.info(
            f"Total rejected: "
            f"{self.metrics.total_rejected}"
        )

        logger.info(
            f"Total failed: "
            f"{self.metrics.total_failed}"
        )

        logger.info(
            f"Success rate: "
            f"{self.metrics.success_rate:.2%}"
        )

        logger.info(
            f"Duration: "
            f"{self.metrics.duration_seconds:.2f}s"
        )

        total = max(1, sum(self._accepted_counts.values()))


        logger.info("Target mix:   %s",
                    {k: f"{v:.0%}" for k, v in QUESTION_DISTRIBUTION.items()})

        logger.info("Achieved mix: %s",
                    {k: f"{c/total:.0%}"
                     for k, c in sorted(self._accepted_counts.items())})

        logger.info("Pre-filter rejections: %s", dict(self._prefilter_reasons))
        logger.info("Blind-answer rejections: %d", self.metrics.total_blind_answer_rejected)
        logger.info("Multi-source demotions: %d", self.metrics.total_multi_source_demoted)

        if self.metrics.calibration_rejection_rate is not None:
            logger.info("Critic calibration rejection rate: %.1f%%", 100.0 * self.metrics.calibration_rejection_rate)

        logger.info("=" * 50)


    def _save_debug_log(self, event_type:str, data:dict):
        """Append a debug event to a JSONL file."""

        log_dir = PROJECT_ROOT / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        log_path = log_dir / "dataset_generation.jsonl"

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            **data,
        }

        with open(log_path, "a", encoding="utf-8",) as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str,)+ "\n")




import gzip
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from evaluation.config import ENABLE_CHECKPOINTING, GENERATED_DIR
from evaluation.exceptions import CheckpointError
from evaluation.schemas import Checkpoint

logger = logging.getLogger(__name__)

class CheckpointManager:

    def __init__(self, checkpoint_dir: Path | None = None):
        self.checkpoint_dir = checkpoint_dir or GENERATED_DIR / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._current_checkpoint: Path | None = None


    def save(self, questions, metrics, config, checkpoint_name=None) -> Path|None:
        if not ENABLE_CHECKPOINTING:
            return None

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        path = self.checkpoint_dir / (checkpoint_name or f"checkpoint_{stamp}.json.gz")

        checkpoint = Checkpoint(questions=questions, metrics=metrics, config=config)
        tmp = path.with_suffix(".tmp")

        try:
            with gzip.open(tmp, "wt", encoding="utf-8") as f:
                f.write(checkpoint.model_dump_json())

            tmp.replace(path)
            self._current_checkpoint = path
            self.cleanup_old_checkpoint(keep=5)
            logger.info("Saved checkpoint: %s", path)
            return path

        except Exception as e:
            tmp.unlink(missing_ok=True)
            raise CheckpointError(f"Failed to save checkpoint: {e}") from e


    def load(self, checkpoint_path: Path|None = None) -> Checkpoint | None:
        path = checkpoint_path or self._get_latest_checkpoint()

        if not path or not path.exists():
            return None

        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                data = json.load(f)

                checkpoint = Checkpoint(**data)
                logger.info(f"Loaded checkpoint: {path} "
                       f"({len(checkpoint.questions)} questions, "
                       f"metrics: {checkpoint.metrics.model_dump()})")

                return checkpoint

        except Exception as e:
            # from e: the cause names which step failed - gzip, JSON or
            # pydantic - and where. Without it you get a message and no line.
            raise CheckpointError(f"Failed to load checkpoint: {e}") from e


    def _get_latest_checkpoint(self) -> Path|None:
        checkpoints = sorted(
            self.checkpoint_dir.glob("checkpoint_*.json.gz"),
            key=lambda p:p.stat().st_mtime,
            reverse=True
        )

        return checkpoints[0] if checkpoints else None


    def list_checkpoint(self) -> list[Path]:
        return sorted(
            self.checkpoint_dir.glob("checkpoint_*.json.gz"),
            key= lambda p:p.stat().st_mtime,
            reverse=True
        )

    def cleanup_old_checkpoint(self, keep:int=5):
        checkpoints = self.list_checkpoint()

        for old in checkpoints[keep:]:
            old.unlink()
            logger.info(f"Removed old checkpoint: {old}")

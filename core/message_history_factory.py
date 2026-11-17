
"""
Message History Factory Pattern Implementation.
Supports seamless switching between in-memory (development) and Redis (production) storage.
Demonstrates session management and state persistence patterns.
"""

import logging
from typing import List, Dict, Optional

from abc import ABC, abstractmethod
from config.settings import settings
from langchain_core.messages import BaseMessage

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory

import uuid

DEFAULT_USER_ID = "anonymous"
MAX_CACHED_SESSIONS = 1000

logger = logging.getLogger(__name__)


try:
    from langchain_community.chat_message_histories import RedisChatMessageHistory
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    RedisChatMessageHistory = None


class BaseMessageHistory(ABC):
    """Abstract base for message history implementations."""

    @abstractmethod
    def add_message(self, message: BaseMessage) -> None:
        """Add a message to history."""
        pass

    @abstractmethod
    def get_messages(self) -> List[BaseMessage]:
        """Retrieve all messages."""
        pass


    @abstractmethod
    def clear(self) -> None:
        """Clear all messages"""
        pass


class MemoryMessageHistory(BaseMessageHistory):
    """
    In-memory message history.
    Fast, zero dependencies, but data is lost on restart.
    Ideal for development and single-session demos.
    """

    def __init__(self, session_id:str):
        self.session_id = session_id
        self._messages: List[BaseMessage] = []
        self._history = InMemoryChatMessageHistory()
        logger.info(f"In-Memory History initialized for session: {session_id[:8]}...")


    def add_message(self, message: BaseMessage) -> None:
        self._history.add_message(message)


    def get_messages(self) -> List[BaseMessage]:
        return list(self._history.messages)


    def clear(self) -> None:
        self._history.clear()


    def to_langchain_history(self) -> BaseChatMessageHistory:
        return self._history


class RedisMessageHistory(BaseMessageHistory):
    """
    Redis-backed message history.
    Persistent, distributed, scalable.
    Ideal for production multi-user deployments.
    """

    def __init__(self, session_id: str, user_id: str=DEFAULT_USER_ID):
        
        if not REDIS_AVAILABLE:
            raise ImportError(
                "Redis packages not installed. "
                "Run: pip install redis langchain-community"
            )

        self.session_id = session_id
        self.user_id = user_id
        self.config = settings.message_history

        self.key = f"{self.config.redis_key_prefix}:{user_id}:{session_id}"

        self._history = RedisChatMessageHistory(
            session_id=self.key,
            url=self.config.redis_url,
            ttl=self.config.redis_ttl
        )


    def add_message(self, message: BaseMessage) -> None:
        self._history.add_message(message)


    def get_message(self) -> List[BaseMessage]:
        return self._history.messages


    def clear(self) -> None:
        self._history.clear()
        logger.info(f"Redis cleared: {self.key}")


    def to_langchain_history(self) -> BaseChatMessageHistory:
        """Return LangChain-compatible history object."""
        return self._history


class MessageHistoryFactory:
    """
    Factory for creating message history instances.
    Demonstrates session isolation and multi-tenancy patterns.
    """

    _histories: Dict[str, BaseMessageHistory] = {}

    @classmethod
    def create(cls, session_id: Optional[str]=None, user_id:str=DEFAULT_USER_ID, history_type:Optional[str]=None) -> BaseMessageHistory:
        """
        Create a message history instance.
        
        Args:
            session_id: Unique session identifier (auto-generated if None)
            user_id: User identifier for multi-tenant isolation
            history_type: "memory" or "redis" (defaults to settings)
        
        Returns:
            BaseMessageHistory implementation
        """

        history_type = history_type or settings.message_history.store_type
        session_id = session_id or str(uuid.uuid4)

        cache_key = f"{history_type}:{user_id}:{session_id}"

        if len(cls._histories) >= MAX_CACHED_SESSIONS:
            cls._histories.popitem(last=False)

        if history_type == "redis":
            try:
                history = RedisMessageHistory(session_id, user_id)
                cls._histories[cache_key] = history
                return history
            except Exception as e:
                logger.error(f"Redis connection failed: {e}")
                logger.error("Falling back to In-Memory...")
                history_type = "memory"


        history = MemoryMessageHistory(session_id)
        cls._histories[cache_key] = history
        return history


    @classmethod
    def get_session_history(cls, session_id:str, user_id:str=DEFAULT_USER_ID):
        """
        Convenience method for LangChain's RunnableWithMessageHistory.
        Returns a LangChain-compatible history object.
        """

        history = cls.create(session_id, user_id)
        return history.to_langchain_history()


    @classmethod
    def clear_cache(cls):
        """Clear all cached histories."""
        cls._histories.clear()
        logger.info("Message history cache cleared")


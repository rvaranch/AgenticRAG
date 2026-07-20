import logging
from abc import ABC, abstractmethod
from collections import defaultdict, deque

from app.core.config import settings
from app.memory.models import Turn

logger = logging.getLogger(__name__)


class SessionStore(ABC):
    """Abstract conversation store, keyed by session_id.

    Swapping the backend (Redis, Postgres, ...) means writing a new subclass;
    callers only ever depend on this interface.
    """

    @abstractmethod
    def append_turn(self, session_id: str, turn: Turn) -> None: ...

    @abstractmethod
    def get_turns(self, session_id: str) -> list[Turn]:
        """Return the stored rolling window of turns, oldest first."""

    @abstractmethod
    def replace_turns(self, session_id: str, turns: list[Turn]) -> None:
        """Overwrite the stored turns, e.g. after condensing older ones into a summary."""

    @abstractmethod
    def get_summary(self, session_id: str) -> str | None: ...

    @abstractmethod
    def set_summary(self, session_id: str, summary: str) -> None: ...

    @abstractmethod
    def clear(self, session_id: str) -> None: ...


class InMemorySessionStore(SessionStore):
    def __init__(self, max_turns: int | None = None) -> None:
        self._max_turns = max_turns or settings.session_max_turns
        self._turns: dict[str, deque] = defaultdict(lambda: deque(maxlen=self._max_turns))
        self._summaries: dict[str, str] = {}

    def append_turn(self, session_id: str, turn: Turn) -> None:
        self._turns[session_id].append(turn)

    def get_turns(self, session_id: str) -> list[Turn]:
        return list(self._turns.get(session_id, []))

    def replace_turns(self, session_id: str, turns: list[Turn]) -> None:
        self._turns[session_id] = deque(turns, maxlen=self._max_turns)

    def get_summary(self, session_id: str) -> str | None:
        return self._summaries.get(session_id)

    def set_summary(self, session_id: str, summary: str) -> None:
        self._summaries[session_id] = summary

    def clear(self, session_id: str) -> None:
        self._turns.pop(session_id, None)
        self._summaries.pop(session_id, None)


class RedisSessionStore(SessionStore):
    _TURNS_KEY = "rag:session:{}:turns"
    _SUMMARY_KEY = "rag:session:{}:summary"

    def __init__(self, redis_client, max_turns: int | None = None) -> None:
        self._redis = redis_client
        self._max_turns = max_turns or settings.session_max_turns

    def append_turn(self, session_id: str, turn: Turn) -> None:
        key = self._TURNS_KEY.format(session_id)
        self._redis.rpush(key, turn.model_dump_json())
        self._redis.ltrim(key, -self._max_turns, -1)

    def get_turns(self, session_id: str) -> list[Turn]:
        raw = self._redis.lrange(self._TURNS_KEY.format(session_id), 0, -1)
        return [Turn.model_validate_json(item) for item in raw]

    def replace_turns(self, session_id: str, turns: list[Turn]) -> None:
        key = self._TURNS_KEY.format(session_id)
        pipe = self._redis.pipeline()
        pipe.delete(key)
        if turns:
            pipe.rpush(key, *(turn.model_dump_json() for turn in turns))
        pipe.execute()

    def get_summary(self, session_id: str) -> str | None:
        value = self._redis.get(self._SUMMARY_KEY.format(session_id))
        if value is None:
            return None
        return value.decode() if isinstance(value, bytes) else value

    def set_summary(self, session_id: str, summary: str) -> None:
        self._redis.set(self._SUMMARY_KEY.format(session_id), summary)

    def clear(self, session_id: str) -> None:
        self._redis.delete(self._TURNS_KEY.format(session_id), self._SUMMARY_KEY.format(session_id))


_default_store: SessionStore | None = None


def get_default_session_store() -> SessionStore:
    global _default_store
    if _default_store is not None:
        return _default_store

    if settings.use_redis_session_store:
        try:
            import redis

            client = redis.Redis.from_url(settings.redis_url, socket_connect_timeout=1)
            client.ping()
            _default_store = RedisSessionStore(client)
            return _default_store
        except Exception:
            logger.warning(
                "Redis unavailable at %s; falling back to in-memory session store", settings.redis_url
            )

    _default_store = InMemorySessionStore()
    return _default_store

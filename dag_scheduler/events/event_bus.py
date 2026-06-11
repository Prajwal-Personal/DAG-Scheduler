import asyncio
import logging
from typing import Callable, List
from ..models.events import TaskEvent
from ..models.enums import EventType

logger = logging.getLogger(__name__)

class EventBus:
    """
    Lightweight asyncio-based pub/sub.
    Workers put() TaskEvents; Scheduler get()s them via the shared queue.

    For this project a single asyncio.Queue shared between workers and the
    scheduler is sufficient. The EventBus wraps it with typed helpers and
    optional listener callbacks for logging/monitoring.

    Connections:
      - Executor / Worker: calls put_event()
      - Scheduler:         calls get_event() (or uses the queue directly)
      - CLI / Dashboard:   can register listeners via add_listener()
    """

    def __init__(self, maxsize: int = 0):
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._listeners: List[Callable[[TaskEvent], None]] = []

    async def put_event(self, event: TaskEvent) -> None:
        await self.queue.put(event)
        for listener in self._listeners:
            try:
                listener(event)
            except Exception as e:
                logger.warning("EventBus listener error: %s", e)

    async def get_event(self) -> TaskEvent:
        return await self.queue.get()

    def add_listener(self, fn: Callable[[TaskEvent], None]) -> None:
        """Register a synchronous callback, called on every event."""
        self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[TaskEvent], None]) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    @classmethod
    def replay_from_log(cls, log_path: str):
        """Read a persistent event log and simulate passing to a new bus."""
        import json
        bus = cls()
        with open(log_path, 'r') as f:
            for line in f:
                if not line.strip(): continue
                data = json.loads(line)
                # Create a mock TaskEvent, ignoring result payload
                event = TaskEvent(
                    event_type=EventType(data["type"]),
                    task_id=data["task_id"],
                    timestamp=data["timestamp"],
                    result=data.get("result"),
                    error=data.get("error")
                )
                # notify listeners directly (synchronously)
                for listener in bus._listeners:
                    listener(event)
        return bus

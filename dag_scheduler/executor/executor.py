import asyncio
import logging
from ..models.node import Node
from ..events.event_bus import EventBus
from .worker import run_task

logger = logging.getLogger(__name__)

class Executor:
    """
    Dispatches tasks to async workers.
    Creates one asyncio Task per dispatched node.
    The asyncio event loop handles concurrency — no threads needed for I/O-bound tasks.
    For CPU/GPU-bound tasks, run_task uses run_in_executor internally.

    Connections:
      - Scheduler calls dispatch() for each task
      - Worker puts completion events on event_bus (read by Scheduler)
    """

    def __init__(self):
        self._active_tasks: dict = {}   # task_id → asyncio.Task

    async def dispatch(self, node: Node, event_bus: EventBus) -> None:
        """Fire-and-forget: creates an asyncio task, does not await it."""
        if node.id in self._active_tasks:
            logger.warning("Task %s already running — skipping double dispatch", node.id)
            return
        task = asyncio.create_task(run_task(node, event_bus), name=f"task-{node.id}")
        self._active_tasks[node.id] = task
        task.add_done_callback(lambda t: self._active_tasks.pop(node.id, None))
        logger.debug("Dispatched async task: %s", node.id)

    async def cancel_all(self) -> None:
        """Emergency stop — cancel all running workers."""
        for task in list(self._active_tasks.values()):
            task.cancel()
        await asyncio.gather(*self._active_tasks.values(), return_exceptions=True)
        self._active_tasks.clear()

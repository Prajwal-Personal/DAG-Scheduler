import asyncio
import logging
import time
import random
from typing import Optional

from ..models.enums import TaskStatus, EventType
from ..models.events import TaskEvent
from ..dag.dag import DAG
from ..resources.resource_manager import ResourceManager
from ..cache.cache_index import CacheIndex
from ..cache.key_builder import KeyBuilder
from ..executor.executor import Executor
from ..events.event_bus import EventBus
from ..monitoring.metrics import MetricsCollector
from .priority_queue import ThreadSafePriorityQueue
from .heuristic import Heuristic

logger = logging.getLogger(__name__)

class Scheduler:
    """
    Main scheduling loop.

    Responsibilities:
      - Maintain the ready_queue (min-heap)
      - Each tick: pop best task, check cache, check resources, dispatch
      - Listen to EventBus for task completions and update DAG state
      - Re-enqueue children when parent completes
      - Handle retries with exponential back-off
      - Update ResourceManager on alloc/release

    Connections (injected via __init__):
      dag              → source of node metadata and in_degree
      resource_manager → allocate/release CPU/GPU slots
      cache_index      → lookup before dispatch, store after completion
      executor         → dispatch a task to a worker
      event_bus        → subscribe to TaskEvents
    """

    RETRY_BASE_DELAY = 2.0   # seconds; back-off = RETRY_BASE_DELAY ** retry_count

    def __init__(
        self,
        dag: DAG,
        resource_manager: ResourceManager,
        cache_index: CacheIndex,
        executor: Executor,
        event_bus: EventBus,
        metrics: Optional[MetricsCollector] = None,
        heuristic: Optional[Heuristic] = None,
        tick_interval: float = 0.05,  # seconds between scheduler ticks
    ):
        self.dag              = dag
        self.rm               = resource_manager
        self.cache            = cache_index
        self.executor         = executor
        self.event_bus        = event_bus
        self.metrics          = metrics or MetricsCollector()
        self.heuristic        = heuristic or Heuristic()
        self.tick_interval    = tick_interval

        self._ready_queue     = ThreadSafePriorityQueue()
        self._key_builder     = KeyBuilder()
        self._running_tasks   = set()   # set of task_ids currently running
        self._retry_heap      = []      # (retry_after_time, task_id) — min-heap

    # ── Public API ────────────────────────────────────────────

    async def run(self) -> None:
        """
        Main async loop. Call after dag.initialise().
        Exits when all tasks are in a terminal state.
        """
        # Seed the queue with initially ready nodes
        for node_id in self.dag.get_ready_nodes():
            self._enqueue(node_id)

        logger.info("Scheduler started. Initial ready nodes: %s", list(self._ready_queue._entry))

        while not self._is_done():
            await self._process_events()
            self._requeue_retries()
            await self._dispatch_ready()
            
            # Record snapshots for metrics
            self.metrics.record_queue_depth(len(self._ready_queue))
            self.metrics.record_resource_utilisation(
                self.rm.cpu_utilisation(),
                self.rm.gpu_utilisation()
            )

            # Live status update
            summary = self.dag.summary()
            status_line = " | ".join(f"{s}: {c}" for s, c in summary.items())
            print(f"\rStatus: {status_line} | Running: {len(self._running_tasks)}   ", end="", flush=True)
            
            await asyncio.sleep(self.tick_interval)
        
        print("\n")

        logger.info("Scheduler finished. Summary: %s", self.dag.summary())

    # ── Internal loop steps ───────────────────────────────────

    async def _dispatch_ready(self) -> None:
        """
        Try to dispatch as many tasks from the ready_queue as possible.
        Uses look-ahead scheduling: if the top task is blocked on resources,
        it scans deeper into the heap for runnable tasks.
        """
        skipped_nodes = []
        while not self._ready_queue.is_empty():
            peek = self._ready_queue.peek()
            if peek is None:
                break
            _, task_id = peek
            node = self.dag.nodes[task_id]

            # --- Cache check --------------------------------------------------
            cache_key = self._key_builder.build(node, self.dag)
            node.cache_key = cache_key
            cached = self.cache.get(cache_key)

            if cached is not None:
                self._ready_queue.pop()
                node.result = cached.result_location
                node.status = TaskStatus.SKIPPED
                self.metrics.record_cache_hit(task_id)
                logger.info("CACHE HIT: %s — skipping execution", task_id)
                self._on_task_complete(task_id)
                continue
            
            self.metrics.record_cache_miss(task_id)

            # --- Resource check -----------------------------------------------
            if not self.rm.can_allocate(node.resource):
                # Look-ahead: scan deeper into heap
                popped = self._ready_queue.pop()
                if popped:
                    skipped_nodes.append(popped)
                continue

            # --- Dispatch -----------------------------------------------------
            self._ready_queue.pop()
            self.rm.allocate(node.resource)
            node.status  = TaskStatus.RUNNING
            node.started_at = time.time()
            self._running_tasks.add(task_id)
            self.metrics.record_dispatch(task_id)
            logger.info("DISPATCH: %s (resource=%s)", task_id, node.resource.value)

            await self.executor.dispatch(node, self.event_bus)

        # Re-enqueue any nodes skipped due to resource constraints
        for score, t_id in skipped_nodes:
            self._ready_queue.push(t_id, score)

    async def _process_events(self) -> None:
        """Drain all available events from the event_bus without blocking."""
        while True:
            try:
                event: TaskEvent = self.event_bus.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            self._handle_event(event)

    def _handle_event(self, event: TaskEvent) -> None:
        node = self.dag.nodes[event.task_id]
        self._running_tasks.discard(event.task_id)
        self.rm.release(node.resource)

        if event.event_type == EventType.TASK_DONE:
            node.status = TaskStatus.DONE
            node.result = event.result
            node.finished_at = time.time()
            
            # EMA Cost Estimator
            actual_duration = node.elapsed() or 0.0
            alpha = 0.2
            node.cost_estimate = (alpha * actual_duration) + ((1 - alpha) * node.cost_estimate)

            if node.cache_key:
                self.cache.put(node.cache_key, event.result)
            logger.info("DONE: %s (%.2fs)", event.task_id, actual_duration)
            self._on_task_complete(event.task_id)

        elif event.event_type in (EventType.TASK_FAILED, EventType.TASK_TIMEOUT):
            node.error = event.error
            if node.can_retry():
                node.retry_count += 1
                node.status = TaskStatus.RETRYING
                jitter = random.uniform(0, 1)
                delay = (self.RETRY_BASE_DELAY ** node.retry_count) + jitter
                self.metrics.record_retry(event.task_id)
                import heapq
                heapq.heappush(self._retry_heap, (time.time() + delay, event.task_id))
                logger.warning("RETRY %d/%d: %s in %.1fs",
                               node.retry_count, node.max_retries, event.task_id, delay)
            else:
                node.status = TaskStatus.FAILED
                node.finished_at = time.time()
                logger.error("FAILED: %s — %s", event.task_id, event.error)
                # Propagate failure to children (mark them FAILED too)
                self._fail_downstream(event.task_id)

    def _on_task_complete(self, task_id: str) -> None:
        """Called after DONE or SKIPPED. Updates DAG and enqueues newly ready children."""
        newly_ready = self.dag.on_task_complete(task_id)
        for child_id in newly_ready:
            score = self._compute_score(child_id)
            self._ready_queue.push(child_id, score)
            logger.debug("READY: %s (score=%.3f)", child_id, score)

    def _requeue_retries(self) -> None:
        import heapq
        now = time.time()
        while self._retry_heap and self._retry_heap[0][0] <= now:
            _, task_id = heapq.heappop(self._retry_heap)
            node = self.dag.nodes[task_id]
            node.status = TaskStatus.READY
            self._enqueue(task_id)
            logger.info("RE-ENQUEUED: %s", task_id)

    def _fail_downstream(self, failed_task_id: str) -> None:
        """Cascade failure to all descendants of a FAILED task."""
        stack = list(self.dag.nodes[failed_task_id].downstream)
        while stack:
            child_id = stack.pop()
            child = self.dag.nodes[child_id]
            if child.status not in (TaskStatus.DONE, TaskStatus.SKIPPED, TaskStatus.FAILED):
                child.status = TaskStatus.FAILED
                child.error  = f"Upstream task '{failed_task_id}' failed"
                stack.extend(child.downstream)

    # ── Helpers ───────────────────────────────────────────────

    def _enqueue(self, task_id: str) -> None:
        score = self._compute_score(task_id)
        self._ready_queue.push(task_id, score)

    def _compute_score(self, task_id: str) -> float:
        node = self.dag.nodes[task_id]
        gpu_util = self.rm.gpu_utilisation()
        cpu_util = self.rm.cpu_utilisation()
        max_cost = max(
            (self.dag.nodes[nid].cost_estimate for nid in self._ready_queue._entry),
            default=1.0
        )
        cache_gain = self.cache.expected_gain(node.cache_key) if node.cache_key else 0.0
        return self.heuristic.score(node, gpu_util, cpu_util, max_cost, cache_gain)

    def _is_done(self) -> bool:
        return (
            self._ready_queue.is_empty()
            and not self._running_tasks
            and not self._retry_heap
        )

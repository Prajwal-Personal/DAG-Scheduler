"""
Metrics collection for the DAG ML Scheduler.

Tracks:
  - Task latencies (per-task and aggregate)
  - Queue depths over time
  - Cache hit/miss rates
  - Resource utilisation snapshots
  - Retry counts and failure rates
  - Throughput (tasks completed per second)

Thread-safe via a single lock. Designed to be attached to the EventBus
as a listener callback.
"""
import time
import threading
import logging
from typing import Dict, List, Optional
from collections import defaultdict

logger = logging.getLogger(__name__)


class MetricsCollector:
    """
    Collects and aggregates scheduler metrics in-memory.

    Usage:
        collector = MetricsCollector()
        event_bus.add_listener(collector.on_event)
        # ... after pipeline completes ...
        report = collector.report()
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._start_time: Optional[float] = None

        # Per-task latency tracking
        self._task_start: Dict[str, float] = {}
        self._task_latencies: Dict[str, float] = {}

        # Aggregate counters
        self._total_dispatched = 0
        self._total_completed = 0
        self._total_failed = 0
        self._total_retried = 0
        self._total_timeouts = 0
        self._total_cache_hits = 0
        self._total_cache_misses = 0

        # Queue depth snapshots: list of (timestamp, depth)
        self._queue_depth_history: List[tuple] = []

        # Resource utilisation snapshots: list of (timestamp, cpu_util, gpu_util)
        self._resource_history: List[tuple] = []

        # Per-task retry counts
        self._retry_counts: Dict[str, int] = defaultdict(int)

    def start(self) -> None:
        """Mark the pipeline start time."""
        with self._lock:
            self._start_time = time.time()

    def record_dispatch(self, task_id: str) -> None:
        """Record when a task is dispatched for execution."""
        with self._lock:
            self._task_start[task_id] = time.time()
            self._total_dispatched += 1

    def record_completion(self, task_id: str) -> None:
        """Record when a task completes successfully."""
        with self._lock:
            self._total_completed += 1
            start = self._task_start.get(task_id)
            if start is not None:
                self._task_latencies[task_id] = time.time() - start

    def record_failure(self, task_id: str) -> None:
        """Record a task failure."""
        with self._lock:
            self._total_failed += 1

    def record_timeout(self, task_id: str) -> None:
        """Record a task timeout."""
        with self._lock:
            self._total_timeouts += 1

    def record_retry(self, task_id: str) -> None:
        """Record a task retry."""
        with self._lock:
            self._total_retried += 1
            self._retry_counts[task_id] += 1

    def record_cache_hit(self, task_id: str) -> None:
        """Record a cache hit."""
        with self._lock:
            self._total_cache_hits += 1

    def record_cache_miss(self, task_id: str) -> None:
        """Record a cache miss."""
        with self._lock:
            self._total_cache_misses += 1

    def record_queue_depth(self, depth: int) -> None:
        """Snapshot the current ready-queue depth."""
        with self._lock:
            self._queue_depth_history.append((time.time(), depth))

    def record_resource_utilisation(self, cpu_util: float, gpu_util: float) -> None:
        """Snapshot current resource utilisation."""
        with self._lock:
            self._resource_history.append((time.time(), cpu_util, gpu_util))

    def on_event(self, event) -> None:
        """
        EventBus listener callback.
        Automatically categorises events and records metrics.
        """
        from ..models.enums import EventType

        if event.event_type == EventType.TASK_DONE:
            self.record_completion(event.task_id)
        elif event.event_type == EventType.TASK_FAILED:
            self.record_failure(event.task_id)
        elif event.event_type == EventType.TASK_TIMEOUT:
            self.record_timeout(event.task_id)

    # ── Computed metrics ─────────────────────────────────────

    def _avg_latency(self) -> float:
        if not self._task_latencies:
            return 0.0
        return sum(self._task_latencies.values()) / len(self._task_latencies)

    def _p95_latency(self) -> float:
        if not self._task_latencies:
            return 0.0
        sorted_latencies = sorted(self._task_latencies.values())
        idx = int(len(sorted_latencies) * 0.95)
        return sorted_latencies[min(idx, len(sorted_latencies) - 1)]

    def _max_latency(self) -> float:
        if not self._task_latencies:
            return 0.0
        return max(self._task_latencies.values())

    def _cache_hit_rate(self) -> float:
        total = self._total_cache_hits + self._total_cache_misses
        if total == 0:
            return 0.0
        return self._total_cache_hits / total

    def _throughput(self) -> float:
        """Tasks completed per second."""
        if self._start_time is None:
            return 0.0
        elapsed = time.time() - self._start_time
        if elapsed == 0:
            return 0.0
        return self._total_completed / elapsed

    def _avg_queue_depth(self) -> float:
        if not self._queue_depth_history:
            return 0.0
        return sum(d for _, d in self._queue_depth_history) / len(self._queue_depth_history)

    def _avg_cpu_util(self) -> float:
        if not self._resource_history:
            return 0.0
        return sum(c for _, c, _ in self._resource_history) / len(self._resource_history)

    def _avg_gpu_util(self) -> float:
        if not self._resource_history:
            return 0.0
        return sum(g for _, _, g in self._resource_history) / len(self._resource_history)

    # ── Report ───────────────────────────────────────────────

    def report(self) -> dict:
        """
        Generate a comprehensive metrics report.
        Returns a dict suitable for JSON serialisation or pretty-printing.
        """
        with self._lock:
            elapsed = (time.time() - self._start_time) if self._start_time else 0.0
            return {
                "pipeline": {
                    "elapsed_s": round(elapsed, 3),
                    "throughput_tasks_per_s": round(self._throughput(), 3),
                },
                "tasks": {
                    "dispatched": self._total_dispatched,
                    "completed": self._total_completed,
                    "failed": self._total_failed,
                    "timeouts": self._total_timeouts,
                    "retried": self._total_retried,
                },
                "latency": {
                    "avg_s": round(self._avg_latency(), 4),
                    "p95_s": round(self._p95_latency(), 4),
                    "max_s": round(self._max_latency(), 4),
                    "per_task": {k: round(v, 4) for k, v in self._task_latencies.items()},
                },
                "cache": {
                    "hits": self._total_cache_hits,
                    "misses": self._total_cache_misses,
                    "hit_rate": round(self._cache_hit_rate(), 4),
                },
                "resources": {
                    "avg_cpu_util": round(self._avg_cpu_util(), 4),
                    "avg_gpu_util": round(self._avg_gpu_util(), 4),
                    "samples": len(self._resource_history),
                },
                "queue": {
                    "avg_depth": round(self._avg_queue_depth(), 2),
                    "samples": len(self._queue_depth_history),
                },
                "retries_per_task": dict(self._retry_counts),
            }

    def print_report(self) -> None:
        """Pretty-print the metrics report to stdout."""
        import json
        report = self.report()
        print("\n" + "=" * 60)
        print("  DAG ML Scheduler — Metrics Report")
        print("=" * 60)
        print(json.dumps(report, indent=2))
        print("=" * 60 + "\n")

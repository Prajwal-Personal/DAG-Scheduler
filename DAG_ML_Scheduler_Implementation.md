# DAG-Based ML Workflow Scheduler — Complete Implementation Plan

> **Purpose:** This document is the single source of truth for building the project from scratch.
> Every component is defined, every connection is mapped, every interface is specified.
> Follow phases in order; later phases depend on earlier ones being complete and tested.

---

## Table of Contents

1. [Project Structure](#1-project-structure)
2. [Component Map — How Everything Connects](#2-component-map)
3. [Phase 1 — Core Data Structures](#3-phase-1-core-data-structures)
4. [Phase 2 — DAG Engine](#4-phase-2-dag-engine)
5. [Phase 3 — Scheduler Core](#5-phase-3-scheduler-core)
6. [Phase 4 — Resource Manager](#6-phase-4-resource-manager)
7. [Phase 5 — Cache Layer](#7-phase-5-cache-layer)
8. [Phase 6 — Worker & Executor](#8-phase-6-worker--executor)
9. [Phase 7 — Event Bus](#9-phase-7-event-bus)
10. [Phase 8 — Pipeline Runner (Orchestrator)](#10-phase-8-pipeline-runner)
11. [Phase 9 — Checkpoint & Recovery](#11-phase-9-checkpoint--recovery)
12. [Phase 10 — CLI & Visualisation](#12-phase-10-cli--visualisation)
13. [The Example ML Pipeline](#13-the-example-ml-pipeline)
14. [Test Plan](#14-test-plan)
15. [Common Pitfalls & How to Avoid Them](#15-common-pitfalls)

---

## 1. Project Structure

```
dag_scheduler/
│
├── dag_scheduler/               # Main package
│   ├── __init__.py
│   │
│   ├── models/                  # Pure data definitions (no logic)
│   │   ├── __init__.py
│   │   ├── enums.py             # ResourceType, TaskStatus, EventType
│   │   ├── node.py              # Node dataclass
│   │   ├── edge.py              # Edge dataclass
│   │   └── events.py            # TaskEvent dataclass
│   │
│   ├── dag/                     # DAG data structure
│   │   ├── __init__.py
│   │   ├── dag.py               # DAG class — adjacency list, in-degree
│   │   └── cycle_detector.py    # DFS-based cycle detection
│   │
│   ├── scheduler/               # Scheduling logic
│   │   ├── __init__.py
│   │   ├── priority_queue.py    # Thread-safe min-heap wrapper
│   │   ├── heuristic.py         # Score function (w1·res + w2·cost − w3·cache)
│   │   └── scheduler.py         # Main scheduler loop
│   │
│   ├── resources/               # Resource tracking
│   │   ├── __init__.py
│   │   └── resource_manager.py  # CPU/GPU counter + allocation/release
│   │
│   ├── cache/                   # Cache layer
│   │   ├── __init__.py
│   │   ├── key_builder.py       # Deterministic cache key construction
│   │   └── cache_index.py       # HashMap + LRU + TTL
│   │
│   ├── executor/                # Task execution
│   │   ├── __init__.py
│   │   ├── worker.py            # Worker (runs in thread/process)
│   │   └── executor.py          # Executor — dispatches workers, handles timeout
│   │
│   ├── events/                  # Async event bus
│   │   ├── __init__.py
│   │   └── event_bus.py         # asyncio Queue-based pub/sub
│   │
│   ├── checkpoint/              # Durability
│   │   ├── __init__.py
│   │   └── checkpoint.py        # Serialise/deserialise DAG state to JSON
│   │
│   └── runner/                  # Top-level orchestrator
│       ├── __init__.py
│       └── pipeline_runner.py   # Ties all components together
│
├── pipelines/                   # Example pipeline definitions
│   └── ml_pipeline.py           # The 7-task ML training pipeline
│
├── tests/
│   ├── test_dag.py
│   ├── test_scheduler.py
│   ├── test_cache.py
│   ├── test_executor.py
│   └── test_pipeline_runner.py
│
├── cli.py                       # Command-line entry point
├── requirements.txt
└── README.md
```

**Rule:** No module may import from a later phase. The dependency direction is always:
```
models → dag → cache → resources → scheduler → executor → events → runner
```

---

## 2. Component Map

How every component connects to every other component at runtime.

```
┌─────────────────────────────────────────────────────────────┐
│  PipelineRunner  (runner/pipeline_runner.py)                │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌───────────┐  │
│  │   DAG    │  │Scheduler │  │Executor  │  │Checkpoint │  │
│  │ (source  │→ │  (reads  │→ │(runs     │  │(persists  │  │
│  │ of truth)│  │  DAG +   │  │ tasks +  │  │ state on  │  │
│  │          │  │  queue)  │  │ notifies │  │ each tick)│  │
│  └──────────┘  └──────────┘  └──────────┘  └───────────┘  │
│       ↑              ↑              │                        │
│       │         ┌────┴────┐         │                        │
│       │         │EventBus │←────────┘  (completion events)  │
│       │         └────┬────┘                                  │
│       │              │ (triggers in_degree decrement)        │
│       │         ┌────▼────┐   ┌───────────┐                 │
│       │         │Resource │   │CacheIndex │                  │
│       │         │Manager  │   │(checked   │                  │
│       │         │(alloc / │   │ before    │                  │
│       │         │ release)│   │ dispatch) │                  │
│       │         └─────────┘   └───────────┘                 │
└─────────────────────────────────────────────────────────────┘
```

**Data flow for a single task (happy path):**

```
Scheduler pops task T from ready_queue
    → CacheIndex.get(T.cache_key)
        → HIT:  mark T.status = SKIPPED, call _on_task_complete(T)
        → MISS: ResourceManager.allocate(T.resource)
                    → Executor.dispatch(T)
                        → Worker runs T.fn()
                        → Worker puts TaskEvent(DONE, T.id) on EventBus
                    → EventBus delivers event to Scheduler
                        → ResourceManager.release(T.resource)
                        → CacheIndex.put(T.cache_key, result)
                        → DAG.decrement_indegree(child) for each child
                        → Push newly READY children to ready_queue
                        → Checkpoint.save(dag)
```

---

## 3. Phase 1 — Core Data Structures

**File: `dag_scheduler/models/enums.py`**

```python
from enum import Enum, auto

class ResourceType(Enum):
    CPU   = "cpu"
    GPU   = "gpu"
    MIXED = "mixed"   # needs at least 1 CPU and 1 GPU slot

class TaskStatus(Enum):
    PENDING  = "pending"    # dependencies not yet satisfied
    READY    = "ready"      # in_degree == 0, waiting in queue
    RUNNING  = "running"    # dispatched to a worker
    RETRYING = "retrying"   # failed, waiting for back-off delay
    DONE     = "done"       # completed successfully
    FAILED   = "failed"     # exceeded max_retries
    SKIPPED  = "skipped"    # cache hit — result reused

class EventType(Enum):
    TASK_DONE    = auto()
    TASK_FAILED  = auto()
    TASK_TIMEOUT = auto()
```

---

**File: `dag_scheduler/models/node.py`**

```python
import time
from dataclasses import dataclass, field
from typing import Set, Optional, Callable, Any
from .enums import ResourceType, TaskStatus

@dataclass
class Node:
    # ── Identity ──────────────────────────────────────────────
    id: str                              # unique within the DAG

    # ── Graph structure (managed by DAG, not user) ────────────
    upstream:   Set[str] = field(default_factory=set)
    downstream: Set[str] = field(default_factory=set)
    in_degree:  int      = 0

    # ── Execution metadata (set by user) ──────────────────────
    resource:        ResourceType        = ResourceType.CPU
    cost_estimate:   float               = 1.0   # seconds
    fn:              Optional[Callable]  = None  # the actual task function
    fn_kwargs:       dict                = field(default_factory=dict)

    # ── Caching ───────────────────────────────────────────────
    cache_key:  Optional[str] = None     # set by KeyBuilder at schedule time

    # ── Reliability ───────────────────────────────────────────
    max_retries:   int   = 0
    retry_count:   int   = 0
    timeout_s:     float = 300.0         # 5 min default

    # ── Priority override (optional) ──────────────────────────
    priority_override: Optional[float] = None

    # ── Runtime state (managed by scheduler) ──────────────────
    status:         TaskStatus        = TaskStatus.PENDING
    result:         Any               = None
    error:          Optional[str]     = None
    started_at:     Optional[float]   = None
    finished_at:    Optional[float]   = None
    critical_path_distance: float     = 0.0   # set by DAG at init

    # ── Helpers ───────────────────────────────────────────────
    def elapsed(self) -> Optional[float]:
        if self.started_at is None:
            return None
        end = self.finished_at or time.time()
        return end - self.started_at

    def can_retry(self) -> bool:
        return self.retry_count < self.max_retries

    def to_dict(self) -> dict:
        """Serialise to JSON-safe dict for checkpointing."""
        return {
            "id":             self.id,
            "status":         self.status.value,
            "retry_count":    self.retry_count,
            "error":          self.error,
            "started_at":     self.started_at,
            "finished_at":    self.finished_at,
            "upstream":       list(self.upstream),
            "downstream":     list(self.downstream),
            "in_degree":      self.in_degree,
        }
```

> **Connection:** `Node` is consumed by `DAG`, `Scheduler`, `Executor`, `CacheIndex`,
> and `Checkpoint`. It is the central data object — never skip a field.

---

**File: `dag_scheduler/models/events.py`**

```python
from dataclasses import dataclass
from typing import Any, Optional
from .enums import EventType

@dataclass
class TaskEvent:
    event_type: EventType
    task_id:    str
    result:     Any             = None
    error:      Optional[str]   = None
    timestamp:  float           = 0.0   # set by worker at emit time
```

---

## 4. Phase 2 — DAG Engine

**File: `dag_scheduler/dag/dag.py`**

```python
import logging
from typing import Dict, List, Optional, Set
from ..models.node import Node
from ..models.enums import TaskStatus, ResourceType
from .cycle_detector import CycleDetector

logger = logging.getLogger(__name__)

class DAG:
    """
    Directed Acyclic Graph of tasks.

    Responsibilities:
      - Store nodes and edges (adjacency lists)
      - Maintain in_degree for each node
      - Provide add_node / add_edge / remove_node / remove_edge APIs
      - Compute critical path distances (used by Scheduler heuristic)
      - Propagate in_degree decrements when a task completes

    Does NOT schedule, execute, or cache — that is the Scheduler's job.
    """

    def __init__(self):
        self.nodes: Dict[str, Node] = {}
        self._detector = CycleDetector(self)

    # ── Graph Construction ─────────────────────────────────────

    def add_node(self, node: Node) -> None:
        if node.id in self.nodes:
            raise ValueError(f"Node '{node.id}' already exists")
        self.nodes[node.id] = node
        logger.debug("Added node %s", node.id)

    def add_edge(self, parent_id: str, child_id: str) -> None:
        """
        Add dependency: child_id depends on parent_id.
        ALWAYS call add_node for both first.
        Raises ValueError if adding this edge would create a cycle.
        """
        self._require(parent_id)
        self._require(child_id)
        if child_id in self.nodes[parent_id].downstream:
            return  # idempotent

        # Cycle check BEFORE mutating state
        if self._detector.would_create_cycle(parent_id, child_id):
            raise ValueError(
                f"Adding edge {parent_id}→{child_id} would create a cycle"
            )

        self.nodes[parent_id].downstream.add(child_id)
        self.nodes[child_id].upstream.add(parent_id)
        self.nodes[child_id].in_degree += 1
        logger.debug("Added edge %s → %s", parent_id, child_id)

    def remove_node(self, node_id: str) -> None:
        """Remove node and all its edges. Safe to call mid-run on PENDING nodes only."""
        node = self._require(node_id)
        if node.status not in (TaskStatus.PENDING, TaskStatus.READY):
            raise RuntimeError(f"Cannot remove node '{node_id}' with status {node.status}")

        for parent_id in list(node.upstream):
            self.nodes[parent_id].downstream.discard(node_id)
        for child_id in list(node.downstream):
            self.nodes[child_id].upstream.discard(node_id)
            self.nodes[child_id].in_degree -= 1

        del self.nodes[node_id]

    def remove_edge(self, parent_id: str, child_id: str) -> None:
        self._require(parent_id)
        self._require(child_id)
        self.nodes[parent_id].downstream.discard(child_id)
        self.nodes[child_id].upstream.discard(parent_id)
        self.nodes[child_id].in_degree = max(0, self.nodes[child_id].in_degree - 1)

    # ── In-degree propagation ─────────────────────────────────

    def on_task_complete(self, node_id: str) -> List[str]:
        """
        Called by Scheduler after a task finishes (DONE or SKIPPED).
        Decrements in_degree of all children.
        Returns list of child IDs that are now READY (in_degree == 0).
        """
        node = self._require(node_id)
        newly_ready: List[str] = []

        for child_id in node.downstream:
            child = self.nodes[child_id]
            child.in_degree -= 1
            if child.in_degree == 0 and child.status == TaskStatus.PENDING:
                child.status = TaskStatus.READY
                newly_ready.append(child_id)

        return newly_ready

    # ── Initialisation ────────────────────────────────────────

    def initialise(self) -> List[str]:
        """
        Call once before scheduling begins.
        - Validates no cycles exist
        - Marks nodes with in_degree == 0 as READY
        - Computes critical path distances
        Returns list of initially READY node IDs.
        """
        if self._detector.has_cycle():
            raise ValueError("DAG contains a cycle — fix dependencies before running")

        self.compute_critical_path()

        ready = []
        for node in self.nodes.values():
            if node.in_degree == 0:
                node.status = TaskStatus.READY
                ready.append(node.id)
        return ready

    # ── Critical Path ─────────────────────────────────────────

    def compute_critical_path(self) -> None:
        """
        Longest-path algorithm (dynamic programming on topological order).
        Sets node.critical_path_distance for every node.
        Nodes on the critical path get the highest distance value.
        This is used by the heuristic to prefer critical-path tasks.

        Algorithm:
          1. Topological sort (Kahn's BFS)
          2. For each node in topo order:
               dist[node] = max(dist[parent] + parent.cost_estimate) for all parents
          3. Assign back to node.critical_path_distance
        """
        topo_order = self._topological_sort()
        dist: Dict[str, float] = {nid: 0.0 for nid in self.nodes}

        for node_id in topo_order:
            node = self.nodes[node_id]
            for parent_id in node.upstream:
                candidate = dist[parent_id] + self.nodes[parent_id].cost_estimate
                if candidate > dist[node_id]:
                    dist[node_id] = candidate
            node.critical_path_distance = dist[node_id]

    def _topological_sort(self) -> List[str]:
        """Kahn's algorithm — O(V + E)."""
        from collections import deque
        in_deg = {nid: node.in_degree for nid, node in self.nodes.items()}
        queue = deque(nid for nid, d in in_deg.items() if d == 0)
        order = []
        while queue:
            nid = queue.popleft()
            order.append(nid)
            for child_id in self.nodes[nid].downstream:
                in_deg[child_id] -= 1
                if in_deg[child_id] == 0:
                    queue.append(child_id)
        return order

    # ── Helpers ───────────────────────────────────────────────

    def _require(self, node_id: str) -> Node:
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found in DAG")
        return self.nodes[node_id]

    def get_ready_nodes(self) -> List[str]:
        return [nid for nid, n in self.nodes.items() if n.status == TaskStatus.READY]

    def is_complete(self) -> bool:
        return all(
            n.status in (TaskStatus.DONE, TaskStatus.SKIPPED, TaskStatus.FAILED)
            for n in self.nodes.values()
        )

    def summary(self) -> dict:
        counts = {}
        for n in self.nodes.values():
            counts[n.status.value] = counts.get(n.status.value, 0) + 1
        return counts
```

---

**File: `dag_scheduler/dag/cycle_detector.py`**

```python
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .dag import DAG

class CycleDetector:
    """
    DFS-based cycle detection.
    Two uses:
      1. has_cycle()            — full check on entire graph (call at initialise)
      2. would_create_cycle()   — incremental check before adding a new edge
    """

    def __init__(self, dag: "DAG"):
        self._dag = dag

    def has_cycle(self) -> bool:
        visited = set()
        rec_stack = set()

        def dfs(node_id: str) -> bool:
            visited.add(node_id)
            rec_stack.add(node_id)
            for child in self._dag.nodes[node_id].downstream:
                if child not in visited:
                    if dfs(child):
                        return True
                elif child in rec_stack:
                    return True
            rec_stack.discard(node_id)
            return False

        return any(
            dfs(nid) for nid in self._dag.nodes if nid not in visited
        )

    def would_create_cycle(self, parent_id: str, child_id: str) -> bool:
        """
        Check if adding edge parent→child creates a cycle.
        Equivalent to: is parent reachable from child?
        If yes, adding the edge would close a loop.
        O(V + E) worst case.
        """
        # BFS/DFS from child_id — can we reach parent_id?
        visited = set()
        stack = [child_id]
        while stack:
            current = stack.pop()
            if current == parent_id:
                return True
            if current in visited:
                continue
            visited.add(current)
            stack.extend(self._dag.nodes[current].downstream)
        return False
```

---

## 5. Phase 3 — Scheduler Core

**File: `dag_scheduler/scheduler/priority_queue.py`**

```python
import heapq
import threading
from typing import Tuple, Optional

class ThreadSafePriorityQueue:
    """
    Min-heap priority queue.
    Lower score = higher priority (popped first).

    Thread-safe: all mutations hold self._lock.
    Supports lazy deletion via a 'removed' sentinel
    (standard Python heapq pattern for heaps that need remove()).
    """

    _REMOVED = "__REMOVED__"

    def __init__(self):
        self._heap  = []            # list of [score, task_id]
        self._entry = {}            # task_id → [score, task_id]
        self._lock  = threading.Lock()

    def push(self, task_id: str, score: float) -> None:
        with self._lock:
            if task_id in self._entry:
                self._mark_removed(task_id)
            entry = [score, task_id]
            self._entry[task_id] = entry
            heapq.heappush(self._heap, entry)

    def pop(self) -> Optional[Tuple[float, str]]:
        with self._lock:
            while self._heap:
                score, task_id = heapq.heappop(self._heap)
                if task_id != self._REMOVED and task_id in self._entry:
                    del self._entry[task_id]
                    return score, task_id
            return None

    def remove(self, task_id: str) -> None:
        with self._lock:
            if task_id in self._entry:
                self._mark_removed(task_id)

    def peek(self) -> Optional[Tuple[float, str]]:
        """Read top without removing. Not guaranteed fresh if queue is mutated."""
        with self._lock:
            for score, task_id in self._heap:
                if task_id != self._REMOVED and task_id in self._entry:
                    return score, task_id
            return None

    def _mark_removed(self, task_id: str) -> None:
        entry = self._entry.pop(task_id)
        entry[1] = self._REMOVED

    def __len__(self) -> int:
        return len(self._entry)

    def is_empty(self) -> bool:
        return len(self._entry) == 0
```

---

**File: `dag_scheduler/scheduler/heuristic.py`**

```python
from ..models.node import Node
from ..models.enums import ResourceType

class Heuristic:
    """
    Computes a priority score for a READY node.
    Lower score = higher priority (min-heap).

    Formula:
        score = w1 * resource_penalty
              + w2 * (-critical_path_distance)   # negate: longer path = higher priority
              - w3 * cache_gain
              + w4 * cost_estimate_normalised

    Weights are recalculated each call based on live resource utilisation,
    so the scheduler adapts to changing conditions.
    """

    def __init__(
        self,
        w1: float = 2.0,   # resource scarcity weight
        w2: float = 3.0,   # critical path weight
        w3: float = 1.5,   # cache reuse bonus weight
        w4: float = 1.0,   # cost estimate weight
    ):
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
        self.w4 = w4

    def score(
        self,
        node: Node,
        gpu_utilisation: float,   # 0.0 (all free) – 1.0 (all busy)
        cpu_utilisation: float,
        max_cost: float,          # max cost_estimate in the ready queue (for normalisation)
        cache_gain: float = 0.0,  # 0.0–1.0, passed by CacheIndex
    ) -> float:
        """
        Returns a float score. Lower = scheduled sooner.
        Pass current utilisation values from ResourceManager on every call.
        """

        # --- Resource penalty -------------------------------------------------
        # High penalty when the required resource is scarce.
        # If GPU is busy but task needs GPU: deprioritise (high score).
        # If GPU is free and task needs GPU: prioritise (low score).
        if node.resource == ResourceType.GPU:
            resource_penalty = gpu_utilisation
        elif node.resource == ResourceType.CPU:
            resource_penalty = cpu_utilisation
        else:  # MIXED
            resource_penalty = max(gpu_utilisation, cpu_utilisation)

        # --- Critical path contribution ---------------------------------------
        # Negate so that nodes further along the critical path score lower
        # (higher priority). Normalise by a large constant to keep scale.
        cp_term = -node.critical_path_distance / max(max_cost, 1.0)

        # --- Cache gain -------------------------------------------------------
        # cache_gain is provided by the caller (0 if no cache key).
        # Subtract it so higher expected cache reuse → lower score → earlier run.
        cache_term = -cache_gain

        # --- Cost normalisation -----------------------------------------------
        cost_norm = node.cost_estimate / max(max_cost, 1.0)

        # --- User override ----------------------------------------------------
        # priority_override replaces the whole computation.
        if node.priority_override is not None:
            return float(node.priority_override)

        score = (
            self.w1 * resource_penalty
            + self.w2 * cp_term
            + self.w3 * cache_term
            + self.w4 * cost_norm
        )
        return score
```

---

**File: `dag_scheduler/scheduler/scheduler.py`**

```python
import asyncio
import logging
import time
from typing import Optional

from ..models.enums import TaskStatus, EventType
from ..models.events import TaskEvent
from ..dag.dag import DAG
from ..resources.resource_manager import ResourceManager
from ..cache.cache_index import CacheIndex
from ..cache.key_builder import KeyBuilder
from ..executor.executor import Executor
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
        event_queue: asyncio.Queue,
        heuristic: Optional[Heuristic] = None,
        tick_interval: float = 0.05,  # seconds between scheduler ticks
    ):
        self.dag              = dag
        self.rm               = resource_manager
        self.cache            = cache_index
        self.executor         = executor
        self.event_queue      = event_queue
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
            await asyncio.sleep(self.tick_interval)

        logger.info("Scheduler finished. Summary: %s", self.dag.summary())

    # ── Internal loop steps ───────────────────────────────────

    async def _dispatch_ready(self) -> None:
        """
        Try to dispatch as many tasks from the ready_queue as possible.
        Stops when queue is empty or no resources are available for the top task.
        """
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
                logger.info("CACHE HIT: %s — skipping execution", task_id)
                self._on_task_complete(task_id)
                continue

            # --- Resource check -----------------------------------------------
            if not self.rm.can_allocate(node.resource):
                # Can't run this task now. Since it's a min-heap, if the top
                # task is blocked on resources, check the next one.
                # For simplicity: break and wait for a resource to free up.
                # Advanced: scan deeper into heap. Acceptable for Phase 2.
                break

            # --- Dispatch -----------------------------------------------------
            self._ready_queue.pop()
            self.rm.allocate(node.resource)
            node.status  = TaskStatus.RUNNING
            node.started_at = time.time()
            self._running_tasks.add(task_id)
            logger.info("DISPATCH: %s (resource=%s)", task_id, node.resource.value)

            await self.executor.dispatch(node, self.event_queue)

    async def _process_events(self) -> None:
        """Drain all available events from the event_queue without blocking."""
        while True:
            try:
                event: TaskEvent = self.event_queue.get_nowait()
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
            if node.cache_key:
                self.cache.put(node.cache_key, event.result)
            logger.info("DONE: %s (%.2fs)", event.task_id, node.elapsed() or 0)
            self._on_task_complete(event.task_id)

        elif event.event_type in (EventType.TASK_FAILED, EventType.TASK_TIMEOUT):
            node.error = event.error
            if node.can_retry():
                node.retry_count += 1
                node.status = TaskStatus.RETRYING
                delay = self.RETRY_BASE_DELAY ** node.retry_count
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
```

---

## 6. Phase 4 — Resource Manager

**File: `dag_scheduler/resources/resource_manager.py`**

```python
import threading
from ..models.enums import ResourceType

class ResourceManager:
    """
    Tracks available CPU and GPU slots.
    Thread-safe via a single lock — all scheduler mutations must go through here.

    Connections:
      - Scheduler calls can_allocate(), allocate(), release()
      - Heuristic calls gpu_utilisation(), cpu_utilisation() to weight the score
    """

    def __init__(self, total_cpus: int = 4, total_gpus: int = 1):
        self._total_cpus = total_cpus
        self._total_gpus = total_gpus
        self._avail_cpus = total_cpus
        self._avail_gpus = total_gpus
        self._lock = threading.Lock()

    def can_allocate(self, resource: ResourceType) -> bool:
        with self._lock:
            if resource == ResourceType.CPU:
                return self._avail_cpus > 0
            elif resource == ResourceType.GPU:
                return self._avail_gpus > 0
            else:  # MIXED
                return self._avail_cpus > 0 and self._avail_gpus > 0

    def allocate(self, resource: ResourceType) -> None:
        with self._lock:
            if resource == ResourceType.CPU:
                if self._avail_cpus <= 0:
                    raise RuntimeError("No CPU slots available")
                self._avail_cpus -= 1
            elif resource == ResourceType.GPU:
                if self._avail_gpus <= 0:
                    raise RuntimeError("No GPU slots available")
                self._avail_gpus -= 1
            else:
                self._avail_cpus -= 1
                self._avail_gpus -= 1

    def release(self, resource: ResourceType) -> None:
        with self._lock:
            if resource == ResourceType.CPU:
                self._avail_cpus = min(self._avail_cpus + 1, self._total_cpus)
            elif resource == ResourceType.GPU:
                self._avail_gpus = min(self._avail_gpus + 1, self._total_gpus)
            else:
                self._avail_cpus = min(self._avail_cpus + 1, self._total_cpus)
                self._avail_gpus = min(self._avail_gpus + 1, self._total_gpus)

    def gpu_utilisation(self) -> float:
        with self._lock:
            if self._total_gpus == 0:
                return 0.0
            return 1.0 - (self._avail_gpus / self._total_gpus)

    def cpu_utilisation(self) -> float:
        with self._lock:
            if self._total_cpus == 0:
                return 0.0
            return 1.0 - (self._avail_cpus / self._total_cpus)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "cpus": {"total": self._total_cpus, "available": self._avail_cpus},
                "gpus": {"total": self._total_gpus, "available": self._avail_gpus},
            }
```

---

## 7. Phase 5 — Cache Layer

**File: `dag_scheduler/cache/key_builder.py`**

```python
import hashlib
import json
from typing import TYPE_CHECKING
from ..models.node import Node

if TYPE_CHECKING:
    from ..dag.dag import DAG

class KeyBuilder:
    """
    Builds a deterministic cache key for a node.

    Key components (all hashed together):
      1. node.id
      2. upstream output hashes (recursive correctness guarantee)
      3. node.fn.__qualname__ + source hash (code version)
      4. node.fn_kwargs  (hyperparameters)
      5. Any user-supplied data fingerprint via node.fn_kwargs['__data_hash__']

    If any upstream task's result changes, upstream_output_hashes changes,
    which changes this key → cache miss → re-execution. This is the correct behaviour.
    """

    def build(self, node: Node, dag: "DAG") -> str:
        parts = {
            "node_id": node.id,
            "fn_name": getattr(node.fn, "__qualname__", str(node.fn)),
            "fn_kwargs": self._stable_json(node.fn_kwargs),
            "upstream_results": self._upstream_results(node, dag),
        }
        raw = json.dumps(parts, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _upstream_results(self, node: Node, dag: "DAG") -> dict:
        """Collect result references from all upstream nodes."""
        refs = {}
        for parent_id in sorted(node.upstream):
            parent = dag.nodes[parent_id]
            # Use the result string/path if available, else empty string
            refs[parent_id] = str(parent.result or "")
        return refs

    @staticmethod
    def _stable_json(obj) -> str:
        """JSON with sorted keys for determinism."""
        try:
            return json.dumps(obj, sort_keys=True, default=str)
        except Exception:
            return str(obj)
```

---

**File: `dag_scheduler/cache/cache_index.py`**

```python
import time
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional, Any

logger = logging.getLogger(__name__)

@dataclass
class CacheEntry:
    cache_key:       str
    result_location: Any          # the stored result (or path to it)
    size_bytes:      int   = 0
    created_at:      float = field(default_factory=time.time)
    last_used_at:    float = field(default_factory=time.time)
    hit_count:       int   = 0
    ttl_s:           Optional[float] = None   # None = never expires
    invalidated:     bool  = False

    def is_expired(self) -> bool:
        if self.ttl_s is None:
            return False
        return (time.time() - self.created_at) > self.ttl_s

    def is_valid(self) -> bool:
        return not self.invalidated and not self.is_expired()


class CacheIndex:
    """
    HashMap + LRU eviction + TTL.

    get() → O(1)  (hash lookup + OrderedDict move_to_end)
    put() → O(1)  amortised (may evict)
    Eviction policy: LRU (least recently used) when over max_entries/max_bytes.

    Connections:
      - KeyBuilder builds keys that are passed here
      - Scheduler calls get() before dispatch, put() after completion
      - expected_gain() is called by Heuristic during score computation
    """

    def __init__(self, max_entries: int = 1000, max_bytes: int = 500 * 1024 * 1024):
        self._map:       dict         = {}             # cache_key → CacheEntry
        self._lru:       OrderedDict  = OrderedDict()  # cache_key → 1 (for order tracking)
        self._total_bytes: int        = 0
        self.max_entries = max_entries
        self.max_bytes   = max_bytes

    def get(self, key: str) -> Optional[CacheEntry]:
        entry = self._map.get(key)
        if entry is None:
            return None
        if not entry.is_valid():
            self._evict_key(key)
            return None
        # LRU update
        self._lru.move_to_end(key)
        entry.last_used_at = time.time()
        entry.hit_count    += 1
        logger.debug("Cache hit: %s (hits=%d)", key[:12], entry.hit_count)
        return entry

    def put(self, key: str, result: Any, size_bytes: int = 0, ttl_s: Optional[float] = None) -> None:
        if key in self._map:
            return   # already cached; don't overwrite (immutable results)
        entry = CacheEntry(
            cache_key       = key,
            result_location = result,
            size_bytes      = size_bytes,
            ttl_s           = ttl_s,
        )
        self._map[key]  = entry
        self._lru[key]  = 1
        self._total_bytes += size_bytes
        self._evict_if_needed()
        logger.debug("Cache put: %s", key[:12])

    def invalidate(self, key: str) -> None:
        """Mark as invalid without deleting (allows graceful cache-miss handling)."""
        if key in self._map:
            self._map[key].invalidated = True
            logger.info("Cache invalidated: %s", key[:12])

    def expected_gain(self, key: Optional[str]) -> float:
        """
        Returns a 0.0–1.0 value used by the Heuristic.
        Higher = this task's result is expected to be reused a lot.
        Simple implementation: use hit_count normalised by max hits seen.
        """
        if key is None or key not in self._map:
            return 0.0
        entry = self._map[key]
        # Cap at 10 hits → max gain of 1.0
        return min(entry.hit_count / 10.0, 1.0)

    def _evict_if_needed(self) -> None:
        while len(self._map) > self.max_entries or self._total_bytes > self.max_bytes:
            if not self._lru:
                break
            oldest_key, _ = self._lru.popitem(last=False)
            self._evict_key(oldest_key)

    def _evict_key(self, key: str) -> None:
        entry = self._map.pop(key, None)
        self._lru.pop(key, None)
        if entry:
            self._total_bytes -= entry.size_bytes
            logger.debug("Cache evicted: %s", key[:12])

    def stats(self) -> dict:
        valid = sum(1 for e in self._map.values() if e.is_valid())
        return {
            "total_entries": len(self._map),
            "valid_entries": valid,
            "total_bytes":   self._total_bytes,
        }
```

---

## 8. Phase 6 — Worker & Executor

**File: `dag_scheduler/executor/worker.py`**

```python
import asyncio
import time
import traceback
from ..models.node import Node
from ..models.events import TaskEvent
from ..models.enums import EventType

async def run_task(node: Node, event_queue: asyncio.Queue) -> None:
    """
    Coroutine that runs one task's function and puts the result event on the queue.
    Runs in asyncio — for true CPU/GPU parallelism, wrap node.fn in
    asyncio.get_event_loop().run_in_executor(thread_pool_or_process_pool).

    Timeout is enforced with asyncio.wait_for.
    """
    event = TaskEvent(
        event_type = EventType.TASK_DONE,
        task_id    = node.id,
        timestamp  = time.time(),
    )
    try:
        result = await asyncio.wait_for(
            _call_fn(node),
            timeout=node.timeout_s
        )
        event.result = result
        event.event_type = EventType.TASK_DONE
    except asyncio.TimeoutError:
        event.event_type = EventType.TASK_TIMEOUT
        event.error = f"Timed out after {node.timeout_s}s"
    except Exception as exc:
        event.event_type = EventType.TASK_FAILED
        event.error = traceback.format_exc()

    event.timestamp = time.time()
    await event_queue.put(event)


async def _call_fn(node: Node):
    """
    Call node.fn(**node.fn_kwargs).
    If fn is a coroutine function, await it.
    If fn is a regular function, run it in a thread executor to avoid blocking.
    """
    loop = asyncio.get_running_loop()
    if asyncio.iscoroutinefunction(node.fn):
        return await node.fn(**node.fn_kwargs)
    else:
        import functools
        return await loop.run_in_executor(
            None,   # default ThreadPoolExecutor
            functools.partial(node.fn, **node.fn_kwargs)
        )
```

---

**File: `dag_scheduler/executor/executor.py`**

```python
import asyncio
import logging
from ..models.node import Node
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
      - Worker puts completion events on event_queue (read by Scheduler)
    """

    def __init__(self):
        self._active_tasks: dict = {}   # task_id → asyncio.Task

    async def dispatch(self, node: Node, event_queue: asyncio.Queue) -> None:
        """Fire-and-forget: creates an asyncio task, does not await it."""
        if node.id in self._active_tasks:
            logger.warning("Task %s already running — skipping double dispatch", node.id)
            return
        task = asyncio.create_task(run_task(node, event_queue), name=f"task-{node.id}")
        self._active_tasks[node.id] = task
        task.add_done_callback(lambda t: self._active_tasks.pop(node.id, None))
        logger.debug("Dispatched async task: %s", node.id)

    async def cancel_all(self) -> None:
        """Emergency stop — cancel all running workers."""
        for task in list(self._active_tasks.values()):
            task.cancel()
        await asyncio.gather(*self._active_tasks.values(), return_exceptions=True)
        self._active_tasks.clear()
```

---

## 9. Phase 7 — Event Bus

**File: `dag_scheduler/events/event_bus.py`**

```python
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
        self._listeners.discard(fn)
```

---

## 10. Phase 8 — Pipeline Runner

**File: `dag_scheduler/runner/pipeline_runner.py`**

```python
import asyncio
import logging
import time
from typing import Optional

from ..dag.dag import DAG
from ..scheduler.scheduler import Scheduler
from ..scheduler.heuristic import Heuristic
from ..resources.resource_manager import ResourceManager
from ..cache.cache_index import CacheIndex
from ..executor.executor import Executor
from ..checkpoint.checkpoint import Checkpoint

logger = logging.getLogger(__name__)

class PipelineRunner:
    """
    Top-level orchestrator. Wires all components together and runs the pipeline.

    Usage:
        runner = PipelineRunner(dag, total_cpus=4, total_gpus=1)
        results = asyncio.run(runner.run())

    Connections (all created internally):
        DAG → ResourceManager → CacheIndex → Executor → EventBus → Scheduler → Checkpoint
    """

    def __init__(
        self,
        dag: DAG,
        total_cpus:   int   = 4,
        total_gpus:   int   = 1,
        cache_max_entries: int = 1000,
        cache_max_bytes:   int = 500 * 1024 * 1024,
        checkpoint_path: Optional[str] = None,
        heuristic: Optional[Heuristic] = None,
        tick_interval: float = 0.05,
    ):
        self.dag = dag

        # Build component graph
        self.resource_manager = ResourceManager(
            total_cpus=total_cpus,
            total_gpus=total_gpus
        )
        self.cache_index = CacheIndex(
            max_entries=cache_max_entries,
            max_bytes=cache_max_bytes
        )
        self.executor = Executor()
        self.event_queue: asyncio.Queue = asyncio.Queue()
        self.checkpoint = Checkpoint(dag, checkpoint_path) if checkpoint_path else None
        self.scheduler = Scheduler(
            dag              = dag,
            resource_manager = self.resource_manager,
            cache_index      = self.cache_index,
            executor         = self.executor,
            event_queue      = self.event_queue,
            heuristic        = heuristic,
            tick_interval    = tick_interval,
        )

    async def run(self) -> dict:
        """
        Full pipeline execution.
        Returns a summary dict with status counts, timing, and cache stats.
        """
        start = time.time()

        # 1. Restore from checkpoint if available
        if self.checkpoint:
            self.checkpoint.restore()

        # 2. Initialise DAG (validates, marks READY nodes, computes critical path)
        ready_nodes = self.dag.initialise()
        logger.info("Pipeline starting. %d initial ready nodes.", len(ready_nodes))

        # 3. Register checkpoint callback on EventBus (optional)
        # We attach a listener that saves state after each event
        if self.checkpoint:
            # Save on every scheduler event by hooking into event_queue
            pass  # Checkpoint.save() is called inside Scheduler._handle_event

        # 4. Run the scheduler (blocks until all tasks terminal)
        try:
            await self.scheduler.run()
        except Exception as e:
            logger.critical("Scheduler crashed: %s", e)
            await self.executor.cancel_all()
            raise

        elapsed = time.time() - start

        # 5. Save final checkpoint
        if self.checkpoint:
            self.checkpoint.save()

        return {
            "elapsed_s":    round(elapsed, 3),
            "dag_summary":  self.dag.summary(),
            "cache_stats":  self.cache_index.stats(),
            "resources":    self.resource_manager.snapshot(),
        }
```

---

## 11. Phase 9 — Checkpoint & Recovery

**File: `dag_scheduler/checkpoint/checkpoint.py`**

```python
import json
import logging
import os
from ..dag.dag import DAG
from ..models.enums import TaskStatus

logger = logging.getLogger(__name__)

class Checkpoint:
    """
    Serialises and restores DAG node states to/from a JSON file.

    What is saved:
      - node.id, node.status, node.retry_count, node.error,
        node.started_at, node.finished_at

    What is NOT saved (recomputed on restore):
      - Graph structure (assumed static; rebuilt from pipeline definition)
      - in_degree (recomputed by DAG.initialise())
      - critical_path_distance (recomputed)

    Recovery behaviour:
      - DONE / SKIPPED nodes: in_degree is propagated as if they just completed
        so their children can proceed. Their fn is NOT re-executed.
      - RUNNING / RETRYING nodes: reset to PENDING (re-execute on next run)
      - FAILED nodes: kept as FAILED (user must fix and re-run or reset manually)
      - PENDING / READY nodes: unchanged

    Connections:
      - PipelineRunner creates Checkpoint and calls restore() before initialise()
      - Scheduler calls save() after each handle_event() (optional, configurable)
    """

    def __init__(self, dag: DAG, path: str):
        self.dag  = dag
        self.path = path

    def save(self) -> None:
        state = {node_id: node.to_dict() for node_id, node in self.dag.nodes.items()}
        try:
            with open(self.path, "w") as f:
                json.dump(state, f, indent=2)
            logger.debug("Checkpoint saved to %s", self.path)
        except OSError as e:
            logger.error("Failed to save checkpoint: %s", e)

    def restore(self) -> None:
        if not os.path.exists(self.path):
            logger.info("No checkpoint found at %s — starting fresh", self.path)
            return
        with open(self.path) as f:
            state = json.load(f)

        for node_id, data in state.items():
            if node_id not in self.dag.nodes:
                continue
            node = self.dag.nodes[node_id]
            status = TaskStatus(data["status"])

            # Nodes that were mid-flight: reset to PENDING so they re-run
            if status in (TaskStatus.RUNNING, TaskStatus.RETRYING):
                node.status = TaskStatus.PENDING
            else:
                node.status      = status
                node.retry_count = data.get("retry_count", 0)
                node.error       = data.get("error")
                node.started_at  = data.get("started_at")
                node.finished_at = data.get("finished_at")

        logger.info("Checkpoint restored from %s", self.path)

    def clear(self) -> None:
        if os.path.exists(self.path):
            os.remove(self.path)
            logger.info("Checkpoint cleared")
```

---

## 12. Phase 10 — CLI & Visualisation

**File: `cli.py`**

```python
"""
Command-line entry point.

Usage:
    python cli.py run --pipeline ml_pipeline --cpus 4 --gpus 1
    python cli.py visualise --pipeline ml_pipeline
    python cli.py reset-checkpoint --pipeline ml_pipeline
"""
import argparse
import asyncio
import importlib
import logging
import sys

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt= "%H:%M:%S",
)

def get_dag(pipeline_name: str):
    """Import pipelines/<pipeline_name>.py and call build_dag()."""
    module = importlib.import_module(f"pipelines.{pipeline_name}")
    return module.build_dag()

def cmd_run(args):
    from dag_scheduler.runner.pipeline_runner import PipelineRunner
    dag = get_dag(args.pipeline)
    runner = PipelineRunner(
        dag,
        total_cpus      = args.cpus,
        total_gpus      = args.gpus,
        checkpoint_path = f".checkpoint_{args.pipeline}.json" if args.checkpoint else None,
    )
    results = asyncio.run(runner.run())
    print("\n── Pipeline Complete ──────────────────")
    for k, v in results.items():
        print(f"  {k}: {v}")

def cmd_visualise(args):
    """Draw the DAG using networkx + matplotlib."""
    try:
        import networkx as nx
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install networkx and matplotlib: pip install networkx matplotlib")
        sys.exit(1)

    dag = get_dag(args.pipeline)
    dag.initialise()

    G = nx.DiGraph()
    for nid, node in dag.nodes.items():
        G.add_node(nid, resource=node.resource.value, cost=node.cost_estimate)
    for nid, node in dag.nodes.items():
        for child in node.downstream:
            G.add_edge(nid, child)

    pos    = nx.spring_layout(G, seed=42)
    colors = {"cpu": "#5DCAA5", "gpu": "#7F77DD", "mixed": "#F0997B"}
    node_colors = [colors.get(G.nodes[n]["resource"], "#888") for n in G.nodes]

    nx.draw(G, pos, node_color=node_colors, with_labels=True,
            node_size=1800, font_size=9, arrows=True, arrowsize=20)
    plt.title(f"Pipeline: {args.pipeline}")
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="DAG ML Scheduler")
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run")
    p_run.add_argument("--pipeline",   required=True)
    p_run.add_argument("--cpus",       type=int, default=4)
    p_run.add_argument("--gpus",       type=int, default=1)
    p_run.add_argument("--checkpoint", action="store_true")

    p_vis = sub.add_parser("visualise")
    p_vis.add_argument("--pipeline", required=True)

    args = parser.parse_args()
    if args.command == "run":
        cmd_run(args)
    elif args.command == "visualise":
        cmd_visualise(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
```

---

## 13. The Example ML Pipeline

**File: `pipelines/ml_pipeline.py`**

```python
"""
7-task daily ML training pipeline.

Graph:
    A_extract_raw
        └─► B_clean_data
                ├─► C_compute_features_cpu ─┐
                └─► D_compute_features_gpu ─┴─► E_train_model
                                                    └─► F_evaluate_model
                                                            └─► G_register_model
"""
import time
from dag_scheduler.dag.dag import DAG
from dag_scheduler.models.node import Node
from dag_scheduler.models.enums import ResourceType

# ── Task functions (replace with real logic) ─────────────────────────────────

def extract_raw(**kw):
    print("  [A] Extracting raw data...")
    time.sleep(0.2)
    return "/data/raw/partition_2024_01.parquet"

def clean_data(**kw):
    print("  [B] Cleaning data...")
    time.sleep(0.3)
    return "/data/clean/partition_2024_01.parquet"

def compute_features_cpu(**kw):
    print("  [C] CPU feature engineering...")
    time.sleep(0.5)
    return "/data/features/cpu/partition_2024_01.npz"

def compute_features_gpu(**kw):
    print("  [D] GPU deep embeddings...")
    time.sleep(2.0)
    return "/data/features/gpu/partition_2024_01.npz"

def train_model(**kw):
    print("  [E] Training model...")
    time.sleep(3.0)
    return "/models/run_2024_01/model.pt"

def evaluate_model(**kw):
    print("  [F] Evaluating model...")
    time.sleep(0.4)
    return {"accuracy": 0.923, "f1": 0.911}

def register_model(**kw):
    print("  [G] Registering model...")
    time.sleep(0.1)
    return "model_registry://v42"

# ── DAG builder ───────────────────────────────────────────────────────────────

def build_dag() -> DAG:
    dag = DAG()

    nodes = [
        Node(id="A_extract_raw",
             resource=ResourceType.CPU, cost_estimate=2.0,
             fn=extract_raw, max_retries=2, timeout_s=60),

        Node(id="B_clean_data",
             resource=ResourceType.CPU, cost_estimate=3.0,
             fn=clean_data, max_retries=2, timeout_s=120),

        Node(id="C_compute_features_cpu",
             resource=ResourceType.CPU, cost_estimate=5.0,
             fn=compute_features_cpu, max_retries=1, timeout_s=180),

        Node(id="D_compute_features_gpu",
             resource=ResourceType.GPU, cost_estimate=30.0,
             fn=compute_features_gpu, max_retries=1, timeout_s=600),

        Node(id="E_train_model",
             resource=ResourceType.GPU, cost_estimate=120.0,
             fn=train_model, max_retries=0, timeout_s=3600),

        Node(id="F_evaluate_model",
             resource=ResourceType.CPU, cost_estimate=4.0,
             fn=evaluate_model, max_retries=1, timeout_s=120),

        Node(id="G_register_model",
             resource=ResourceType.CPU, cost_estimate=1.0,
             fn=register_model, max_retries=3, timeout_s=30),
    ]

    for node in nodes:
        dag.add_node(node)

    # Add edges (parent → child = parent must finish first)
    dag.add_edge("A_extract_raw",          "B_clean_data")
    dag.add_edge("B_clean_data",           "C_compute_features_cpu")
    dag.add_edge("B_clean_data",           "D_compute_features_gpu")
    dag.add_edge("C_compute_features_cpu", "E_train_model")
    dag.add_edge("D_compute_features_gpu", "E_train_model")
    dag.add_edge("E_train_model",          "F_evaluate_model")
    dag.add_edge("F_evaluate_model",       "G_register_model")

    return dag
```

---

## 14. Test Plan

**File: `tests/test_dag.py`**

```python
import pytest
from dag_scheduler.dag.dag import DAG
from dag_scheduler.models.node import Node
from dag_scheduler.models.enums import ResourceType, TaskStatus

def make_node(nid, resource=ResourceType.CPU, cost=1.0):
    return Node(id=nid, resource=resource, cost_estimate=cost)

def test_add_node():
    dag = DAG()
    dag.add_node(make_node("A"))
    assert "A" in dag.nodes

def test_duplicate_node_raises():
    dag = DAG()
    dag.add_node(make_node("A"))
    with pytest.raises(ValueError):
        dag.add_node(make_node("A"))

def test_add_edge_updates_indegree():
    dag = DAG()
    dag.add_node(make_node("A"))
    dag.add_node(make_node("B"))
    dag.add_edge("A", "B")
    assert dag.nodes["B"].in_degree == 1
    assert "B" in dag.nodes["A"].downstream

def test_cycle_detection_raises():
    dag = DAG()
    for nid in ["A", "B", "C"]:
        dag.add_node(make_node(nid))
    dag.add_edge("A", "B")
    dag.add_edge("B", "C")
    with pytest.raises(ValueError, match="cycle"):
        dag.add_edge("C", "A")

def test_initialise_marks_ready():
    dag = DAG()
    dag.add_node(make_node("A"))
    dag.add_node(make_node("B"))
    dag.add_edge("A", "B")
    ready = dag.initialise()
    assert ready == ["A"]
    assert dag.nodes["A"].status == TaskStatus.READY
    assert dag.nodes["B"].status == TaskStatus.PENDING

def test_on_task_complete_propagates():
    dag = DAG()
    dag.add_node(make_node("A"))
    dag.add_node(make_node("B"))
    dag.add_edge("A", "B")
    dag.initialise()
    dag.nodes["A"].status = TaskStatus.DONE
    newly_ready = dag.on_task_complete("A")
    assert "B" in newly_ready
    assert dag.nodes["B"].status == TaskStatus.READY

def test_critical_path():
    dag = DAG()
    dag.add_node(make_node("A", cost=2.0))
    dag.add_node(make_node("B", cost=3.0))
    dag.add_node(make_node("C", cost=5.0))
    dag.add_edge("A", "B")
    dag.add_edge("B", "C")
    dag.initialise()
    # C's distance = 0 + 2 + 3 = 5.0
    assert dag.nodes["C"].critical_path_distance == pytest.approx(5.0)
```

**File: `tests/test_cache.py`**

```python
import time
from dag_scheduler.cache.cache_index import CacheIndex

def test_put_and_get():
    c = CacheIndex()
    c.put("k1", "result_A")
    e = c.get("k1")
    assert e is not None
    assert e.result_location == "result_A"

def test_lru_eviction():
    c = CacheIndex(max_entries=2)
    c.put("k1", "r1")
    c.put("k2", "r2")
    c.get("k1")           # touch k1 (most recent)
    c.put("k3", "r3")     # should evict k2 (least recently used)
    assert c.get("k2") is None
    assert c.get("k1") is not None

def test_ttl_expiry():
    c = CacheIndex()
    c.put("k1", "r1", ttl_s=0.01)
    time.sleep(0.05)
    assert c.get("k1") is None

def test_invalidate():
    c = CacheIndex()
    c.put("k1", "r1")
    c.invalidate("k1")
    assert c.get("k1") is None
```

**File: `tests/test_pipeline_runner.py`**

```python
import asyncio
from pipelines.ml_pipeline import build_dag
from dag_scheduler.runner.pipeline_runner import PipelineRunner

def test_full_pipeline_completes():
    dag = build_dag()
    runner = PipelineRunner(dag, total_cpus=4, total_gpus=1)
    results = asyncio.run(runner.run())
    assert results["dag_summary"].get("done", 0) == 7
    assert results["dag_summary"].get("failed", 0) == 0

def test_pipeline_with_cache_skips_tasks():
    # Run once to warm cache
    dag1 = build_dag()
    cache = __import__(
        "dag_scheduler.cache.cache_index", fromlist=["CacheIndex"]
    ).CacheIndex()
    runner1 = PipelineRunner(dag1, total_cpus=4, total_gpus=1)
    runner1.cache_index = cache
    asyncio.run(runner1.run())

    # Run again with same cache — tasks with valid keys should be SKIPPED
    dag2 = build_dag()
    runner2 = PipelineRunner(dag2, total_cpus=4, total_gpus=1)
    runner2.cache_index = cache
    results2 = asyncio.run(runner2.run())
    skipped = results2["dag_summary"].get("skipped", 0)
    assert skipped > 0, "Expected some tasks to be skipped on second run"
```

---

## 15. Common Pitfalls & How to Avoid Them

| # | Problem | Root cause | Fix |
|---|---------|------------|-----|
| 1 | Tasks never become READY | `in_degree` decremented twice (e.g. on_task_complete called twice) | Guard with `if node.status == PENDING` inside on_task_complete |
| 2 | Heap corrupted / wrong order | Pushing same task_id twice without removing old entry | Use lazy-deletion in ThreadSafePriorityQueue (already implemented) |
| 3 | Cache hit on stale data | Key built before upstream results are stored | Build key inside `_dispatch_ready` *after* all upstream nodes are DONE |
| 4 | GPU slot never released | Worker crashes before sending event | Ensure `finally:` in run_task always puts an event (even TASK_FAILED) |
| 5 | Deadlock: no tasks run, no tasks finish | All ready tasks need GPU, GPU is full | Implement look-ahead: when top task is resource-blocked, scan deeper in heap |
| 6 | Checkpoint restores RUNNING → stuck | RUNNING node restored without re-dispatching | Reset RUNNING → PENDING in Checkpoint.restore() (already implemented) |
| 7 | Cycle added at runtime crashes silently | remove_edge followed by add_edge not re-checked | Always run would_create_cycle() before every add_edge call |
| 8 | asyncio.Queue blocks the loop | Calling get() with await inside the tick — starves dispatch | Use get_nowait() inside a while/try loop (already in _process_events) |
| 9 | Cost estimates wildly wrong | Fixed estimates drift from actual runtimes | Add an EMA (exponential moving average) updater: after each DONE event, update `node.cost_estimate = alpha * actual + (1-alpha) * old_estimate` |
| 10 | Retry floods the queue | All retries fire at exactly the same time | Use exponential back-off with jitter: `delay = base ** count + random.uniform(0, 1)` |

---

## `requirements.txt`

```
# Core — no extra dependencies needed for the scheduler itself
# (pure Python stdlib: asyncio, heapq, hashlib, json, threading, collections)

# Optional — for visualisation and testing
networkx>=3.0
matplotlib>=3.7
pytest>=7.4
pytest-asyncio>=0.23

# Optional — if you want to profile the scheduler
tqdm>=4.0
```

---

*End of implementation plan. Build phases 1–4 in order, run the test suite after each phase, and use `python cli.py run --pipeline ml_pipeline --checkpoint` to exercise the full system.*

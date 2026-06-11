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
            "resource":       self.resource.value,
            "cost_estimate":  self.cost_estimate,
            "max_retries":    self.max_retries,
            "retry_count":    self.retry_count,
            "error":          self.error,
            "started_at":     self.started_at,
            "finished_at":    self.finished_at,
            "upstream":       list(self.upstream),
            "downstream":     list(self.downstream),
            "in_degree":      self.in_degree,
        }

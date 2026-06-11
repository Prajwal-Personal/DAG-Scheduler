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

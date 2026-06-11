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

    def __init__(self, total_cpus: int = 4, total_gpus: int = 1, max_parallelism: int = 100):
        self._total_cpus = total_cpus
        self._total_gpus = total_gpus
        self._avail_cpus = total_cpus
        self._avail_gpus = total_gpus
        self._max_parallelism = max_parallelism
        self._active_tasks = 0
        self._lock = threading.Lock()

    def can_allocate(self, resource: ResourceType) -> bool:
        with self._lock:
            if self._active_tasks >= self._max_parallelism:
                return False
            if resource == ResourceType.CPU:
                return self._avail_cpus > 0
            elif resource == ResourceType.GPU:
                return self._avail_gpus > 0
            else:  # MIXED
                return self._avail_cpus > 0 and self._avail_gpus > 0

    def allocate(self, resource: ResourceType) -> None:
        with self._lock:
            if self._active_tasks >= self._max_parallelism:
                raise RuntimeError("Max parallelism reached")
            self._active_tasks += 1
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
            self._active_tasks = max(0, self._active_tasks - 1)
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
                "active_tasks": self._active_tasks,
                "max_parallelism": self._max_parallelism
            }

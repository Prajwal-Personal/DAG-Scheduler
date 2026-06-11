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

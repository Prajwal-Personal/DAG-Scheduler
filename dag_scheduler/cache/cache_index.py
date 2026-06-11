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

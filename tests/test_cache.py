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

def test_miss_returns_none():
    c = CacheIndex()
    assert c.get("nonexistent") is None

def test_expected_gain():
    c = CacheIndex()
    c.put("k1", "r1")
    # Initially 0 hits, gain = 0
    assert c.expected_gain("k1") == 0.0
    c.get("k1")  # 1 hit
    assert c.expected_gain("k1") == 0.1  # 1/10

def test_stats():
    c = CacheIndex()
    c.put("k1", "r1")
    c.put("k2", "r2")
    stats = c.stats()
    assert stats["total_entries"] == 2
    assert stats["valid_entries"] == 2

def test_no_overwrite():
    c = CacheIndex()
    c.put("k1", "original")
    c.put("k1", "duplicate")
    e = c.get("k1")
    assert e.result_location == "original"  # first write wins

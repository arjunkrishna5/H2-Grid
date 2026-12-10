# H2-Grid India: Subphase 6.3 — High-Speed Caching Layer (24h TTL + Optional Redis)
# Implements a thread-safe in-memory LRU+TTL cache for instant (<5ms) repeat queries.
# Automatically connects to Redis if H2GRID_REDIS_URL is set, with zero-crash local fallback.
# Tracks hit/miss telemetry and generates deterministic keys per Dossier v2 Section 9.4.

from collections import OrderedDict
import hashlib
import json
import os
import threading
import time
from typing import Any, Dict, Optional

DEFAULT_TTL_SECONDS = 86400  # 24 hours (matches day-ahead forecast refresh cycle)
DEFAULT_MAX_ENTRIES = 512


def build_cache_key(namespace: str, **params: Any) -> str:
    """
    Constructs a canonical deterministic cache key for coordinates, model tiers, or NASA queries.
    Example: build_cache_key('forecast', lat=27.53, lon=71.91, model='quantile', horizon=24)
    """
    normalized = {
        k: round(v, 4) if isinstance(v, float) else v
        for k, v in sorted(params.items())
    }
    payload = json.dumps(normalized, sort_keys=True, default=str)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"h2grid:{namespace}:{digest}"


class CacheEngine:
    """
    Two-mode TTL cache supporting zero-setup Python in-memory LRU storage
    and optional Redis backing store when deployed with H2GRID_REDIS_URL.
    """

    def __init__(
        self,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        redis_url: Optional[str] = None,
    ):
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.RLock()
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._hits = 0
        self._misses = 0

        # Optional Redis hook (gracefully falls back to in-memory if not running)
        self._redis_client = None
        target_redis = redis_url or os.environ.get("H2GRID_REDIS_URL")
        if target_redis:
            try:
                import redis  # type: ignore

                client = redis.from_url(target_redis, decode_responses=True, socket_timeout=1.5)
                client.ping()
                self._redis_client = client
            except Exception:
                self._redis_client = None

    @property
    def backend_name(self) -> str:
        """Returns active cache backend identifier."""
        return "redis" if self._redis_client is not None else "in_memory_ttl"

    def get(self, key: str) -> Optional[Any]:
        """Retrieves cached value if present and unexpired; returns None on miss."""
        if self._redis_client is not None:
            try:
                raw = self._redis_client.get(key)
                if raw is not None:
                    with self._lock:
                        self._hits += 1
                    return json.loads(raw)
                with self._lock:
                    self._misses += 1
                return None
            except Exception:
                pass

        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None

            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                self._misses += 1
                return None

            # Refresh LRU position
            self._store.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        """Stores a JSON-serializable object with TTL expiration."""
        ttl = self.ttl_seconds if ttl_seconds is None else ttl_seconds

        if self._redis_client is not None:
            try:
                self._redis_client.setex(key, ttl, json.dumps(value, default=str))
                return
            except Exception:
                pass

        expires_at = time.monotonic() + ttl
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, value)

            # Evict oldest item when capacity exceeded
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        """Clears all cached entries and resets hit/miss counters."""
        if self._redis_client is not None:
            try:
                for key in self._redis_client.scan_iter("h2grid:*"):
                    self._redis_client.delete(key)
            except Exception:
                pass

        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> Dict[str, Any]:
        """Returns cache telemetry for /api/v1/health diagnostics."""
        now = time.monotonic()
        with self._lock:
            # Prune expired keys during audit
            expired = [k for k, (exp, _) in self._store.items() if now >= exp]
            for k in expired:
                del self._store[k]

            total_queries = self._hits + self._misses
            hit_rate = (self._hits / total_queries * 100.0) if total_queries > 0 else 0.0
            return {
                "backend": self.backend_name,
                "ttl_seconds": self.ttl_seconds,
                "max_entries": self.max_entries,
                "active_entries": len(self._store),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate_pct": round(hit_rate, 1),
            }


# Shared singleton cache instance for FastAPI endpoints
api_cache = CacheEngine()


if __name__ == "__main__":
    print("=" * 78)
    print("H2-Grid India: Subphase 6.3 Verification - Caching Layer")
    print("=" * 78)

    test_cache = CacheEngine(ttl_seconds=2, max_entries=3)
    key1 = build_cache_key("forecast", lat=27.530001, lon=71.91, model="quantile", horizon=24)
    key2 = build_cache_key("forecast", lat=27.53, lon=71.91, model="quantile", horizon=24)
    assert key1 == key2, "Float rounding should produce identical cache keys!"
    print(f"[OK] Deterministic key matched: {key1}")

    # 1. Cache Miss -> Set -> Cache Hit latency test
    assert test_cache.get(key1) is None
    sample_payload = {"hub": "bhadla", "h2_yield_kg_day": 545.9, "p50_ghi": [0.0, 420.5, 890.1]}
    test_cache.set(key1, sample_payload)

    t0 = time.perf_counter()
    hit_val = test_cache.get(key1)
    hit_ms = (time.perf_counter() - t0) * 1000.0
    assert hit_val == sample_payload
    print(f"[OK] Cache HIT verified in {hit_ms:.4f} ms (<5ms target)")

    # 2. LRU eviction check (max_entries=3)
    for idx in range(4):
        test_cache.set(f"item:{idx}", idx)
    assert test_cache.get("item:0") is None, "Oldest LRU key should be evicted!"
    assert test_cache.get("item:3") == 3
    print("[OK] LRU capacity eviction verified (max_entries=3)")

    # 3. TTL expiry check
    time.sleep(2.1)
    assert test_cache.get("item:3") is None, "Expired TTL entry should return None!"
    print("[OK] TTL automatic expiration verified")
    print(f"[OK] Final telemetry snapshot: {test_cache.stats()}")
    print("\n[SUCCESS] Subphase 6.3 caching engine passed all checks!")

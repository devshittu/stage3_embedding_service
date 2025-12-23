"""
Performance Optimization Utilities for Stage 3 Embedding Service.

Provides:
- Embedding caching (LRU, Redis)
- Connection pooling
- Batch optimization
- Resource management
"""

import hashlib
import logging
from typing import Any, Optional, List, Callable
from functools import lru_cache, wraps
import pickle
import json

logger = logging.getLogger(__name__)


# ============================================================================
# EMBEDDING CACHE
# ============================================================================


class EmbeddingCache:
    """
    Cache for embeddings to avoid recomputation.

    Supports both in-memory (LRU) and Redis-backed caching.
    """

    def __init__(
        self,
        backend: str = "memory",
        max_size: int = 10000,
        redis_url: Optional[str] = None,
        ttl_seconds: int = 86400,
    ):
        """
        Initialize embedding cache.

        Args:
            backend: Cache backend ('memory' or 'redis')
            max_size: Maximum cache size for memory backend
            redis_url: Redis URL for Redis backend
            ttl_seconds: Time-to-live for cached items (Redis only)
        """
        self.backend = backend
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds

        if backend == "redis":
            try:
                import redis

                self.redis_client = redis.Redis.from_url(redis_url)
                self.redis_client.ping()
                logger.info(f"Redis cache initialized: {redis_url}")
            except Exception as e:
                logger.error(
                    f"Failed to initialize Redis cache: {e}, "
                    f"falling back to memory"
                )
                self.backend = "memory"

        if self.backend == "memory":
            # Use OrderedDict for LRU functionality
            from collections import OrderedDict

            self.memory_cache = OrderedDict()
            logger.info(f"Memory cache initialized (max_size={max_size})")

        self.hits = 0
        self.misses = 0

    def _generate_key(self, text: str, model_name: str) -> str:
        """
        Generate cache key for text and model.

        Args:
            text: Input text
            model_name: Embedding model name

        Returns:
            Cache key (hash)
        """
        content = f"{model_name}:{text}"
        return hashlib.sha256(content.encode()).hexdigest()

    def get(
        self, text: str, model_name: str
    ) -> Optional[List[float]]:
        """
        Get cached embedding.

        Args:
            text: Input text
            model_name: Embedding model name

        Returns:
            Cached embedding vector or None
        """
        key = self._generate_key(text, model_name)

        try:
            if self.backend == "redis":
                cached = self.redis_client.get(key)
                if cached:
                    self.hits += 1
                    return pickle.loads(cached)
            else:  # memory
                if key in self.memory_cache:
                    # Move to end (LRU)
                    embedding = self.memory_cache.pop(key)
                    self.memory_cache[key] = embedding
                    self.hits += 1
                    return embedding

            self.misses += 1
            return None

        except Exception as e:
            logger.warning(f"Cache get failed: {e}")
            self.misses += 1
            return None

    def set(
        self, text: str, model_name: str, embedding: List[float]
    ):
        """
        Cache embedding.

        Args:
            text: Input text
            model_name: Embedding model name
            embedding: Embedding vector to cache
        """
        key = self._generate_key(text, model_name)

        try:
            if self.backend == "redis":
                self.redis_client.setex(
                    key, self.ttl_seconds, pickle.dumps(embedding)
                )
            else:  # memory
                # Enforce max size (LRU eviction)
                if len(self.memory_cache) >= self.max_size:
                    self.memory_cache.popitem(last=False)

                self.memory_cache[key] = embedding

        except Exception as e:
            logger.warning(f"Cache set failed: {e}")

    def get_statistics(self) -> dict:
        """Get cache statistics."""
        total_requests = self.hits + self.misses
        hit_rate = (
            (self.hits / total_requests * 100) if total_requests > 0 else 0
        )

        stats = {
            "backend": self.backend,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_pct": hit_rate,
            "total_requests": total_requests,
        }

        if self.backend == "memory":
            stats["cache_size"] = len(self.memory_cache)
            stats["max_size"] = self.max_size

        return stats

    def clear(self):
        """Clear cache."""
        if self.backend == "redis":
            # Clear only embeddings (careful with shared Redis)
            logger.warning(
                "Redis cache clear not implemented (requires key scanning)"
            )
        else:
            self.memory_cache.clear()

        self.hits = 0
        self.misses = 0
        logger.info("Cache cleared")


def cache_embeddings(cache: EmbeddingCache):
    """
    Decorator to cache embedding generation.

    Args:
        cache: EmbeddingCache instance

    Example:
        embedding_cache = EmbeddingCache()

        @cache_embeddings(embedding_cache)
        def generate_embedding(text, model_name):
            # Generate embedding
            return embedding
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(text: str, model_name: str, *args, **kwargs):
            # Try cache first
            cached = cache.get(text, model_name)
            if cached is not None:
                return cached

            # Generate and cache
            embedding = func(text, model_name, *args, **kwargs)
            cache.set(text, model_name, embedding)

            return embedding

        return wrapper

    return decorator


# ============================================================================
# CONNECTION POOLING
# ============================================================================


class ConnectionPool:
    """
    Generic connection pool for external services.

    Manages connection lifecycle and prevents resource exhaustion.
    """

    def __init__(
        self,
        create_connection: Callable,
        max_connections: int = 10,
        timeout: float = 30.0,
    ):
        """
        Initialize connection pool.

        Args:
            create_connection: Function to create new connections
            max_connections: Maximum number of connections
            timeout: Connection timeout
        """
        self.create_connection = create_connection
        self.max_connections = max_connections
        self.timeout = timeout

        self.pool = []
        self.in_use = set()

    def acquire(self):
        """
        Acquire connection from pool.

        Returns:
            Connection object
        """
        # Reuse idle connection
        if self.pool:
            conn = self.pool.pop()
            self.in_use.add(id(conn))
            return conn

        # Create new connection if under limit
        if len(self.in_use) < self.max_connections:
            conn = self.create_connection()
            self.in_use.add(id(conn))
            return conn

        # Wait for connection to become available
        import time

        start = time.time()
        while time.time() - start < self.timeout:
            if self.pool:
                conn = self.pool.pop()
                self.in_use.add(id(conn))
                return conn
            time.sleep(0.1)

        raise TimeoutError("Connection pool exhausted")

    def release(self, conn):
        """
        Release connection back to pool.

        Args:
            conn: Connection to release
        """
        conn_id = id(conn)
        if conn_id in self.in_use:
            self.in_use.remove(conn_id)
            self.pool.append(conn)

    def close_all(self):
        """Close all connections."""
        for conn in self.pool:
            try:
                if hasattr(conn, "close"):
                    conn.close()
            except Exception as e:
                logger.warning(f"Error closing connection: {e}")

        self.pool.clear()
        self.in_use.clear()


# ============================================================================
# BATCH OPTIMIZATION
# ============================================================================


class BatchProcessor:
    """
    Optimized batch processor with dynamic batching.

    Automatically adjusts batch size based on performance.
    """

    def __init__(
        self,
        process_func: Callable,
        initial_batch_size: int = 32,
        min_batch_size: int = 8,
        max_batch_size: int = 128,
        target_time_ms: float = 1000.0,
    ):
        """
        Initialize batch processor.

        Args:
            process_func: Function to process batch
            initial_batch_size: Starting batch size
            min_batch_size: Minimum batch size
            max_batch_size: Maximum batch size
            target_time_ms: Target processing time per batch
        """
        self.process_func = process_func
        self.batch_size = initial_batch_size
        self.min_batch_size = min_batch_size
        self.max_batch_size = max_batch_size
        self.target_time_ms = target_time_ms

        self.total_processed = 0
        self.total_time_ms = 0

    def process(self, items: List[Any]) -> List[Any]:
        """
        Process items in optimized batches.

        Args:
            items: List of items to process

        Returns:
            List of processed results
        """
        results = []

        for i in range(0, len(items), self.batch_size):
            batch = items[i : i + self.batch_size]

            import time

            start = time.time()
            batch_results = self.process_func(batch)
            elapsed_ms = (time.time() - start) * 1000

            results.extend(batch_results)

            self.total_processed += len(batch)
            self.total_time_ms += elapsed_ms

            # Adjust batch size based on performance
            self._adjust_batch_size(elapsed_ms)

        return results

    def _adjust_batch_size(self, elapsed_ms: float):
        """
        Dynamically adjust batch size based on performance.

        Args:
            elapsed_ms: Time taken for last batch
        """
        if elapsed_ms > self.target_time_ms * 1.2:
            # Too slow, reduce batch size
            new_size = max(
                self.min_batch_size, int(self.batch_size * 0.8)
            )
            if new_size != self.batch_size:
                logger.debug(
                    f"Reducing batch size: {self.batch_size} -> {new_size}"
                )
                self.batch_size = new_size

        elif elapsed_ms < self.target_time_ms * 0.8:
            # Too fast, increase batch size
            new_size = min(
                self.max_batch_size, int(self.batch_size * 1.2)
            )
            if new_size != self.batch_size:
                logger.debug(
                    f"Increasing batch size: {self.batch_size} -> {new_size}"
                )
                self.batch_size = new_size

    def get_statistics(self) -> dict:
        """Get processing statistics."""
        avg_time_per_item = (
            (self.total_time_ms / self.total_processed)
            if self.total_processed > 0
            else 0
        )

        return {
            "total_processed": self.total_processed,
            "total_time_ms": self.total_time_ms,
            "current_batch_size": self.batch_size,
            "avg_time_per_item_ms": avg_time_per_item,
        }


# ============================================================================
# RESOURCE MANAGEMENT
# ============================================================================


class GPUMemoryManager:
    """
    Manage GPU memory to prevent OOM errors.

    Monitors GPU memory and clears cache when needed.
    """

    def __init__(self, threshold_mb: float = 14000.0):
        """
        Initialize GPU memory manager.

        Args:
            threshold_mb: Memory threshold for cache clearing (MB)
        """
        self.threshold_mb = threshold_mb

    def check_and_clear(self):
        """Check GPU memory and clear cache if needed."""
        try:
            import torch

            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / (1024**2)
                reserved = torch.cuda.memory_reserved() / (1024**2)

                if allocated > self.threshold_mb:
                    logger.warning(
                        f"GPU memory high ({allocated:.0f}MB), "
                        f"clearing cache"
                    )
                    torch.cuda.empty_cache()
                    import gc

                    gc.collect()

                    logger.info(
                        f"GPU memory after clear: "
                        f"{torch.cuda.memory_allocated() / (1024**2):.0f}MB"
                    )

        except Exception as e:
            logger.warning(f"GPU memory check failed: {e}")

    def get_memory_info(self) -> dict:
        """Get GPU memory information."""
        try:
            import torch

            if torch.cuda.is_available():
                return {
                    "allocated_mb": torch.cuda.memory_allocated()
                    / (1024**2),
                    "reserved_mb": torch.cuda.memory_reserved()
                    / (1024**2),
                    "max_allocated_mb": torch.cuda.max_memory_allocated()
                    / (1024**2),
                }
        except Exception as e:
            logger.warning(f"Failed to get GPU memory info: {e}")

        return {}

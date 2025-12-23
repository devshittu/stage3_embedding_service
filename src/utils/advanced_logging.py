"""
Advanced Structured Logging for Stage 3 Embedding Service.

Provides:
- Correlation ID tracking
- Contextual logging with request/job context
- Performance metrics logging
- Structured log aggregation
- Log sampling for high-volume scenarios
"""

import logging
import time
import uuid
import contextvars
from typing import Any, Dict, Optional
from datetime import datetime
from functools import wraps

# Context variables for request/job tracking
correlation_id_var = contextvars.ContextVar("correlation_id", default=None)
job_id_var = contextvars.ContextVar("job_id", default=None)
document_id_var = contextvars.ContextVar("document_id", default=None)


class ContextualLogger:
    """
    Logger with automatic context injection.

    Automatically includes correlation IDs, job IDs, and document IDs
    in all log messages.
    """

    def __init__(self, name: str):
        """
        Initialize contextual logger.

        Args:
            name: Logger name (typically __name__)
        """
        self.logger = logging.getLogger(name)
        self.name = name

    def _add_context(self, extra: Optional[Dict[str, Any]] = None) -> Dict:
        """Add contextual information to log extra fields."""
        context = {}

        # Add correlation ID
        correlation_id = correlation_id_var.get()
        if correlation_id:
            context["correlation_id"] = correlation_id

        # Add job ID
        job_id = job_id_var.get()
        if job_id:
            context["job_id"] = job_id

        # Add document ID
        document_id = document_id_var.get()
        if document_id:
            context["document_id"] = document_id

        # Merge with provided extra
        if extra:
            context.update(extra)

        return context

    def debug(self, msg: str, extra: Optional[Dict] = None):
        """Log debug message with context."""
        self.logger.debug(msg, extra=self._add_context(extra))

    def info(self, msg: str, extra: Optional[Dict] = None):
        """Log info message with context."""
        self.logger.info(msg, extra=self._add_context(extra))

    def warning(self, msg: str, extra: Optional[Dict] = None):
        """Log warning message with context."""
        self.logger.warning(msg, extra=self._add_context(extra))

    def error(self, msg: str, extra: Optional[Dict] = None, exc_info=None):
        """Log error message with context."""
        self.logger.error(msg, extra=self._add_context(extra), exc_info=exc_info)

    def critical(self, msg: str, extra: Optional[Dict] = None, exc_info=None):
        """Log critical message with context."""
        self.logger.critical(
            msg, extra=self._add_context(extra), exc_info=exc_info
        )


def get_contextual_logger(name: str) -> ContextualLogger:
    """
    Get a contextual logger instance.

    Args:
        name: Logger name (typically __name__)

    Returns:
        ContextualLogger instance
    """
    return ContextualLogger(name)


# ============================================================================
# CONTEXT MANAGERS
# ============================================================================


class LogContext:
    """
    Context manager for setting log context.

    Example:
        with LogContext(correlation_id="abc123", job_id="job_456"):
            logger.info("Processing document")  # Includes context
    """

    def __init__(
        self,
        correlation_id: Optional[str] = None,
        job_id: Optional[str] = None,
        document_id: Optional[str] = None,
    ):
        self.correlation_id = correlation_id or str(uuid.uuid4())
        self.job_id = job_id
        self.document_id = document_id

        self.tokens = []

    def __enter__(self):
        """Set context variables."""
        self.tokens.append(correlation_id_var.set(self.correlation_id))

        if self.job_id:
            self.tokens.append(job_id_var.set(self.job_id))

        if self.document_id:
            self.tokens.append(document_id_var.set(self.document_id))

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Reset context variables."""
        for token in self.tokens:
            if token:
                token.var.reset(token)


# ============================================================================
# PERFORMANCE LOGGING
# ============================================================================


class PerformanceLogger:
    """
    Logger for tracking performance metrics.

    Tracks execution time, throughput, and resource usage.
    """

    def __init__(self, name: str):
        self.logger = get_contextual_logger(name)
        self.start_time = None
        self.operation_name = None

    def __enter__(self):
        """Start performance tracking."""
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Log performance metrics."""
        if self.start_time and self.operation_name:
            elapsed = (time.time() - self.start_time) * 1000  # ms

            self.logger.info(
                f"Performance: {self.operation_name}",
                extra={
                    "operation": self.operation_name,
                    "duration_ms": elapsed,
                    "success": exc_type is None,
                },
            )

    def set_operation(self, name: str):
        """Set operation name for logging."""
        self.operation_name = name


def log_performance(operation_name: str):
    """
    Decorator to log function performance.

    Args:
        operation_name: Name of operation for logging

    Example:
        @log_performance("embed_document")
        def embed_document(doc):
            # Function code
            pass
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            logger = get_contextual_logger(func.__module__)

            try:
                result = func(*args, **kwargs)
                elapsed = (time.time() - start_time) * 1000

                logger.info(
                    f"Performance: {operation_name} completed",
                    extra={
                        "operation": operation_name,
                        "function": func.__name__,
                        "duration_ms": elapsed,
                        "success": True,
                    },
                )

                return result

            except Exception as e:
                elapsed = (time.time() - start_time) * 1000

                logger.error(
                    f"Performance: {operation_name} failed",
                    extra={
                        "operation": operation_name,
                        "function": func.__name__,
                        "duration_ms": elapsed,
                        "success": False,
                        "error": str(e),
                    },
                    exc_info=True,
                )
                raise

        return wrapper

    return decorator


# ============================================================================
# BATCH LOGGING
# ============================================================================


class BatchLogger:
    """
    Logger for batch operations with progress tracking.

    Logs progress at intervals to avoid log spam.
    """

    def __init__(
        self, name: str, total_items: int, log_interval: int = 10
    ):
        """
        Initialize batch logger.

        Args:
            name: Logger name
            total_items: Total number of items in batch
            log_interval: Log progress every N items
        """
        self.logger = get_contextual_logger(name)
        self.total_items = total_items
        self.log_interval = log_interval

        self.processed = 0
        self.failed = 0
        self.start_time = time.time()
        self.last_log_time = self.start_time

    def log_progress(self, success: bool = True):
        """
        Log progress for one item.

        Args:
            success: Whether item processed successfully
        """
        self.processed += 1
        if not success:
            self.failed += 1

        # Log at intervals
        if self.processed % self.log_interval == 0:
            self._log_status()

    def finish(self):
        """Log final batch statistics."""
        self._log_status(final=True)

    def _log_status(self, final: bool = False):
        """Log current status."""
        elapsed = time.time() - self.start_time
        progress_pct = (self.processed / self.total_items) * 100

        items_per_sec = (
            self.processed / elapsed if elapsed > 0 else 0
        )

        eta_seconds = (
            (self.total_items - self.processed) / items_per_sec
            if items_per_sec > 0
            else 0
        )

        log_msg = (
            "Batch complete" if final else "Batch progress"
        )

        self.logger.info(
            log_msg,
            extra={
                "processed": self.processed,
                "total": self.total_items,
                "failed": self.failed,
                "progress_pct": progress_pct,
                "elapsed_seconds": elapsed,
                "items_per_second": items_per_sec,
                "eta_seconds": eta_seconds if not final else None,
            },
        )


# ============================================================================
# LOG SAMPLING
# ============================================================================


class SampledLogger:
    """
    Logger that samples high-volume log messages.

    Useful for avoiding log spam in tight loops.
    """

    def __init__(self, name: str, sample_rate: float = 0.01):
        """
        Initialize sampled logger.

        Args:
            name: Logger name
            sample_rate: Fraction of messages to log (0.0-1.0)
        """
        self.logger = get_contextual_logger(name)
        self.sample_rate = sample_rate
        self.message_counts = {}

    def should_log(self, message_key: str) -> bool:
        """
        Determine if message should be logged.

        Args:
            message_key: Unique key for message type

        Returns:
            True if should log
        """
        import random

        # Always log first occurrence
        if message_key not in self.message_counts:
            self.message_counts[message_key] = 1
            return True

        self.message_counts[message_key] += 1

        # Sample based on rate
        return random.random() < self.sample_rate

    def debug_sampled(
        self, message_key: str, msg: str, extra: Optional[Dict] = None
    ):
        """Log debug message with sampling."""
        if self.should_log(message_key):
            self.logger.debug(msg, extra=extra)

    def info_sampled(
        self, message_key: str, msg: str, extra: Optional[Dict] = None
    ):
        """Log info message with sampling."""
        if self.should_log(message_key):
            self.logger.info(msg, extra=extra)


# ============================================================================
# METRICS LOGGING
# ============================================================================


class MetricsLogger:
    """
    Logger for system metrics.

    Tracks and logs resource usage, throughput, etc.
    """

    def __init__(self, name: str):
        self.logger = get_contextual_logger(name)

    def log_gpu_metrics(self):
        """Log GPU utilization and memory."""
        try:
            import gputil

            gpus = gputil.getGPUs()
            for gpu in gpus:
                self.logger.info(
                    "GPU metrics",
                    extra={
                        "gpu_id": gpu.id,
                        "gpu_name": gpu.name,
                        "utilization_pct": gpu.load * 100,
                        "memory_used_mb": gpu.memoryUsed,
                        "memory_total_mb": gpu.memoryTotal,
                        "memory_pct": (gpu.memoryUsed / gpu.memoryTotal) * 100,
                        "temperature_c": gpu.temperature,
                    },
                )
        except Exception as e:
            self.logger.warning(f"Failed to get GPU metrics: {e}")

    def log_system_metrics(self):
        """Log CPU and memory usage."""
        try:
            import psutil

            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()

            self.logger.info(
                "System metrics",
                extra={
                    "cpu_percent": cpu_percent,
                    "memory_used_gb": memory.used / (1024**3),
                    "memory_total_gb": memory.total / (1024**3),
                    "memory_percent": memory.percent,
                    "memory_available_gb": memory.available / (1024**3),
                },
            )
        except Exception as e:
            self.logger.warning(f"Failed to get system metrics: {e}")

    def log_throughput(
        self, operation: str, count: int, elapsed_seconds: float
    ):
        """
        Log throughput metrics.

        Args:
            operation: Operation name
            count: Number of items processed
            elapsed_seconds: Time elapsed
        """
        throughput = count / elapsed_seconds if elapsed_seconds > 0 else 0

        self.logger.info(
            f"Throughput: {operation}",
            extra={
                "operation": operation,
                "count": count,
                "elapsed_seconds": elapsed_seconds,
                "items_per_second": throughput,
            },
        )

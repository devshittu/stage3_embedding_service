"""
Sophisticated Error Handling for Stage 3 Embedding Service.

Provides:
- Custom exception hierarchy
- Retry logic with exponential backoff
- Circuit breaker pattern
- Error tracking and alerting
- Graceful degradation
"""

import logging
import time
import functools
from typing import Callable, Any, Optional, Type, Tuple
from datetime import datetime, timedelta
from enum import Enum

logger = logging.getLogger(__name__)


# ============================================================================
# CUSTOM EXCEPTION HIERARCHY
# ============================================================================


class EmbeddingServiceError(Exception):
    """Base exception for all embedding service errors."""

    def __init__(self, message: str, details: Optional[dict] = None):
        self.message = message
        self.details = details or {}
        self.timestamp = datetime.utcnow().isoformat() + "Z"
        super().__init__(self.message)

    def to_dict(self) -> dict:
        """Convert exception to dictionary for logging/API responses."""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
            "timestamp": self.timestamp,
        }


class ModelLoadError(EmbeddingServiceError):
    """Error loading embedding model."""

    pass


class EmbeddingGenerationError(EmbeddingServiceError):
    """Error during embedding generation."""

    pass


class VectorStorageError(EmbeddingServiceError):
    """Error with vector storage operations."""

    pass


class InputValidationError(EmbeddingServiceError):
    """Error validating input data."""

    pass


class ResourceExhaustedError(EmbeddingServiceError):
    """System resources exhausted (GPU memory, RAM, etc.)."""

    pass


class ExternalServiceError(EmbeddingServiceError):
    """Error communicating with external service (Pinecone, Redis, etc.)."""

    pass


# ============================================================================
# RETRY LOGIC WITH EXPONENTIAL BACKOFF
# ============================================================================


class RetryConfig:
    """Configuration for retry logic."""

    def __init__(
        self,
        max_attempts: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        exponential_base: float = 2.0,
        jitter: bool = True,
    ):
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base
        self.jitter = jitter


def retry_with_backoff(
    exceptions: Tuple[Type[Exception], ...] = (Exception,),
    config: Optional[RetryConfig] = None,
):
    """
    Decorator for retry logic with exponential backoff.

    Args:
        exceptions: Tuple of exception types to retry on
        config: RetryConfig object (uses defaults if None)

    Example:
        @retry_with_backoff(
            exceptions=(ConnectionError, TimeoutError),
            config=RetryConfig(max_attempts=5)
        )
        def my_function():
            # Function code
            pass
    """
    if config is None:
        config = RetryConfig()

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            last_exception = None

            for attempt in range(1, config.max_attempts + 1):
                try:
                    return func(*args, **kwargs)

                except exceptions as e:
                    last_exception = e

                    if attempt == config.max_attempts:
                        logger.error(
                            f"Function {func.__name__} failed after "
                            f"{config.max_attempts} attempts: {e}",
                            extra={
                                "function": func.__name__,
                                "attempt": attempt,
                                "error": str(e),
                            },
                        )
                        raise

                    # Calculate delay with exponential backoff
                    delay = min(
                        config.base_delay
                        * (config.exponential_base ** (attempt - 1)),
                        config.max_delay,
                    )

                    # Add jitter to prevent thundering herd
                    if config.jitter:
                        import random

                        delay = delay * (0.5 + random.random())

                    logger.warning(
                        f"Function {func.__name__} failed (attempt {attempt}/"
                        f"{config.max_attempts}), retrying in {delay:.2f}s: {e}",
                        extra={
                            "function": func.__name__,
                            "attempt": attempt,
                            "delay": delay,
                            "error": str(e),
                        },
                    )

                    time.sleep(delay)

            raise last_exception

        return wrapper

    return decorator


# ============================================================================
# CIRCUIT BREAKER PATTERN
# ============================================================================


class CircuitState(Enum):
    """Circuit breaker states."""

    CLOSED = "closed"  # Normal operation
    OPEN = "open"  # Circuit broken, reject requests
    HALF_OPEN = "half_open"  # Testing if service recovered


class CircuitBreaker:
    """
    Circuit breaker for preventing cascading failures.

    Opens circuit after failure threshold, preventing further requests.
    Automatically attempts recovery after timeout.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        expected_exception: Type[Exception] = Exception,
    ):
        """
        Initialize circuit breaker.

        Args:
            failure_threshold: Number of failures before opening circuit
            recovery_timeout: Seconds to wait before attempting recovery
            expected_exception: Exception type to track
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception

        self.failure_count = 0
        self.last_failure_time: Optional[datetime] = None
        self.state = CircuitState.CLOSED

    def call(self, func: Callable, *args, **kwargs) -> Any:
        """
        Call function through circuit breaker.

        Args:
            func: Function to call
            *args, **kwargs: Arguments to pass to function

        Returns:
            Function result

        Raises:
            Exception if circuit is open
        """
        if self.state == CircuitState.OPEN:
            # Check if recovery timeout elapsed
            if self._should_attempt_reset():
                self.state = CircuitState.HALF_OPEN
                logger.info("Circuit breaker entering HALF_OPEN state")
            else:
                raise EmbeddingServiceError(
                    "Circuit breaker is OPEN - service unavailable",
                    details={
                        "failure_count": self.failure_count,
                        "last_failure": self.last_failure_time.isoformat()
                        if self.last_failure_time
                        else None,
                    },
                )

        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result

        except self.expected_exception as e:
            self._on_failure()
            raise e

    def _on_success(self):
        """Handle successful call."""
        self.failure_count = 0
        if self.state == CircuitState.HALF_OPEN:
            self.state = CircuitState.CLOSED
            logger.info("Circuit breaker recovered - state is CLOSED")

    def _on_failure(self):
        """Handle failed call."""
        self.failure_count += 1
        self.last_failure_time = datetime.utcnow()

        if self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN
            logger.error(
                f"Circuit breaker OPEN after {self.failure_count} failures",
                extra={
                    "failure_count": self.failure_count,
                    "threshold": self.failure_threshold,
                },
            )

    def _should_attempt_reset(self) -> bool:
        """Check if enough time elapsed to attempt recovery."""
        if self.last_failure_time is None:
            return True

        elapsed = (datetime.utcnow() - self.last_failure_time).total_seconds()
        return elapsed >= self.recovery_timeout

    def reset(self):
        """Manually reset circuit breaker."""
        self.failure_count = 0
        self.state = CircuitState.CLOSED
        logger.info("Circuit breaker manually reset")


def circuit_breaker(
    failure_threshold: int = 5,
    recovery_timeout: float = 60.0,
    expected_exception: Type[Exception] = Exception,
):
    """
    Decorator for circuit breaker pattern.

    Example:
        @circuit_breaker(failure_threshold=3, recovery_timeout=30.0)
        def call_external_service():
            # Function code
            pass
    """
    breaker = CircuitBreaker(
        failure_threshold=failure_threshold,
        recovery_timeout=recovery_timeout,
        expected_exception=expected_exception,
    )

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            return breaker.call(func, *args, **kwargs)

        wrapper.circuit_breaker = breaker  # Expose breaker for manual control
        return wrapper

    return decorator


# ============================================================================
# TIMEOUT DECORATOR
# ============================================================================


def timeout(seconds: float):
    """
    Decorator to add timeout to function execution.

    Args:
        seconds: Maximum execution time

    Example:
        @timeout(30.0)
        def long_running_function():
            # Function code
            pass
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            import signal

            def timeout_handler(signum, frame):
                raise TimeoutError(
                    f"Function {func.__name__} timed out after {seconds}s"
                )

            # Set timeout
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(int(seconds))

            try:
                result = func(*args, **kwargs)
            finally:
                # Cancel timeout
                signal.alarm(0)

            return result

        return wrapper

    return decorator


# ============================================================================
# ERROR TRACKING AND ALERTING
# ============================================================================


class ErrorTracker:
    """
    Track errors for monitoring and alerting.

    Maintains error statistics and triggers alerts on thresholds.
    """

    def __init__(
        self, alert_threshold: int = 10, alert_window_seconds: float = 60.0
    ):
        """
        Initialize error tracker.

        Args:
            alert_threshold: Number of errors before alerting
            alert_window_seconds: Time window for counting errors
        """
        self.alert_threshold = alert_threshold
        self.alert_window = timedelta(seconds=alert_window_seconds)

        self.errors = []  # List of (timestamp, error) tuples
        self.total_errors = 0
        self.errors_by_type = {}

    def track_error(self, error: Exception, context: Optional[dict] = None):
        """
        Track an error occurrence.

        Args:
            error: Exception that occurred
            context: Additional context information
        """
        timestamp = datetime.utcnow()
        error_type = type(error).__name__

        # Track error
        self.errors.append((timestamp, error, context))
        self.total_errors += 1

        # Count by type
        if error_type not in self.errors_by_type:
            self.errors_by_type[error_type] = 0
        self.errors_by_type[error_type] += 1

        # Clean old errors
        self._clean_old_errors()

        # Check if alert needed
        if self._should_alert():
            self._trigger_alert()

        # Log error
        logger.error(
            f"Error tracked: {error_type}",
            extra={
                "error_type": error_type,
                "error_message": str(error),
                "context": context,
                "total_errors": self.total_errors,
                "recent_errors": len(self.errors),
            },
        )

    def _clean_old_errors(self):
        """Remove errors outside the alert window."""
        cutoff = datetime.utcnow() - self.alert_window
        self.errors = [
            (ts, err, ctx) for ts, err, ctx in self.errors if ts > cutoff
        ]

    def _should_alert(self) -> bool:
        """Check if error threshold exceeded."""
        return len(self.errors) >= self.alert_threshold

    def _trigger_alert(self):
        """Trigger alert (placeholder for actual alerting system)."""
        logger.critical(
            f"ERROR THRESHOLD EXCEEDED: {len(self.errors)} errors in "
            f"{self.alert_window.total_seconds()}s",
            extra={
                "recent_errors": len(self.errors),
                "threshold": self.alert_threshold,
                "window_seconds": self.alert_window.total_seconds(),
                "errors_by_type": self.errors_by_type,
            },
        )

    def get_statistics(self) -> dict:
        """Get error statistics."""
        return {
            "total_errors": self.total_errors,
            "recent_errors": len(self.errors),
            "errors_by_type": self.errors_by_type,
            "alert_threshold": self.alert_threshold,
        }


# Global error tracker instance
error_tracker = ErrorTracker()


# ============================================================================
# GRACEFUL DEGRADATION
# ============================================================================


def fallback_on_error(fallback_value: Any = None):
    """
    Decorator to provide fallback value on error.

    Args:
        fallback_value: Value to return on error

    Example:
        @fallback_on_error(fallback_value=[])
        def get_embeddings():
            # Function code
            pass
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger.warning(
                    f"Function {func.__name__} failed, using fallback: {e}",
                    extra={
                        "function": func.__name__,
                        "error": str(e),
                        "fallback_value": fallback_value,
                    },
                )
                error_tracker.track_error(
                    e, context={"function": func.__name__, "fallback": True}
                )
                return fallback_value

        return wrapper

    return decorator

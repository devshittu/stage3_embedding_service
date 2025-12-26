"""
Resource Lifecycle Management

Manages GPU/CPU/Memory resources for embedding models, including:
- Model loading/unloading with context managers
- GPU memory cleanup and monitoring
- Idle detection and low-resource mode
- Resource utilization tracking
"""

import gc
import time
import logging
import psutil
from typing import Optional, Callable, Any, Dict
from contextlib import contextmanager
from datetime import datetime, timedelta
import threading

logger = logging.getLogger(__name__)

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available, GPU features disabled")

try:
    import GPUtil
    GPUTIL_AVAILABLE = True
except ImportError:
    GPUTIL_AVAILABLE = False
    logger.warning("GPUtil not available, GPU monitoring disabled")


class ResourceManager:
    """
    Manages computational resources for embedding generation

    Features:
    - Model lifecycle management (load/unload)
    - GPU memory cleanup
    - Idle detection
    - Resource monitoring
    - Low-resource mode
    """

    def __init__(
        self,
        idle_timeout_seconds: int = 300,  # 5 minutes
        gpu_memory_threshold_mb: int = 14000,  # For 16GB GPU
        enable_idle_mode: bool = True
    ):
        self.idle_timeout = idle_timeout_seconds
        self.gpu_threshold_mb = gpu_memory_threshold_mb
        self.enable_idle_mode = enable_idle_mode

        self.last_activity_time = time.time()
        self.is_idle = False
        self.model_loaded = False

        # Idle monitoring thread
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_monitoring = threading.Event()

        if enable_idle_mode:
            self.start_idle_monitoring()

    def start_idle_monitoring(self):
        """Start background thread for idle detection"""
        if self._monitor_thread and self._monitor_thread.is_alive():
            return

        self._stop_monitoring.clear()
        self._monitor_thread = threading.Thread(
            target=self._idle_monitor_loop,
            daemon=True
        )
        self._monitor_thread.start()
        logger.info("Started idle resource monitoring")

    def stop_idle_monitoring(self):
        """Stop idle monitoring thread"""
        if self._monitor_thread:
            self._stop_monitoring.set()
            self._monitor_thread.join(timeout=5)
            logger.info("Stopped idle resource monitoring")

    def _idle_monitor_loop(self):
        """Background loop to detect idle state"""
        while not self._stop_monitoring.is_set():
            time_since_activity = time.time() - self.last_activity_time

            if time_since_activity > self.idle_timeout and not self.is_idle:
                logger.info(f"System idle for {time_since_activity:.0f}s, entering low-resource mode")
                self.enter_low_resource_mode()
                self.is_idle = True

            elif time_since_activity <= self.idle_timeout and self.is_idle:
                logger.info("System active again, exiting low-resource mode")
                self.is_idle = False

            time.sleep(30)  # Check every 30 seconds

    def record_activity(self):
        """Record activity to prevent idle mode"""
        self.last_activity_time = time.time()
        if self.is_idle:
            self.is_idle = False

    @contextmanager
    def model_context(self, model_loader: Callable[[], Any]):
        """
        Context manager for model lifecycle

        Usage:
            with resource_manager.model_context(lambda: load_model()) as model:
                embeddings = model.encode(texts)
            # Model automatically cleaned up here

        Args:
            model_loader: Function that loads and returns the model

        Yields:
            Loaded model instance
        """
        model = None
        try:
            self.record_activity()

            logger.debug("Loading model...")
            model = model_loader()
            self.model_loaded = True

            # Check GPU memory after loading
            if TORCH_AVAILABLE and torch.cuda.is_available():
                self.check_gpu_memory()

            yield model

        finally:
            # Cleanup
            if model is not None:
                logger.debug("Cleaning up model resources...")
                self.unload_model(model)
                self.model_loaded = False

    def unload_model(self, model: Any) -> None:
        """
        Explicitly unload model and free resources

        Args:
            model: Model instance to unload
        """
        try:
            # Delete model reference
            del model

            # Clear GPU cache if using PyTorch
            if TORCH_AVAILABLE and torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                logger.debug("Cleared GPU cache")

            # Force garbage collection
            gc.collect()

            logger.info("Model unloaded and resources freed")

        except Exception as e:
            logger.error(f"Error unloading model: {e}")

    def check_gpu_memory(self) -> Dict[str, float]:
        """
        Check GPU memory usage and cleanup if needed

        Returns:
            Dictionary with GPU memory stats (MB)
        """
        if not TORCH_AVAILABLE or not torch.cuda.is_available():
            return {}

        try:
            allocated_mb = torch.cuda.memory_allocated() / 1024 / 1024
            reserved_mb = torch.cuda.memory_reserved() / 1024 / 1024
            max_allocated_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

            stats = {
                'allocated_mb': allocated_mb,
                'reserved_mb': reserved_mb,
                'max_allocated_mb': max_allocated_mb
            }

            # Cleanup if threshold exceeded
            if allocated_mb > self.gpu_threshold_mb:
                logger.warning(
                    f"GPU memory ({allocated_mb:.0f}MB) exceeds threshold "
                    f"({self.gpu_threshold_mb}MB), clearing cache"
                )
                torch.cuda.empty_cache()
                gc.collect()

                # Check again
                new_allocated = torch.cuda.memory_allocated() / 1024 / 1024
                logger.info(f"GPU memory after cleanup: {new_allocated:.0f}MB")
                stats['allocated_mb'] = new_allocated

            return stats

        except Exception as e:
            logger.error(f"Error checking GPU memory: {e}")
            return {}

    def get_resource_stats(self) -> Dict[str, Any]:
        """
        Get comprehensive resource utilization stats

        Returns:
            Dictionary with CPU, RAM, and GPU stats
        """
        stats = {
            'timestamp': datetime.utcnow().isoformat(),
            'is_idle': self.is_idle,
            'model_loaded': self.model_loaded
        }

        # CPU and RAM
        try:
            stats['cpu_percent'] = psutil.cpu_percent(interval=0.1)
            stats['cpu_count'] = psutil.cpu_count()

            memory = psutil.virtual_memory()
            stats['ram_total_gb'] = memory.total / 1024 / 1024 / 1024
            stats['ram_used_gb'] = memory.used / 1024 / 1024 / 1024
            stats['ram_percent'] = memory.percent

        except Exception as e:
            logger.error(f"Error getting CPU/RAM stats: {e}")

        # GPU
        if TORCH_AVAILABLE and torch.cuda.is_available():
            try:
                stats['gpu_available'] = True
                stats['gpu_count'] = torch.cuda.device_count()
                stats['gpu_memory'] = self.check_gpu_memory()

                # Get GPU utilization if GPUtil available
                if GPUTIL_AVAILABLE:
                    gpus = GPUtil.getGPUs()
                    if gpus:
                        gpu = gpus[0]  # First GPU
                        stats['gpu_utilization_percent'] = gpu.load * 100
                        stats['gpu_temperature_c'] = gpu.temperature
                        stats['gpu_memory_total_mb'] = gpu.memoryTotal
                        stats['gpu_memory_used_mb'] = gpu.memoryUsed

            except Exception as e:
                logger.error(f"Error getting GPU stats: {e}")
        else:
            stats['gpu_available'] = False

        return stats

    def enter_low_resource_mode(self) -> None:
        """
        Enter low-resource mode to free up resources

        Actions:
        - Unload any loaded models
        - Clear GPU cache
        - Run garbage collection
        - Log resource savings
        """
        logger.info("Entering low-resource mode...")

        try:
            # Clear GPU cache
            if TORCH_AVAILABLE and torch.cuda.is_available():
                before_stats = self.check_gpu_memory()

                torch.cuda.empty_cache()
                torch.cuda.synchronize()

                after_stats = self.check_gpu_memory()

                freed_mb = before_stats.get('allocated_mb', 0) - after_stats.get('allocated_mb', 0)
                logger.info(f"Freed {freed_mb:.0f}MB GPU memory")

            # Force garbage collection
            collected = gc.collect()
            logger.info(f"Garbage collected {collected} objects")

            # Log final resource state
            stats = self.get_resource_stats()
            logger.info(
                f"Low-resource mode: CPU {stats.get('cpu_percent', 0):.1f}%, "
                f"RAM {stats.get('ram_percent', 0):.1f}%, "
                f"GPU util {stats.get('gpu_utilization_percent', 0):.1f}%"
            )

        except Exception as e:
            logger.error(f"Error entering low-resource mode: {e}")

    def cleanup_on_shutdown(self) -> None:
        """
        Cleanup resources on service shutdown

        Call this from shutdown hooks or signal handlers
        """
        logger.info("Running shutdown cleanup...")

        try:
            # Stop monitoring
            self.stop_idle_monitoring()

            # Enter low-resource mode to free everything
            self.enter_low_resource_mode()

            logger.info("Shutdown cleanup completed")

        except Exception as e:
            logger.error(f"Error during shutdown cleanup: {e}")

    def force_cleanup(self) -> None:
        """
        Force immediate cleanup of all resources

        Use for error recovery or manual intervention
        """
        logger.warning("Forcing immediate resource cleanup...")

        try:
            # Clear all GPU memory
            if TORCH_AVAILABLE and torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

            # Aggressive garbage collection
            gc.collect(generation=2)  # Full collection

            # Log results
            stats = self.get_resource_stats()
            logger.info(f"Forced cleanup complete: {stats}")

        except Exception as e:
            logger.error(f"Error in forced cleanup: {e}")


# Global resource manager instance
_resource_manager: Optional[ResourceManager] = None


def get_resource_manager(**kwargs) -> ResourceManager:
    """
    Get or create global resource manager instance

    Args:
        **kwargs: Arguments passed to ResourceManager constructor

    Returns:
        ResourceManager instance
    """
    global _resource_manager
    if _resource_manager is None:
        _resource_manager = ResourceManager(**kwargs)
    return _resource_manager


def cleanup_resources():
    """Cleanup global resource manager"""
    global _resource_manager
    if _resource_manager:
        _resource_manager.cleanup_on_shutdown()
        _resource_manager = None

"""
Unit tests for ResourceManager (src/utils/resource_manager.py)

Tests cover:
- Initialization and configuration
- Idle detection and monitoring
- Model lifecycle management (context manager)
- GPU/CPU/RAM resource monitoring
- Low-resource mode
- Cleanup operations
- Global instance management
"""

import pytest
import time
import gc
from unittest.mock import Mock, MagicMock, patch, call
from datetime import datetime

from src.utils.resource_manager import (
    ResourceManager,
    get_resource_manager,
    cleanup_resources,
)


@pytest.mark.unit
class TestResourceManagerInitialization:
    """Test ResourceManager initialization"""

    def test_init_default_settings(self):
        """Test initialization with default settings"""
        rm = ResourceManager(enable_idle_mode=False)

        assert rm.idle_timeout == 300  # 5 minutes default
        assert rm.gpu_threshold_mb == 14000  # For 16GB GPU
        assert rm.enable_idle_mode is False
        assert rm.is_idle is False
        assert rm.model_loaded is False

    def test_init_custom_settings(self):
        """Test initialization with custom settings"""
        rm = ResourceManager(
            idle_timeout_seconds=600,
            gpu_memory_threshold_mb=12000,
            enable_idle_mode=False
        )

        assert rm.idle_timeout == 600
        assert rm.gpu_threshold_mb == 12000
        assert rm.enable_idle_mode is False

    def test_init_with_idle_monitoring_disabled(self):
        """Test that idle monitoring doesn't start when disabled"""
        rm = ResourceManager(enable_idle_mode=False)

        assert rm._monitor_thread is None
        assert not rm._stop_monitoring.is_set()

    @patch('src.utils.resource_manager.threading.Thread')
    def test_init_with_idle_monitoring_enabled(self, mock_thread):
        """Test that idle monitoring starts when enabled"""
        rm = ResourceManager(enable_idle_mode=True)

        # Verify thread was created
        assert mock_thread.called

        # Cleanup
        rm.stop_idle_monitoring()


@pytest.mark.unit
class TestIdleMonitoring:
    """Test idle detection and monitoring"""

    def test_record_activity_updates_timestamp(self):
        """Test that recording activity updates timestamp"""
        rm = ResourceManager(enable_idle_mode=False)

        initial_time = rm.last_activity_time
        time.sleep(0.1)

        rm.record_activity()

        assert rm.last_activity_time > initial_time

    def test_record_activity_exits_idle_mode(self):
        """Test that activity exits idle mode"""
        rm = ResourceManager(enable_idle_mode=False)
        rm.is_idle = True

        rm.record_activity()

        assert rm.is_idle is False

    def test_start_stop_idle_monitoring(self):
        """Test starting and stopping idle monitoring thread"""
        rm = ResourceManager(enable_idle_mode=False)

        # Start monitoring
        rm.start_idle_monitoring()
        assert rm._monitor_thread is not None

        # Stop monitoring
        rm.stop_idle_monitoring()
        assert rm._stop_monitoring.is_set()

    def test_start_monitoring_twice_is_safe(self):
        """Test that starting monitoring twice doesn't create duplicate threads"""
        rm = ResourceManager(enable_idle_mode=False)

        rm.start_idle_monitoring()
        first_thread = rm._monitor_thread

        rm.start_idle_monitoring()
        second_thread = rm._monitor_thread

        # Should be the same thread
        assert first_thread is second_thread

        rm.stop_idle_monitoring()


@pytest.mark.unit
class TestModelLifecycle:
    """Test model lifecycle management"""

    def test_model_context_loads_and_unloads(self):
        """Test model context manager lifecycle"""
        rm = ResourceManager(enable_idle_mode=False)

        # Mock model loader
        mock_model = Mock()
        mock_loader = Mock(return_value=mock_model)

        # Use context manager
        with rm.model_context(mock_loader) as model:
            assert model is mock_model
            assert rm.model_loaded is True

        # After context, model should be unloaded
        assert rm.model_loaded is False

    def test_model_context_records_activity(self):
        """Test that model context records activity"""
        rm = ResourceManager(enable_idle_mode=False)

        initial_time = rm.last_activity_time
        time.sleep(0.1)

        mock_model = Mock()
        with rm.model_context(lambda: mock_model):
            pass

        assert rm.last_activity_time > initial_time

    @patch('src.utils.resource_manager.TORCH_AVAILABLE', True)
    @patch('src.utils.resource_manager.torch')
    def test_model_context_checks_gpu_memory(self, mock_torch):
        """Test that context checks GPU memory when available"""
        mock_torch.cuda.is_available.return_value = True

        rm = ResourceManager(enable_idle_mode=False)

        mock_model = Mock()
        with rm.model_context(lambda: mock_model):
            pass

        # GPU memory should be checked
        assert mock_torch.cuda.is_available.called

    def test_model_context_handles_exception(self):
        """Test that model is cleaned up even on exception"""
        rm = ResourceManager(enable_idle_mode=False)

        def failing_loader():
            raise ValueError("Load failed")

        with pytest.raises(ValueError):
            with rm.model_context(failing_loader):
                pass

        # Model should still be marked as not loaded
        assert rm.model_loaded is False

    @patch('src.utils.resource_manager.gc.collect')
    def test_unload_model_calls_gc(self, mock_gc_collect):
        """Test that unloading model triggers garbage collection"""
        rm = ResourceManager(enable_idle_mode=False)

        mock_model = Mock()
        rm.unload_model(mock_model)

        assert mock_gc_collect.called

    @patch('src.utils.resource_manager.TORCH_AVAILABLE', True)
    @patch('src.utils.resource_manager.torch')
    def test_unload_model_clears_gpu_cache(self, mock_torch):
        """Test that unloading clears GPU cache"""
        mock_torch.cuda.is_available.return_value = True

        rm = ResourceManager(enable_idle_mode=False)

        mock_model = Mock()
        rm.unload_model(mock_model)

        assert mock_torch.cuda.empty_cache.called
        assert mock_torch.cuda.synchronize.called


@pytest.mark.unit
class TestResourceMonitoring:
    """Test resource monitoring functionality"""

    @patch('src.utils.resource_manager.TORCH_AVAILABLE', False)
    def test_check_gpu_memory_no_gpu(self):
        """Test GPU memory check when GPU not available"""
        rm = ResourceManager(enable_idle_mode=False)

        stats = rm.check_gpu_memory()

        assert stats == {}

    @patch('src.utils.resource_manager.TORCH_AVAILABLE', True)
    @patch('src.utils.resource_manager.torch')
    def test_check_gpu_memory_with_gpu(self, mock_torch):
        """Test GPU memory check with GPU available"""
        mock_torch.cuda.is_available.return_value = True
        mock_torch.cuda.memory_allocated.return_value = 5000 * 1024 * 1024  # 5000 MB
        mock_torch.cuda.memory_reserved.return_value = 6000 * 1024 * 1024  # 6000 MB
        mock_torch.cuda.max_memory_allocated.return_value = 7000 * 1024 * 1024  # 7000 MB

        rm = ResourceManager(enable_idle_mode=False, gpu_memory_threshold_mb=14000)

        stats = rm.check_gpu_memory()

        assert 'allocated_mb' in stats
        assert 'reserved_mb' in stats
        assert 'max_allocated_mb' in stats
        assert stats['allocated_mb'] == pytest.approx(5000, rel=1)

    @patch('src.utils.resource_manager.TORCH_AVAILABLE', True)
    @patch('src.utils.resource_manager.torch')
    def test_check_gpu_memory_exceeds_threshold(self, mock_torch):
        """Test GPU cleanup when memory exceeds threshold"""
        mock_torch.cuda.is_available.return_value = True
        # First call: over threshold, second call: after cleanup
        mock_torch.cuda.memory_allocated.side_effect = [
            15000 * 1024 * 1024,  # 15000 MB (over threshold)
            10000 * 1024 * 1024   # 10000 MB (after cleanup)
        ]
        mock_torch.cuda.memory_reserved.return_value = 16000 * 1024 * 1024
        mock_torch.cuda.max_memory_allocated.return_value = 16000 * 1024 * 1024

        rm = ResourceManager(enable_idle_mode=False, gpu_memory_threshold_mb=14000)

        stats = rm.check_gpu_memory()

        # Should have called empty_cache due to threshold
        assert mock_torch.cuda.empty_cache.called
        assert stats['allocated_mb'] == pytest.approx(10000, rel=1)

    @patch('src.utils.resource_manager.psutil')
    def test_get_resource_stats_cpu_ram(self, mock_psutil):
        """Test getting CPU and RAM stats"""
        mock_psutil.cpu_percent.return_value = 45.5
        mock_psutil.cpu_count.return_value = 48

        mock_memory = Mock()
        mock_memory.total = 160 * 1024 * 1024 * 1024  # 160 GB
        mock_memory.used = 80 * 1024 * 1024 * 1024   # 80 GB
        mock_memory.percent = 50.0
        mock_psutil.virtual_memory.return_value = mock_memory

        rm = ResourceManager(enable_idle_mode=False)

        stats = rm.get_resource_stats()

        assert 'cpu_percent' in stats
        assert stats['cpu_percent'] == 45.5
        assert stats['cpu_count'] == 48
        assert stats['ram_total_gb'] == pytest.approx(160, rel=0.1)
        assert stats['ram_percent'] == 50.0

    @patch('src.utils.resource_manager.TORCH_AVAILABLE', False)
    @patch('src.utils.resource_manager.psutil')
    def test_get_resource_stats_no_gpu(self, mock_psutil):
        """Test resource stats when GPU not available"""
        mock_psutil.cpu_percent.return_value = 30.0
        mock_psutil.cpu_count.return_value = 16

        mock_memory = Mock()
        mock_memory.total = 64 * 1024 * 1024 * 1024
        mock_memory.used = 32 * 1024 * 1024 * 1024
        mock_memory.percent = 50.0
        mock_psutil.virtual_memory.return_value = mock_memory

        rm = ResourceManager(enable_idle_mode=False)

        stats = rm.get_resource_stats()

        assert stats['gpu_available'] is False
        assert 'timestamp' in stats
        assert 'is_idle' in stats
        assert 'model_loaded' in stats

    def test_get_resource_stats_includes_timestamps(self):
        """Test that resource stats include timestamp"""
        rm = ResourceManager(enable_idle_mode=False)

        stats = rm.get_resource_stats()

        assert 'timestamp' in stats
        # Verify ISO format
        datetime.fromisoformat(stats['timestamp'].replace('Z', '+00:00'))


@pytest.mark.unit
class TestLowResourceMode:
    """Test low-resource mode functionality"""

    @patch('src.utils.resource_manager.gc.collect')
    def test_enter_low_resource_mode_runs_gc(self, mock_gc_collect):
        """Test that low-resource mode runs garbage collection"""
        mock_gc_collect.return_value = 42  # Number of collected objects

        rm = ResourceManager(enable_idle_mode=False)
        rm.enter_low_resource_mode()

        assert mock_gc_collect.called

    @patch('src.utils.resource_manager.TORCH_AVAILABLE', True)
    @patch('src.utils.resource_manager.torch')
    @patch('src.utils.resource_manager.gc.collect')
    def test_enter_low_resource_mode_clears_gpu(self, mock_gc, mock_torch):
        """Test that low-resource mode clears GPU cache"""
        mock_torch.cuda.is_available.return_value = True
        mock_torch.cuda.memory_allocated.side_effect = [
            10000 * 1024 * 1024,  # Before cleanup
            5000 * 1024 * 1024    # After cleanup
        ]
        mock_torch.cuda.memory_reserved.return_value = 11000 * 1024 * 1024
        mock_torch.cuda.max_memory_allocated.return_value = 11000 * 1024 * 1024
        mock_gc.return_value = 100

        rm = ResourceManager(enable_idle_mode=False)
        rm.enter_low_resource_mode()

        assert mock_torch.cuda.empty_cache.called
        assert mock_torch.cuda.synchronize.called


@pytest.mark.unit
class TestCleanup:
    """Test cleanup operations"""

    def test_cleanup_on_shutdown_stops_monitoring(self):
        """Test that shutdown cleanup stops monitoring"""
        rm = ResourceManager(enable_idle_mode=False)
        rm.start_idle_monitoring()

        rm.cleanup_on_shutdown()

        assert rm._stop_monitoring.is_set()

    @patch('src.utils.resource_manager.gc.collect')
    def test_cleanup_on_shutdown_runs_cleanup(self, mock_gc):
        """Test that shutdown runs low-resource mode"""
        mock_gc.return_value = 50

        rm = ResourceManager(enable_idle_mode=False)
        rm.cleanup_on_shutdown()

        assert mock_gc.called

    @patch('src.utils.resource_manager.gc.collect')
    def test_force_cleanup_runs_aggressive_gc(self, mock_gc):
        """Test that force cleanup runs aggressive GC"""
        mock_gc.return_value = 100

        rm = ResourceManager(enable_idle_mode=False)
        rm.force_cleanup()

        # Should call gc.collect with generation=2
        mock_gc.assert_called_with(generation=2)

    @patch('src.utils.resource_manager.TORCH_AVAILABLE', True)
    @patch('src.utils.resource_manager.torch')
    @patch('src.utils.resource_manager.gc.collect')
    def test_force_cleanup_clears_gpu(self, mock_gc, mock_torch):
        """Test that force cleanup clears GPU cache"""
        mock_torch.cuda.is_available.return_value = True
        mock_gc.return_value = 200

        rm = ResourceManager(enable_idle_mode=False)
        rm.force_cleanup()

        assert mock_torch.cuda.empty_cache.called
        assert mock_torch.cuda.synchronize.called


@pytest.mark.unit
class TestGlobalInstance:
    """Test global resource manager instance"""

    def test_get_resource_manager_creates_instance(self):
        """Test that get_resource_manager creates instance"""
        # Clean up any existing instance
        cleanup_resources()

        rm = get_resource_manager(enable_idle_mode=False)

        assert rm is not None
        assert isinstance(rm, ResourceManager)

    def test_get_resource_manager_returns_singleton(self):
        """Test that get_resource_manager returns same instance"""
        cleanup_resources()

        rm1 = get_resource_manager(enable_idle_mode=False)
        rm2 = get_resource_manager(enable_idle_mode=False)

        assert rm1 is rm2

    def test_cleanup_resources_resets_global(self):
        """Test that cleanup_resources resets global instance"""
        rm1 = get_resource_manager(enable_idle_mode=False)
        cleanup_resources()

        rm2 = get_resource_manager(enable_idle_mode=False)

        # Should be different instance after cleanup
        assert rm1 is not rm2


@pytest.mark.unit
class TestErrorHandling:
    """Test error handling in ResourceManager"""

    def test_check_gpu_memory_handles_exception(self):
        """Test that GPU memory check handles exceptions gracefully"""
        with patch('src.utils.resource_manager.TORCH_AVAILABLE', True):
            with patch('src.utils.resource_manager.torch') as mock_torch:
                mock_torch.cuda.is_available.return_value = True
                mock_torch.cuda.memory_allocated.side_effect = RuntimeError("CUDA error")

                rm = ResourceManager(enable_idle_mode=False)
                stats = rm.check_gpu_memory()

                # Should return empty dict on error
                assert stats == {}

    def test_get_resource_stats_handles_psutil_error(self):
        """Test that resource stats handles psutil errors"""
        with patch('src.utils.resource_manager.psutil') as mock_psutil:
            mock_psutil.cpu_percent.side_effect = Exception("psutil error")

            rm = ResourceManager(enable_idle_mode=False)
            stats = rm.get_resource_stats()

            # Should still return stats dict with timestamp
            assert 'timestamp' in stats
            assert 'is_idle' in stats

    def test_enter_low_resource_mode_handles_exception(self):
        """Test that low-resource mode handles exceptions"""
        with patch('src.utils.resource_manager.gc.collect', side_effect=Exception("GC error")):
            rm = ResourceManager(enable_idle_mode=False)

            # Should not raise exception
            rm.enter_low_resource_mode()

    def test_cleanup_on_shutdown_handles_exception(self):
        """Test that shutdown cleanup handles exceptions gracefully"""
        rm = ResourceManager(enable_idle_mode=False)

        with patch.object(rm, 'enter_low_resource_mode', side_effect=Exception("Cleanup error")):
            # Should not raise exception
            rm.cleanup_on_shutdown()

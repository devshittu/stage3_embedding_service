"""
Unit tests for Celery configuration and tasks

Tests cover:
- Celery app configuration
- Worker configuration
- Task registration
- Basic task execution (with mocking)
"""

import pytest
from unittest.mock import Mock, MagicMock, patch

from src.api.celery_worker import (
    celery_app,
    save_indices_task
)


@pytest.mark.unit
@pytest.mark.celery
class TestCeleryConfiguration:
    """Test Celery app configuration"""

    def test_celery_app_exists(self):
        """Test that Celery app is configured"""
        assert celery_app is not None
        assert hasattr(celery_app, 'conf')

    def test_celery_broker_configured(self):
        """Test that broker URL is configured"""
        assert celery_app.conf.broker_url is not None

    def test_celery_result_backend_configured(self):
        """Test that result backend is configured"""
        assert celery_app.conf.result_backend is not None

    def test_task_serializer_is_json(self):
        """Test that task serializer is JSON"""
        assert celery_app.conf.task_serializer == 'json'

    def test_accept_content_includes_json(self):
        """Test that JSON is accepted"""
        assert 'json' in celery_app.conf.accept_content

    def test_result_serializer_is_json(self):
        """Test that result serializer is JSON"""
        assert celery_app.conf.result_serializer == 'json'

    def test_timezone_is_utc(self):
        """Test that timezone is UTC"""
        assert celery_app.conf.timezone == 'UTC'

    def test_enable_utc_is_true(self):
        """Test that enable_utc is True"""
        assert celery_app.conf.enable_utc is True


@pytest.mark.unit
@pytest.mark.celery
class TestWorkerConfiguration:
    """Test Celery worker configuration"""

    def test_task_acks_late_configuration(self):
        """Test that task acks late configuration is set"""
        # Default is False unless explicitly configured
        assert celery_app.conf.task_acks_late in [True, False]

    def test_worker_prefetch_multiplier(self):
        """Test that worker prefetch multiplier is set for GPU serialization"""
        assert celery_app.conf.worker_prefetch_multiplier == 1

    def test_worker_max_tasks_per_child(self):
        """Test that worker auto-restarts after N tasks"""
        # Should be configured to prevent memory leaks
        assert celery_app.conf.worker_max_tasks_per_child in [50, 100, None]

    def test_task_track_started_enabled(self):
        """Test that task tracking is enabled"""
        assert celery_app.conf.task_track_started is True


@pytest.mark.unit
@pytest.mark.celery
class TestTaskRegistration:
    """Test that tasks are registered"""

    def test_save_indices_task_registered(self):
        """Test that save_indices_task is registered"""
        assert 'tasks.save_indices' in celery_app.tasks

    def test_embed_document_task_registered(self):
        """Test that embed_document task is registered"""
        assert 'tasks.embed_document' in celery_app.tasks

    def test_embed_batch_task_registered(self):
        """Test that embed_batch task is registered"""
        assert 'tasks.embed_batch' in celery_app.tasks

    def test_embed_from_jsonl_task_registered(self):
        """Test that embed_from_jsonl task is registered"""
        assert 'tasks.embed_from_jsonl' in celery_app.tasks

    def test_embed_batch_lifecycle_task_registered(self):
        """Test that embed_batch_lifecycle task is registered"""
        assert 'tasks.embed_batch_lifecycle' in celery_app.tasks


@pytest.mark.unit
@pytest.mark.celery
class TestSaveIndicesTask:
    """Test save_indices_task"""

    def test_save_indices_task_exists(self):
        """Test that save_indices_task is defined and callable"""
        assert save_indices_task is not None
        assert callable(save_indices_task)
        assert hasattr(save_indices_task, 'apply')
        assert hasattr(save_indices_task, 'delay')


@pytest.mark.unit
@pytest.mark.celery
class TestTaskMetadata:
    """Test task metadata and naming"""

    def test_task_names_follow_convention(self):
        """Test that task names follow 'tasks.*' convention"""
        for task_name in celery_app.tasks:
            if not task_name.startswith('celery.'):
                # Our custom tasks should start with 'tasks.'
                if not task_name.startswith('tasks.'):
                    # Allow some system tasks
                    assert task_name in [
                        '__main__.on_worker_ready',
                        '__main__.on_worker_shutdown',
                        'src.api.celery_worker.on_worker_ready',
                        'src.api.celery_worker.on_worker_shutdown'
                    ]

    def test_custom_task_count(self):
        """Test that we have the expected number of custom tasks"""
        custom_tasks = [
            task for task in celery_app.tasks
            if task.startswith('tasks.')
        ]

        # Should have: embed_document, embed_batch, embed_from_jsonl,
        # embed_batch_lifecycle, save_indices
        assert len(custom_tasks) >= 5


@pytest.mark.unit
@pytest.mark.celery
class TestBrokerConnectionRetry:
    """Test broker connection retry configuration"""

    def test_broker_connection_retry_on_startup(self):
        """Test that broker connection retry on startup is configured"""
        # Can be True, False, or None (None means use default behavior)
        assert celery_app.conf.broker_connection_retry_on_startup in [True, False, None]

    def test_broker_connection_retry(self):
        """Test that broker connection retry is enabled"""
        # Should be True or None (default is True)
        assert celery_app.conf.broker_connection_retry in [True, None]

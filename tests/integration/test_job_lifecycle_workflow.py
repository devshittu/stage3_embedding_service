"""
Integration tests for job lifecycle workflows

Tests cover:
- Complete pause/resume/cancel workflows
- Checkpoint recovery after interruption
- Multi-document batch processing with lifecycle events
- Job state persistence across operations
- Progress tracking through lifecycle
"""

import pytest
import time
from datetime import datetime

from src.utils.job_manager import JobManager, JobStatus
from src.core.embedding_generator import EmbeddingGenerator
from src.schemas.data_models import ProcessedDocument


@pytest.mark.integration
@pytest.mark.lifecycle
class TestPauseResumeWorkflow:
    """Integration tests for pause/resume workflow"""

    @pytest.fixture
    def job_manager(self, mock_redis):
        """Create JobManager with mock Redis"""
        return JobManager(mock_redis, key_prefix="integration_test")

    @pytest.fixture
    def embedding_generator(self):
        """Create EmbeddingGenerator for testing"""
        return EmbeddingGenerator(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
            batch_size=4
        )

    def test_pause_resume_preserves_progress(self, job_manager):
        """Test that pause/resume preserves processing progress"""
        # Create job
        job_id = "pause_resume_test"
        total_docs = 100

        metadata = job_manager.create_job(
            job_id=job_id,
            total_documents=total_docs,
            embedding_types=["document", "event"]
        )

        # Start job
        job_manager.start_job(job_id, "task_123")

        # Process some documents
        for i in range(30):
            job_manager.mark_document_processed(job_id, f"doc_{i}", success=True)

        # Verify progress
        job = job_manager.get_job(job_id)
        assert job.processed_documents == 30
        assert job.status == JobStatus.RUNNING

        # Pause job
        success = job_manager.pause_job(job_id)
        assert success is True

        job = job_manager.get_job(job_id)
        assert job.status == JobStatus.PAUSED
        assert job.processed_documents == 30  # Progress preserved
        assert job.paused_at is not None

        # Resume job
        success = job_manager.resume_job(job_id)
        assert success is True

        job = job_manager.get_job(job_id)
        assert job.status == JobStatus.QUEUED
        assert job.processed_documents == 30  # Progress still preserved

        # Simulate restart
        job_manager.start_job(job_id, "task_456")

        # Continue processing
        for i in range(30, 50):
            job_manager.mark_document_processed(job_id, f"doc_{i}", success=True)

        job = job_manager.get_job(job_id)
        assert job.processed_documents == 50
        assert job.status == JobStatus.RUNNING

    def test_checkpoint_recovery_workflow(self, job_manager):
        """Test checkpoint save/load for recovery"""
        job_id = "checkpoint_recovery_test"

        # Create and start job
        job_manager.create_job(
            job_id=job_id,
            total_documents=200,
            embedding_types=["document"]
        )
        job_manager.start_job(job_id, "task_789")

        # Process documents and save checkpoints periodically
        for batch_num in range(5):
            # Process 10 documents
            for i in range(batch_num * 10, (batch_num + 1) * 10):
                job_manager.mark_document_processed(job_id, f"doc_{i}", success=True)

            # Save checkpoint after each batch
            checkpoint = {
                "batch_number": batch_num + 1,
                "last_processed_index": (batch_num + 1) * 10,
                "timestamp": datetime.utcnow().isoformat()
            }
            job_manager.save_checkpoint(job_id, checkpoint)

        # Simulate crash - pause job
        job_manager.pause_job(job_id)

        # Recovery: Load checkpoint
        checkpoint = job_manager.load_checkpoint(job_id)
        assert checkpoint is not None
        assert checkpoint["batch_number"] == 5
        assert checkpoint["last_processed_index"] == 50

        # Resume from checkpoint
        job_manager.resume_job(job_id)
        job_manager.start_job(job_id, "task_recovery")

        # Continue processing from where we left off
        for i in range(50, 70):
            job_manager.mark_document_processed(job_id, f"doc_{i}", success=True)

        job = job_manager.get_job(job_id)
        assert job.processed_documents == 70

    def test_cancel_workflow_with_cleanup(self, job_manager, mock_redis):
        """Test cancel workflow with resource cleanup"""
        job_id = "cancel_test"
        document_ids = [f"doc_{i}" for i in range(50)]

        # Create job with document IDs
        job_manager.create_job(
            job_id=job_id,
            total_documents=len(document_ids),
            embedding_types=["document", "event"],
            document_ids=document_ids
        )

        # Start and process some documents
        job_manager.start_job(job_id, "task_cancel")
        for i in range(20):
            job_manager.mark_document_processed(job_id, f"doc_{i}", success=True)

        # Save checkpoint
        checkpoint = {"last_index": 20}
        job_manager.save_checkpoint(job_id, checkpoint)

        # Cancel with cleanup
        success = job_manager.cancel_job(job_id, cleanup=True)
        assert success is True

        # Job should be deleted after cleanup
        job = job_manager.get_job(job_id)
        assert job is None  # Metadata deleted during cleanup

        # Verify cleanup was called
        assert mock_redis.delete.called

    def test_multiple_pause_resume_cycles(self, job_manager):
        """Test multiple pause/resume cycles"""
        job_id = "multi_cycle_test"

        job_manager.create_job(
            job_id=job_id,
            total_documents=100,
            embedding_types=["document"]
        )

        # Cycle 1: Process, pause, resume
        job_manager.start_job(job_id, "task_1")
        for i in range(10):
            job_manager.mark_document_processed(job_id, f"doc_{i}", success=True)
        job_manager.pause_job(job_id)
        job_manager.resume_job(job_id)

        # Cycle 2: Process, pause, resume
        job_manager.start_job(job_id, "task_2")
        for i in range(10, 20):
            job_manager.mark_document_processed(job_id, f"doc_{i}", success=True)
        job_manager.pause_job(job_id)
        job_manager.resume_job(job_id)

        # Cycle 3: Process, complete
        job_manager.start_job(job_id, "task_3")
        for i in range(20, 30):
            job_manager.mark_document_processed(job_id, f"doc_{i}", success=True)

        job = job_manager.get_job(job_id)
        assert job.processed_documents == 30
        assert job.status == JobStatus.RUNNING


@pytest.mark.integration
class TestBatchProcessingWithLifecycle:
    """Integration tests for batch processing with lifecycle management"""

    @pytest.fixture
    def job_manager(self, mock_redis):
        return JobManager(mock_redis, key_prefix="batch_test")

    @pytest.fixture
    def embedding_generator(self):
        return EmbeddingGenerator(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
            batch_size=4
        )

    def test_batch_processing_with_progress_tracking(
        self,
        job_manager,
        embedding_generator,
        sample_processed_documents
    ):
        """Test batch processing with job progress tracking"""
        job_id = "batch_progress_test"
        documents = sample_processed_documents  # 5 documents

        # Create job
        doc_ids = [doc.document_id for doc in documents]
        job_manager.create_job(
            job_id=job_id,
            total_documents=len(documents),
            embedding_types=["document"],
            document_ids=doc_ids
        )

        # Start job
        job_manager.start_job(job_id, "task_batch")

        # Process each document
        for doc in documents:
            try:
                # Generate embeddings
                embedded_doc = embedding_generator.generate_all_embeddings(doc)

                # Mark as processed
                job_manager.mark_document_processed(
                    job_id,
                    doc.document_id,
                    success=True
                )
            except Exception:
                # Mark as failed
                job_manager.mark_document_processed(
                    job_id,
                    doc.document_id,
                    success=False
                )

        # Complete job
        job_manager.complete_job(job_id, success=True)

        # Verify final state
        job = job_manager.get_job(job_id)
        assert job.status == JobStatus.COMPLETED
        assert job.processed_documents == len(documents)
        assert job.failed_documents == 0

    def test_batch_processing_with_failures(
        self,
        job_manager,
        sample_processed_documents
    ):
        """Test batch processing with some failures"""
        job_id = "batch_failure_test"
        documents = sample_processed_documents

        job_manager.create_job(
            job_id=job_id,
            total_documents=len(documents),
            embedding_types=["document"]
        )

        job_manager.start_job(job_id, "task_failures")

        # Simulate processing with some failures
        for i, doc in enumerate(documents):
            success = i % 2 == 0  # Fail every other document
            job_manager.mark_document_processed(
                job_id,
                doc.document_id,
                success=success
            )

        # Complete with error
        job_manager.complete_job(
            job_id,
            success=False,
            error="Some documents failed processing"
        )

        job = job_manager.get_job(job_id)
        assert job.status == JobStatus.FAILED
        assert job.processed_documents == 3  # 3 succeeded
        assert job.failed_documents == 2  # 2 failed
        assert job.error_message is not None


@pytest.mark.integration
class TestConcurrentJobs:
    """Integration tests for managing multiple concurrent jobs"""

    @pytest.fixture
    def job_manager(self, mock_redis):
        return JobManager(mock_redis, key_prefix="concurrent_test")

    def test_multiple_jobs_in_queue(self, job_manager):
        """Test managing multiple jobs in queue"""
        # Create multiple jobs
        job_ids = []
        for i in range(5):
            job_id = f"concurrent_job_{i}"
            job_manager.create_job(
                job_id=job_id,
                total_documents=10,
                embedding_types=["document"]
            )
            job_ids.append(job_id)

        # Verify queue length
        queue_length = job_manager.get_queue_length()
        assert queue_length == 5

        # Process jobs in order (FIFO)
        processed_order = []
        while job_manager.get_queue_length() > 0:
            next_job_id = job_manager.get_next_queued_job()
            if next_job_id:
                processed_order.append(next_job_id)
                job_manager.start_job(next_job_id, f"task_{next_job_id}")
                job_manager.complete_job(next_job_id, success=True)

        # Verify FIFO order
        assert processed_order == job_ids

    def test_pause_one_job_while_others_continue(self, job_manager):
        """Test pausing one job doesn't affect others"""
        # Create three jobs
        job1 = job_manager.create_job("job_1", 10, ["document"])
        job2 = job_manager.create_job("job_2", 10, ["document"])
        job3 = job_manager.create_job("job_3", 10, ["document"])

        # Start all three
        job_manager.start_job("job_1", "task_1")
        job_manager.start_job("job_2", "task_2")
        job_manager.start_job("job_3", "task_3")

        # Verify all active
        active_jobs = job_manager.get_active_jobs()
        assert len(active_jobs) == 3

        # Pause job_2
        job_manager.pause_job("job_2")

        # Verify only 2 active now
        active_jobs = job_manager.get_active_jobs()
        assert len(active_jobs) == 2
        assert "job_1" in active_jobs
        assert "job_3" in active_jobs
        assert "job_2" not in active_jobs

        # Complete job_1 and job_3
        job_manager.complete_job("job_1", success=True)
        job_manager.complete_job("job_3", success=True)

        # Verify statuses
        assert job_manager.get_job("job_1").status == JobStatus.COMPLETED
        assert job_manager.get_job("job_2").status == JobStatus.PAUSED
        assert job_manager.get_job("job_3").status == JobStatus.COMPLETED


@pytest.mark.integration
@pytest.mark.slow
class TestCheckpointRecovery:
    """Integration tests for checkpoint-based recovery"""

    @pytest.fixture
    def job_manager(self, mock_redis):
        return JobManager(mock_redis, key_prefix="recovery_test")

    def test_recover_from_checkpoint_after_simulated_crash(self, job_manager):
        """Test full recovery workflow after simulated crash"""
        job_id = "crash_recovery_test"
        total_docs = 100

        # Phase 1: Initial processing
        job_manager.create_job(
            job_id=job_id,
            total_documents=total_docs,
            embedding_types=["document"]
        )
        job_manager.start_job(job_id, "task_initial")

        # Process documents with periodic checkpoints
        checkpoint_interval = 10
        for i in range(43):  # Process 43 documents before "crash"
            job_manager.mark_document_processed(job_id, f"doc_{i}", success=True)

            # Save checkpoint every 10 documents
            if (i + 1) % checkpoint_interval == 0:
                checkpoint = {
                    "last_index": i,
                    "processed_count": i + 1,
                    "timestamp": datetime.utcnow().isoformat()
                }
                job_manager.save_checkpoint(job_id, checkpoint)

        # Simulated crash - pause job
        job_manager.pause_job(job_id)

        # Phase 2: Recovery
        # Load last checkpoint
        checkpoint = job_manager.load_checkpoint(job_id)
        assert checkpoint is not None
        last_checkpoint_index = checkpoint["last_index"]

        # Resume job
        job_manager.resume_job(job_id)
        job_manager.start_job(job_id, "task_recovery")

        # Continue from last checkpoint (may reprocess some documents)
        for i in range(last_checkpoint_index + 1, total_docs):
            job_manager.mark_document_processed(job_id, f"doc_{i}", success=True)

        # Complete job
        job_manager.complete_job(job_id, success=True)

        # Verify final state
        job = job_manager.get_job(job_id)
        assert job.status == JobStatus.COMPLETED
        # Some documents may be counted twice due to recovery
        assert job.processed_documents >= total_docs - last_checkpoint_index

    def test_checkpoint_interval_strategy(self, job_manager):
        """Test different checkpoint interval strategies"""
        job_id = "checkpoint_strategy_test"

        job_manager.create_job(
            job_id=job_id,
            total_documents=50,
            embedding_types=["document"]
        )
        job_manager.start_job(job_id, "task_strategy")

        # Strategy: Checkpoint every 5 documents
        checkpoints_saved = []
        for i in range(25):
            job_manager.mark_document_processed(job_id, f"doc_{i}", success=True)

            if (i + 1) % 5 == 0:
                checkpoint = {"index": i, "count": i + 1}
                job_manager.save_checkpoint(job_id, checkpoint)
                checkpoints_saved.append(i)

        # Verify checkpoints were saved at expected intervals
        assert checkpoints_saved == [4, 9, 14, 19, 24]

        # Load last checkpoint
        checkpoint = job_manager.load_checkpoint(job_id)
        assert checkpoint["index"] == 24
        assert checkpoint["count"] == 25

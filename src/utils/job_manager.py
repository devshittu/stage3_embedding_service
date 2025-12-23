"""
Job Lifecycle Management

Provides comprehensive job state management, queuing, and lifecycle control
for batch embedding operations. Uses Redis for distributed state tracking
and supports pause/resume/cancel operations.
"""

import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from enum import Enum
import redis
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


class JobStatus(str, Enum):
    """Job lifecycle states"""
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


@dataclass
class JobMetadata:
    """Job metadata stored in Redis"""
    job_id: str
    status: JobStatus
    total_documents: int
    processed_documents: int
    failed_documents: int
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    paused_at: Optional[str] = None
    celery_task_id: Optional[str] = None
    embedding_types: List[str] = None
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        data = asdict(self)
        data['status'] = self.status.value if isinstance(self.status, JobStatus) else self.status
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'JobMetadata':
        """Create from dictionary"""
        data = data.copy()
        if 'status' in data:
            data['status'] = JobStatus(data['status'])
        return cls(**data)


class JobManager:
    """
    Manages job lifecycle in Redis

    Redis Keys Structure:
    - job:{job_id}:metadata - Job metadata JSON
    - job:{job_id}:documents - Set of document IDs in job
    - job:{job_id}:processed - Set of processed document IDs
    - job:{job_id}:failed - Set of failed document IDs
    - job:{job_id}:checkpoint - Last checkpoint data
    - job_queue - Ordered list of queued job IDs
    - active_jobs - Set of currently running job IDs
    """

    def __init__(self, redis_client: redis.Redis, key_prefix: str = "embedding_job"):
        self.redis = redis_client
        self.prefix = key_prefix
        self.job_queue_key = f"{self.prefix}:queue"
        self.active_jobs_key = f"{self.prefix}:active"

    def create_job(
        self,
        job_id: str,
        total_documents: int,
        embedding_types: List[str],
        document_ids: Optional[List[str]] = None
    ) -> JobMetadata:
        """
        Create a new job and add to queue

        Args:
            job_id: Unique job identifier
            total_documents: Total number of documents to process
            embedding_types: Types of embeddings to generate
            document_ids: Optional list of document IDs

        Returns:
            JobMetadata for the created job
        """
        metadata = JobMetadata(
            job_id=job_id,
            status=JobStatus.QUEUED,
            total_documents=total_documents,
            processed_documents=0,
            failed_documents=0,
            created_at=datetime.utcnow().isoformat(),
            embedding_types=embedding_types or []
        )

        # Store metadata
        self._save_metadata(job_id, metadata)

        # Store document IDs if provided
        if document_ids:
            doc_key = self._key(job_id, "documents")
            self.redis.sadd(doc_key, *document_ids)
            self.redis.expire(doc_key, 86400 * 7)  # 7 days TTL

        # Add to queue
        self.redis.rpush(self.job_queue_key, job_id)

        logger.info(f"Created job {job_id} with {total_documents} documents")
        return metadata

    def start_job(self, job_id: str, celery_task_id: str) -> bool:
        """
        Mark job as running

        Args:
            job_id: Job identifier
            celery_task_id: Celery task ID for this job

        Returns:
            True if successfully started, False otherwise
        """
        metadata = self.get_job(job_id)
        if not metadata:
            logger.error(f"Job {job_id} not found")
            return False

        if metadata.status not in [JobStatus.QUEUED, JobStatus.PAUSED]:
            logger.warning(f"Cannot start job {job_id} in state {metadata.status}")
            return False

        metadata.status = JobStatus.RUNNING
        metadata.started_at = datetime.utcnow().isoformat()
        metadata.celery_task_id = celery_task_id

        self._save_metadata(job_id, metadata)

        # Add to active jobs
        self.redis.sadd(self.active_jobs_key, job_id)

        # Remove from queue if present
        self.redis.lrem(self.job_queue_key, 0, job_id)

        logger.info(f"Started job {job_id} with task {celery_task_id}")
        return True

    def pause_job(self, job_id: str) -> bool:
        """
        Pause a running job

        Args:
            job_id: Job identifier

        Returns:
            True if successfully paused, False otherwise
        """
        metadata = self.get_job(job_id)
        if not metadata or metadata.status != JobStatus.RUNNING:
            logger.warning(f"Cannot pause job {job_id} in state {metadata.status if metadata else 'not found'}")
            return False

        metadata.status = JobStatus.PAUSED
        metadata.paused_at = datetime.utcnow().isoformat()

        self._save_metadata(job_id, metadata)

        # Remove from active jobs
        self.redis.srem(self.active_jobs_key, job_id)

        logger.info(f"Paused job {job_id}")
        return True

    def resume_job(self, job_id: str) -> bool:
        """
        Resume a paused job

        Args:
            job_id: Job identifier

        Returns:
            True if successfully resumed, False otherwise
        """
        metadata = self.get_job(job_id)
        if not metadata or metadata.status != JobStatus.PAUSED:
            logger.warning(f"Cannot resume job {job_id} in state {metadata.status if metadata else 'not found'}")
            return False

        # Add back to queue for processing
        self.redis.rpush(self.job_queue_key, job_id)
        metadata.status = JobStatus.QUEUED

        self._save_metadata(job_id, metadata)

        logger.info(f"Resumed job {job_id}, added to queue")
        return True

    def cancel_job(self, job_id: str, cleanup: bool = True) -> bool:
        """
        Cancel a job and optionally cleanup resources

        Args:
            job_id: Job identifier
            cleanup: Whether to cleanup all job data

        Returns:
            True if successfully canceled, False otherwise
        """
        metadata = self.get_job(job_id)
        if not metadata:
            logger.warning(f"Job {job_id} not found")
            return False

        metadata.status = JobStatus.CANCELED
        metadata.completed_at = datetime.utcnow().isoformat()

        self._save_metadata(job_id, metadata)

        # Remove from queue and active jobs
        self.redis.lrem(self.job_queue_key, 0, job_id)
        self.redis.srem(self.active_jobs_key, job_id)

        if cleanup:
            self._cleanup_job_data(job_id)

        logger.info(f"Canceled job {job_id}")
        return True

    def complete_job(self, job_id: str, success: bool = True, error: Optional[str] = None) -> bool:
        """
        Mark job as completed

        Args:
            job_id: Job identifier
            success: Whether job completed successfully
            error: Optional error message if failed

        Returns:
            True if successfully marked complete, False otherwise
        """
        metadata = self.get_job(job_id)
        if not metadata:
            return False

        metadata.status = JobStatus.COMPLETED if success else JobStatus.FAILED
        metadata.completed_at = datetime.utcnow().isoformat()
        if error:
            metadata.error_message = error

        self._save_metadata(job_id, metadata)

        # Remove from active jobs
        self.redis.srem(self.active_jobs_key, job_id)

        logger.info(f"Completed job {job_id} with status {metadata.status}")
        return True

    def mark_document_processed(self, job_id: str, document_id: str, success: bool = True) -> None:
        """
        Mark a document as processed

        Args:
            job_id: Job identifier
            document_id: Document identifier
            success: Whether processing succeeded
        """
        metadata = self.get_job(job_id)
        if not metadata:
            return

        if success:
            processed_key = self._key(job_id, "processed")
            self.redis.sadd(processed_key, document_id)
            self.redis.expire(processed_key, 86400 * 7)
            metadata.processed_documents += 1
        else:
            failed_key = self._key(job_id, "failed")
            self.redis.sadd(failed_key, document_id)
            self.redis.expire(failed_key, 86400 * 7)
            metadata.failed_documents += 1

        self._save_metadata(job_id, metadata)

    def get_processed_documents(self, job_id: str) -> set:
        """Get set of processed document IDs"""
        processed_key = self._key(job_id, "processed")
        return self.redis.smembers(processed_key)

    def save_checkpoint(self, job_id: str, checkpoint_data: Dict[str, Any]) -> None:
        """
        Save checkpoint data for resumability

        Args:
            job_id: Job identifier
            checkpoint_data: Checkpoint state to save
        """
        checkpoint_key = self._key(job_id, "checkpoint")
        self.redis.setex(
            checkpoint_key,
            86400 * 7,  # 7 days TTL
            json.dumps(checkpoint_data)
        )

    def load_checkpoint(self, job_id: str) -> Optional[Dict[str, Any]]:
        """
        Load checkpoint data

        Args:
            job_id: Job identifier

        Returns:
            Checkpoint data or None if not found
        """
        checkpoint_key = self._key(job_id, "checkpoint")
        data = self.redis.get(checkpoint_key)
        if data:
            return json.loads(data)
        return None

    def get_job(self, job_id: str) -> Optional[JobMetadata]:
        """
        Get job metadata

        Args:
            job_id: Job identifier

        Returns:
            JobMetadata or None if not found
        """
        metadata_key = self._key(job_id, "metadata")
        data = self.redis.get(metadata_key)
        if data:
            return JobMetadata.from_dict(json.loads(data))
        return None

    def list_jobs(
        self,
        status: Optional[JobStatus] = None,
        limit: int = 100
    ) -> List[JobMetadata]:
        """
        List jobs with optional status filter

        Args:
            status: Optional status filter
            limit: Maximum number of jobs to return

        Returns:
            List of JobMetadata
        """
        # Get all job keys
        pattern = f"{self.prefix}:*:metadata"
        keys = self.redis.keys(pattern)

        jobs = []
        for key in keys[:limit]:
            data = self.redis.get(key)
            if data:
                job = JobMetadata.from_dict(json.loads(data))
                if status is None or job.status == status:
                    jobs.append(job)

        # Sort by created_at descending
        jobs.sort(key=lambda x: x.created_at, reverse=True)
        return jobs[:limit]

    def get_next_queued_job(self) -> Optional[str]:
        """
        Get next job ID from queue (FIFO)

        Returns:
            Job ID or None if queue is empty
        """
        job_id = self.redis.lpop(self.job_queue_key)
        if job_id:
            return job_id.decode('utf-8') if isinstance(job_id, bytes) else job_id
        return None

    def get_queue_length(self) -> int:
        """Get number of jobs in queue"""
        return self.redis.llen(self.job_queue_key)

    def get_active_jobs(self) -> List[str]:
        """Get list of active job IDs"""
        return [
            job_id.decode('utf-8') if isinstance(job_id, bytes) else job_id
            for job_id in self.redis.smembers(self.active_jobs_key)
        ]

    def _save_metadata(self, job_id: str, metadata: JobMetadata) -> None:
        """Save job metadata to Redis"""
        metadata_key = self._key(job_id, "metadata")
        self.redis.setex(
            metadata_key,
            86400 * 7,  # 7 days TTL
            json.dumps(metadata.to_dict())
        )

    def _cleanup_job_data(self, job_id: str) -> None:
        """Delete all Redis keys associated with a job"""
        keys_to_delete = [
            self._key(job_id, "metadata"),
            self._key(job_id, "documents"),
            self._key(job_id, "processed"),
            self._key(job_id, "failed"),
            self._key(job_id, "checkpoint")
        ]
        self.redis.delete(*keys_to_delete)
        logger.info(f"Cleaned up data for job {job_id}")

    def _key(self, job_id: str, suffix: str) -> str:
        """Generate Redis key for job data"""
        return f"{self.prefix}:{job_id}:{suffix}"

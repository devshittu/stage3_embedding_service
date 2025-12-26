"""
Celery Worker for Batch Embedding Generation.

Handles distributed processing of large batches of documents for embedding generation.
Optimized for parallel processing with GPU support.

Enhanced Features:
- Job lifecycle management (pause/resume/cancel)
- Progressive persistence with checkpointing
- Resource cleanup hooks
- Interruptible processing
"""

import logging
import time
import os
import signal
import uuid
from typing import List, Dict, Any, Optional
from datetime import datetime

from celery import Celery, Task
from celery.signals import worker_ready, worker_shutdown
from celery.exceptions import SoftTimeLimitExceeded, Terminated
import redis

from src.core.embedding_generator import EmbeddingGenerator
from src.storage.vector_storage_manager import VectorStorageManager
from src.schemas.data_models import ProcessedDocument, EmbeddedDocument
from src.utils.logging_config import setup_logging
from src.utils.job_manager import JobManager, JobStatus
from src.utils.resource_manager import get_resource_manager, cleanup_resources

# Setup logging
setup_logging(log_level="INFO", log_file="celery_worker.log")
logger = logging.getLogger(__name__)

# Initialize Celery app with environment variables
# Supports both standalone mode (REDIS_URL) and infrastructure mode (CELERY_BROKER_URL)
CELERY_BROKER = os.getenv("CELERY_BROKER_URL") or os.getenv("REDIS_URL", "redis://redis:6379/0")
CELERY_BACKEND = os.getenv("CELERY_RESULT_BACKEND") or os.getenv("REDIS_URL", "redis://redis:6379/0")

celery_app = Celery(
    "embedding_tasks",
    broker=CELERY_BROKER,
    backend=CELERY_BACKEND,
)

# Celery configuration
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=3600,  # 1 hour max per task
    task_soft_time_limit=3300,  # 55 minutes soft limit
    worker_prefetch_multiplier=1,  # Process one task at a time (GPU optimization)
    worker_max_tasks_per_child=50,  # Restart worker after 50 tasks to prevent memory leaks
)

# Global instances (initialized on worker startup)
embedding_generator: EmbeddingGenerator = None
storage_manager: VectorStorageManager = None
job_manager: JobManager = None
resource_manager = None


@worker_ready.connect
def on_worker_ready(sender, **kwargs):
    """Initialize services when worker starts."""
    global embedding_generator, storage_manager, job_manager, resource_manager

    logger.info("Initializing Celery worker...")

    # Initialize Redis client for job management
    redis_url = os.getenv("CELERY_BROKER_URL") or os.getenv("REDIS_URL", "redis://redis:6379/0")
    redis_client = redis.from_url(redis_url, decode_responses=True)

    # Initialize job manager
    logger.info("Initializing job manager...")
    job_manager = JobManager(redis_client)

    # Initialize resource manager
    logger.info("Initializing resource manager...")
    resource_manager = get_resource_manager(
        idle_timeout_seconds=300,  # 5 minutes
        gpu_memory_threshold_mb=14000,  # For 16GB GPU
        enable_idle_mode=True
    )

    # Load configuration
    config = {
        "embedding": {
            "model_name": "sentence-transformers/all-mpnet-base-v2",
            "device": "cuda",
            "batch_size": 32,
            "normalize_embeddings": True,
        },
        "storage": {
            "enabled_backends": ["faiss"],
            "primary_backend": "faiss",
            "faiss": {
                "storage_dir": "data/vector_indices",
                "use_gpu": True,
                "index_type": "flat",
                "nlist": 100,
            },
        },
    }

    # Initialize embedding generator
    logger.info("Loading embedding model...")
    embedding_config = config.get("embedding", {})
    embedding_generator = EmbeddingGenerator(
        model_name=embedding_config.get(
            "model_name", "sentence-transformers/all-mpnet-base-v2"
        ),
        device=embedding_config.get("device", "cuda"),
        batch_size=embedding_config.get("batch_size", 32),
        normalize_embeddings=embedding_config.get("normalize_embeddings", True),
    )

    # Initialize storage manager
    logger.info("Initializing storage manager...")
    storage_config = config.get("storage", {})
    storage_manager = VectorStorageManager(storage_config)

    # Load existing indices
    storage_manager.load_all_indices()

    logger.info("Celery worker initialization complete")


@worker_shutdown.connect
def on_worker_shutdown(sender, **kwargs):
    """Cleanup resources on worker shutdown."""
    logger.info("Shutting down Celery worker...")

    try:
        # Cleanup resources
        cleanup_resources()

        # Save indices one last time
        if storage_manager:
            storage_manager.save_all_indices()

        logger.info("Worker shutdown cleanup complete")
    except Exception as e:
        logger.error(f"Error during worker shutdown: {e}")


class EmbeddingTask(Task):
    """
    Base task class for embedding generation.

    Provides automatic retry logic and error handling.
    """

    autoretry_for = (Exception,)
    retry_kwargs = {"max_retries": 3}
    retry_backoff = True
    retry_backoff_max = 600  # 10 minutes
    retry_jitter = True


@celery_app.task(base=EmbeddingTask, bind=True, name="tasks.embed_document")
def embed_document_task(self, document_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Celery task to embed a single document.

    Args:
        document_data: ProcessedDocument as dictionary

    Returns:
        Dictionary with embedding results
    """
    start_time = time.time()

    try:
        # Parse document
        doc = ProcessedDocument(**document_data)
        logger.info(f"Task {self.request.id}: Embedding document {doc.document_id}")

        # Generate embeddings
        embedded_doc = embedding_generator.generate_all_embeddings(doc)

        # Store in vector databases
        storage_results = storage_manager.store_embedded_document(embedded_doc)

        processing_time = (time.time() - start_time) * 1000

        result = {
            "status": "success",
            "task_id": self.request.id,
            "document_id": doc.document_id,
            "processing_time_ms": processing_time,
            "total_vectors": embedded_doc.embedding_metadata.get("total_vectors", 0),
            "storage_results": storage_results,
        }

        logger.info(
            f"Task {self.request.id}: Completed document {doc.document_id} in {processing_time:.2f}ms"
        )
        return result

    except Exception as e:
        logger.error(f"Task {self.request.id}: Failed to embed document: {e}", exc_info=True)
        raise self.retry(exc=e)


@celery_app.task(base=EmbeddingTask, bind=True, name="tasks.embed_batch")
def embed_batch_task(
    self, documents_data: List[Dict[str, Any]], batch_id: str = None
) -> Dict[str, Any]:
    """
    Celery task to embed a batch of documents.

    Args:
        documents_data: List of ProcessedDocument dictionaries
        batch_id: Optional batch identifier

    Returns:
        Dictionary with batch processing results
    """
    start_time = time.time()
    batch_id = batch_id or self.request.id

    logger.info(f"Batch {batch_id}: Processing {len(documents_data)} documents")

    results = {
        "batch_id": batch_id,
        "task_id": self.request.id,
        "total_documents": len(documents_data),
        "successful": 0,
        "failed": 0,
        "failed_documents": [],
        "processing_time_ms": 0,
        "total_vectors": 0,
    }

    for idx, doc_data in enumerate(documents_data, 1):
        try:
            # Parse document
            doc = ProcessedDocument(**doc_data)

            # Update task progress
            self.update_state(
                state="PROGRESS",
                meta={
                    "current": idx,
                    "total": len(documents_data),
                    "document_id": doc.document_id,
                },
            )

            # Generate embeddings
            embedded_doc = embedding_generator.generate_all_embeddings(doc)

            # Store in vector databases
            storage_results = storage_manager.store_embedded_document(embedded_doc)

            results["successful"] += 1
            results["total_vectors"] += embedded_doc.embedding_metadata.get("total_vectors", 0)

            logger.info(
                f"Batch {batch_id}: Processed {idx}/{len(documents_data)} - {doc.document_id}"
            )

        except Exception as e:
            results["failed"] += 1
            results["failed_documents"].append(
                {"document_id": doc_data.get("document_id", "unknown"), "error": str(e)}
            )
            logger.error(
                f"Batch {batch_id}: Failed to process document {idx}/{len(documents_data)}: {e}"
            )

    results["processing_time_ms"] = (time.time() - start_time) * 1000

    logger.info(
        f"Batch {batch_id}: Complete - {results['successful']} successful, {results['failed']} failed"
    )

    return results


@celery_app.task(bind=True, name="tasks.embed_from_jsonl")
def embed_from_jsonl_task(self, jsonl_path: str) -> Dict[str, Any]:
    """
    Celery task to embed documents from a JSONL file.

    Args:
        jsonl_path: Path to JSONL file containing ProcessedDocument objects

    Returns:
        Dictionary with processing results
    """
    from src.input_adapters.jsonl_adapter import JSONLAdapter

    logger.info(f"Task {self.request.id}: Processing JSONL file {jsonl_path}")

    try:
        # Load documents from JSONL
        adapter = JSONLAdapter(jsonl_path, skip_invalid=True)
        documents = adapter.read_all()

        logger.info(f"Task {self.request.id}: Loaded {len(documents)} documents from JSONL")

        # Convert to dict for Celery serialization
        documents_data = [doc.dict() for doc in documents]

        # Process batch
        return embed_batch_task(documents_data, batch_id=f"jsonl_{self.request.id}")

    except Exception as e:
        logger.error(f"Task {self.request.id}: Failed to process JSONL file: {e}", exc_info=True)
        raise


def _get_job_manager():
    """Get job manager instance with lazy initialization for worker processes."""
    global job_manager
    if job_manager is None:
        redis_url = os.getenv("CELERY_BROKER_URL") or os.getenv("REDIS_URL", "redis://redis:6379/0")
        redis_client = redis.from_url(redis_url, decode_responses=True)
        job_manager = JobManager(redis_client)
        logger.info("Lazy initialized job_manager in worker process")
    return job_manager


def _get_resource_manager():
    """Get resource manager instance with lazy initialization for worker processes."""
    global resource_manager
    if resource_manager is None:
        resource_manager = get_resource_manager(
            idle_timeout_seconds=300,
            gpu_memory_threshold_mb=14000,
            enable_idle_mode=True
        )
        logger.info("Lazy initialized resource_manager in worker process")
    return resource_manager


def _get_embedding_generator():
    """Get embedding generator instance with lazy initialization for worker processes."""
    global embedding_generator
    if embedding_generator is None:
        logger.info("Lazy initializing embedding generator in worker process...")
        embedding_generator = EmbeddingGenerator(
            model_name="sentence-transformers/all-mpnet-base-v2",
            device="cuda",
            batch_size=32,
            normalize_embeddings=True,
        )
        logger.info("Lazy initialized embedding_generator in worker process")
    return embedding_generator


def _get_storage_manager():
    """Get storage manager instance with lazy initialization for worker processes."""
    global storage_manager
    if storage_manager is None:
        logger.info("Lazy initializing storage manager in worker process...")
        config = {
            "enabled_backends": ["faiss"],
            "primary_backend": "faiss",
            "faiss": {
                "storage_dir": "data/vector_indices",
                "use_gpu": True,
                "index_type": "flat",
                "nlist": 100,
            },
        }
        storage_manager = VectorStorageManager(config)
        storage_manager.load_all_indices()
        logger.info("Lazy initialized storage_manager in worker process")
    return storage_manager


@celery_app.task(base=EmbeddingTask, bind=True, name="tasks.embed_batch_lifecycle")
def embed_batch_lifecycle_task(
    self,
    job_id: str,
    documents_data: List[Dict[str, Any]],
    embedding_types: List[str] = None
) -> Dict[str, Any]:
    """
    Enhanced batch task with full lifecycle management.

    Features:
    - Progressive persistence (per-document saving)
    - Checkpoint support for pause/resume
    - Cancellation handling
    - Resource management with cleanup

    Args:
        job_id: Job identifier for tracking
        documents_data: List of ProcessedDocument dictionaries
        embedding_types: Types of embeddings to generate

    Returns:
        Dictionary with batch processing results
    """
    start_time = time.time()
    embedding_types = embedding_types or ["document", "event", "entity"]

    logger.info(f"Job {job_id}: Starting lifecycle-managed batch with {len(documents_data)} documents")

    # Get all managers with lazy initialization (for worker child processes)
    jm = _get_job_manager()
    rm = _get_resource_manager()
    eg = _get_embedding_generator()
    sm = _get_storage_manager()

    # Mark job as running
    jm.start_job(job_id, self.request.id)

    # Record activity for resource manager
    rm.record_activity()

    # Load checkpoint if resuming
    checkpoint = jm.load_checkpoint(job_id)
    processed_doc_ids = jm.get_processed_documents(job_id) if checkpoint else set()

    results = {
        "job_id": job_id,
        "task_id": self.request.id,
        "total_documents": len(documents_data),
        "successful": 0,
        "failed": 0,
        "skipped": len(processed_doc_ids),
        "failed_documents": [],
        "processing_time_ms": 0,
        "total_vectors": 0,
        "resumed_from_checkpoint": checkpoint is not None
    }

    try:
        for idx, doc_data in enumerate(documents_data, 1):
            # Check if job was canceled or paused
            job_metadata = jm.get_job(job_id)
            if not job_metadata or job_metadata.status == JobStatus.CANCELED:
                logger.warning(f"Job {job_id}: Canceled, stopping processing")
                results["canceled"] = True
                break

            if job_metadata.status == JobStatus.PAUSED:
                logger.info(f"Job {job_id}: Paused, saving checkpoint")
                jm.save_checkpoint(job_id, {
                    "last_processed_index": idx - 1,
                    "timestamp": datetime.utcnow().isoformat()
                })
                results["paused"] = True
                break

            try:
                # Parse document
                doc = ProcessedDocument(**doc_data)

                # Skip if already processed (from checkpoint)
                if doc.document_id in processed_doc_ids:
                    logger.debug(f"Job {job_id}: Skipping already processed document {doc.document_id}")
                    continue

                # Update task progress
                self.update_state(
                    state="PROGRESS",
                    meta={
                        "job_id": job_id,
                        "current": idx,
                        "total": len(documents_data),
                        "document_id": doc.document_id,
                        "successful": results["successful"],
                        "failed": results["failed"]
                    },
                )

                # Generate embeddings with resource management
                embedded_doc = eg.generate_all_embeddings(doc)

                # Progressive persistence: save immediately
                storage_results = sm.store_embedded_document(embedded_doc)

                # Mark as processed in job manager
                jm.mark_document_processed(job_id, doc.document_id, success=True)

                results["successful"] += 1
                results["total_vectors"] += embedded_doc.embedding_metadata.get("total_vectors", 0)

                # Record activity to prevent idle mode
                rm.record_activity()

                # Check GPU memory periodically
                if idx % 10 == 0:
                    rm.check_gpu_memory()

                logger.info(
                    f"Job {job_id}: Processed {idx}/{len(documents_data)} - {doc.document_id}"
                )

            except Exception as e:
                results["failed"] += 1
                doc_id = doc_data.get("document_id", "unknown")
                results["failed_documents"].append(
                    {"document_id": doc_id, "error": str(e)}
                )

                # Mark as failed in job manager
                jm.mark_document_processed(job_id, doc_id, success=False)

                logger.error(
                    f"Job {job_id}: Failed to process document {idx}/{len(documents_data)}: {e}"
                )

        results["processing_time_ms"] = (time.time() - start_time) * 1000

        # Mark job as complete if not paused/canceled
        job_metadata = jm.get_job(job_id)
        if job_metadata and job_metadata.status == JobStatus.RUNNING:
            success = results["failed"] == 0
            jm.complete_job(job_id, success=success)

        logger.info(
            f"Job {job_id}: Complete - {results['successful']} successful, "
            f"{results['failed']} failed, {results['skipped']} skipped"
        )

        return results

    except (SoftTimeLimitExceeded, Terminated) as e:
        # Task was terminated, save checkpoint
        logger.warning(f"Job {job_id}: Task terminated, saving checkpoint")
        jm.save_checkpoint(job_id, {
            "last_processed_index": idx - 1,
            "timestamp": datetime.utcnow().isoformat(),
            "reason": "task_terminated"
        })
        jm.pause_job(job_id)
        raise

    finally:
        # Cleanup resources after batch
        logger.info(f"Job {job_id}: Cleaning up resources")
        rm.check_gpu_memory()


@celery_app.task(name="tasks.save_indices")
def save_indices_task() -> Dict[str, Any]:
    """
    Periodic task to save vector indices to disk.

    Returns:
        Dictionary with save results
    """
    try:
        logger.info("Saving vector indices...")
        storage_manager.save_all_indices()
        return {"status": "success", "timestamp": datetime.utcnow().isoformat() + "Z"}
    except Exception as e:
        logger.error(f"Failed to save indices: {e}", exc_info=True)
        return {"status": "error", "error": str(e)}


# Periodic task configuration
celery_app.conf.beat_schedule = {
    "save-indices-every-hour": {
        "task": "tasks.save_indices",
        "schedule": 3600.0,  # Every hour
    },
}


if __name__ == "__main__":
    # Run worker
    celery_app.start()

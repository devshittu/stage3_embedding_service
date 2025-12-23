"""
Celery Worker for Batch Embedding Generation.

Handles distributed processing of large batches of documents for embedding generation.
Optimized for parallel processing with GPU support.
"""

import logging
import time
import os
from typing import List, Dict, Any
from datetime import datetime

from celery import Celery, Task
from celery.signals import worker_ready

from src.core.embedding_generator import EmbeddingGenerator
from src.storage.vector_storage_manager import VectorStorageManager
from src.schemas.data_models import ProcessedDocument, EmbeddedDocument
from src.utils.logging_config import setup_logging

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


@worker_ready.connect
def on_worker_ready(sender, **kwargs):
    """Initialize services when worker starts."""
    global embedding_generator, storage_manager

    logger.info("Initializing Celery worker...")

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

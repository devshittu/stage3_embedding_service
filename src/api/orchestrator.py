"""
FastAPI Orchestration Service for Stage 3 Embedding Generation.

Main API server that coordinates:
- Embedding generation requests
- Vector storage operations
- Batch processing job submission
- Health checks and monitoring
"""

import logging
import time
import os
import uuid
from typing import List, Dict, Any, Optional
from datetime import datetime
import asyncio

from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import redis
from celery import Celery

from src.core.embedding_generator import EmbeddingGenerator
from src.storage.vector_storage_manager import VectorStorageManager
from src.schemas.data_models import (
    ProcessedDocument,
    EmbeddedDocument,
    VectorSearchRequest,
    VectorSearchResponse,
    VectorSearchResult,
    BatchEmbeddingRequest,
    BatchEmbeddingResponse,
    BatchJobRequest,
    BatchJobResponse,
    JobStatusResponse,
    JobActionRequest,
    JobActionResponse,
    JobListResponse,
    ResourceStatsResponse,
)
from src.utils.job_manager import JobManager, JobStatus
from src.utils.resource_manager import get_resource_manager

logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Stage 3 Embedding Generation Service",
    description="Generates and stores high-dimensional embeddings for documents, events, entities, and storylines",
    version="1.0.0",
)

# Global instances (initialized on startup)
embedding_generator: Optional[EmbeddingGenerator] = None
storage_manager: Optional[VectorStorageManager] = None
job_manager: Optional[JobManager] = None
resource_manager = None
celery_app: Optional[Celery] = None
config: Optional[Dict[str, Any]] = None


# ============================================================================
# STARTUP AND SHUTDOWN
# ============================================================================


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    global embedding_generator, storage_manager, job_manager, resource_manager, celery_app, config

    logger.info("Starting Stage 3 Embedding Service...")

    # Load configuration (will be loaded from config file in production)
    config = load_configuration()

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

    # Initialize Celery app
    logger.info("Initializing Celery connection...")
    celery_broker = os.getenv("CELERY_BROKER_URL") or os.getenv("REDIS_URL", "redis://redis:6379/0")
    celery_app = Celery("embedding_tasks", broker=celery_broker)

    # Initialize embedding generator
    logger.info("Initializing embedding generator...")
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

    logger.info("Stage 3 Embedding Service started successfully")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down Stage 3 Embedding Service...")

    # Save all indices
    if storage_manager:
        storage_manager.save_all_indices()

    # Cleanup resources
    if resource_manager:
        resource_manager.cleanup_on_shutdown()

    logger.info("Shutdown complete")


def load_configuration() -> Dict[str, Any]:
    """
    Load configuration.

    In production, this would load from config/settings.yaml.
    For now, return defaults.
    """
    return {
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


# ============================================================================
# API ENDPOINTS
# ============================================================================


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "Stage 3 Embedding Generation Service",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    if not embedding_generator or not storage_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    # Check backend health
    backend_health = storage_manager.get_backend_health()

    health_status = {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "embedding_model": embedding_generator.get_model_info(),
        "storage_backends": backend_health,
    }

    return health_status


@app.get("/statistics")
async def get_statistics():
    """Get service statistics."""
    if not storage_manager:
        raise HTTPException(status_code=503, detail="Storage manager not initialized")

    stats = storage_manager.get_statistics()
    stats["timestamp"] = datetime.utcnow().isoformat() + "Z"

    return stats


# ============================================================================
# EMBEDDING GENERATION ENDPOINTS
# ============================================================================


class EmbedDocumentRequest(BaseModel):
    """Request to embed a single document."""

    document: ProcessedDocument
    embedding_types: List[str] = Field(
        default=["document", "event", "entity"],
        description="Types of embeddings to generate",
    )


class EmbedDocumentResponse(BaseModel):
    """Response after embedding a document."""

    status: str
    document_id: str
    embedded_at: str
    processing_time_ms: float
    total_vectors: int
    storage_results: Dict[str, Any]


@app.post("/api/v1/embed-document", response_model=EmbedDocumentResponse)
async def embed_document(request: EmbedDocumentRequest):
    """
    Generate embeddings for a single ProcessedDocument.

    This is the main endpoint for processing documents from Stage 2.
    """
    if not embedding_generator or not storage_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    start_time = time.time()

    try:
        logger.info(f"Generating embeddings for document {request.document.document_id}")

        # Generate embeddings
        embedded_doc = embedding_generator.generate_all_embeddings(request.document)

        # Store in vector databases
        storage_results = storage_manager.store_embedded_document(embedded_doc)

        processing_time = (time.time() - start_time) * 1000

        return EmbedDocumentResponse(
            status="success",
            document_id=embedded_doc.document_id,
            embedded_at=embedded_doc.embedded_at,
            processing_time_ms=processing_time,
            total_vectors=embedded_doc.embedding_metadata.get("total_vectors", 0),
            storage_results=storage_results,
        )

    except Exception as e:
        logger.error(f"Failed to embed document: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Embedding failed: {str(e)}")


@app.post("/api/v1/submit-batch", response_model=BatchEmbeddingResponse)
async def submit_batch(request: BatchEmbeddingRequest, background_tasks: BackgroundTasks):
    """
    Submit a batch of documents for embedding.

    Processing happens asynchronously in background.
    """
    if not embedding_generator or not storage_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    import uuid

    task_id = str(uuid.uuid4())

    logger.info(f"Submitting batch job {task_id} with {len(request.documents)} documents")

    # Add batch processing to background tasks
    background_tasks.add_task(
        process_batch, task_id, request.documents, request.embedding_types
    )

    return BatchEmbeddingResponse(
        task_id=task_id,
        status="submitted",
        total_documents=len(request.documents),
        documents_processed=0,
        documents_failed=0,
        progress_percentage=0.0,
        estimated_completion_time=None,
        output_location={},
    )


async def process_batch(task_id: str, documents: List[ProcessedDocument], embedding_types: List[str]):
    """
    Process a batch of documents (background task).

    Args:
        task_id: Unique task identifier
        documents: List of ProcessedDocument objects
        embedding_types: Types of embeddings to generate
    """
    logger.info(f"Processing batch {task_id}: {len(documents)} documents")

    processed = 0
    failed = 0

    for doc in documents:
        try:
            embedded_doc = embedding_generator.generate_all_embeddings(doc)
            storage_manager.store_embedded_document(embedded_doc)
            processed += 1

            logger.info(f"Batch {task_id}: processed {processed}/{len(documents)} documents")

        except Exception as e:
            failed += 1
            logger.error(f"Batch {task_id}: failed to process document {doc.document_id}: {e}")

    logger.info(f"Batch {task_id} complete: {processed} successful, {failed} failed")


# ============================================================================
# VECTOR SEARCH ENDPOINTS
# ============================================================================


class SearchRequest(BaseModel):
    """Request to search for similar vectors."""

    embedding_type: str = Field(..., description="document, event, entity, or storyline")
    query_vector: List[float] = Field(..., description="Query embedding vector")
    top_k: int = Field(default=10, ge=1, le=100)
    filter_metadata: Optional[Dict[str, Any]] = None
    backend: Optional[str] = None


@app.post("/api/v1/search", response_model=VectorSearchResponse)
async def search_similar_vectors(request: SearchRequest):
    """
    Search for similar vectors in the vector database.

    Useful for finding similar documents, events, entities, or storylines.
    """
    if not storage_manager:
        raise HTTPException(status_code=503, detail="Storage manager not initialized")

    start_time = time.time()

    try:
        results = storage_manager.search_similar(
            embedding_type=request.embedding_type,
            query_vector=request.query_vector,
            top_k=request.top_k,
            filter_metadata=request.filter_metadata,
            backend=request.backend,
        )

        search_time = (time.time() - start_time) * 1000

        import uuid

        return VectorSearchResponse(
            query_id=str(uuid.uuid4()),
            results=results,
            search_time_ms=search_time,
            total_results=len(results),
        )

    except Exception as e:
        logger.error(f"Search failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


# ============================================================================
# UTILITY ENDPOINTS
# ============================================================================


@app.post("/api/v1/save-indices")
async def save_indices(backend: Optional[str] = None):
    """Save all vector indices to disk."""
    if not storage_manager:
        raise HTTPException(status_code=503, detail="Storage manager not initialized")

    try:
        storage_manager.save_all_indices(backend=backend)
        return {"status": "success", "message": "Indices saved successfully"}
    except Exception as e:
        logger.error(f"Failed to save indices: {e}")
        raise HTTPException(status_code=500, detail=f"Save failed: {str(e)}")


@app.post("/api/v1/load-indices")
async def load_indices(backend: Optional[str] = None):
    """Load vector indices from disk."""
    if not storage_manager:
        raise HTTPException(status_code=503, detail="Storage manager not initialized")

    try:
        storage_manager.load_all_indices(backend=backend)
        return {"status": "success", "message": "Indices loaded successfully"}
    except Exception as e:
        logger.error(f"Failed to load indices: {e}")
        raise HTTPException(status_code=500, detail=f"Load failed: {str(e)}")


# ============================================================================
# JOB LIFECYCLE MANAGEMENT ENDPOINTS
# ============================================================================


@app.post("/api/v1/jobs/batch", response_model=BatchJobResponse, status_code=202)
async def create_batch_job(request: BatchJobRequest):
    """
    Create a new batch embedding job (non-blocking).

    Returns 202 Accepted immediately with job_id for tracking.
    Job is queued and processed asynchronously via Celery.
    """
    if not job_manager or not celery_app:
        raise HTTPException(status_code=503, detail="Job management not initialized")

    try:
        # Generate job ID if not provided
        job_id = request.job_id or f"job_{uuid.uuid4().hex[:12]}"

        # Prepare document IDs for tracking
        document_ids = [doc.get("document_id") for doc in request.documents if "document_id" in doc]

        # Create job in job manager
        job_metadata = job_manager.create_job(
            job_id=job_id,
            total_documents=len(request.documents),
            embedding_types=request.embedding_types,
            document_ids=document_ids
        )

        # Submit to Celery (non-blocking)
        celery_app.send_task(
            "tasks.embed_batch_lifecycle",
            args=[job_id, request.documents, request.embedding_types],
            task_id=job_id  # Use job_id as task_id for easy tracking
        )

        logger.info(f"Created batch job {job_id} with {len(request.documents)} documents")

        return BatchJobResponse(
            job_id=job_id,
            status=job_metadata.status.value,
            total_documents=len(request.documents),
            embedding_types=request.embedding_types,
            created_at=job_metadata.created_at,
            message="Job queued successfully. Use GET /api/v1/jobs/{job_id} to track progress."
        )

    except Exception as e:
        logger.error(f"Failed to create batch job: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Job creation failed: {str(e)}")


@app.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """Get status and progress of a batch job."""
    if not job_manager:
        raise HTTPException(status_code=503, detail="Job management not initialized")

    job_metadata = job_manager.get_job(job_id)

    if not job_metadata:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    progress_percent = 0.0
    if job_metadata.total_documents > 0:
        progress_percent = (job_metadata.processed_documents / job_metadata.total_documents) * 100

    return JobStatusResponse(
        job_id=job_id,
        status=job_metadata.status.value,
        total_documents=job_metadata.total_documents,
        processed_documents=job_metadata.processed_documents,
        failed_documents=job_metadata.failed_documents,
        progress_percent=round(progress_percent, 2),
        created_at=job_metadata.created_at,
        started_at=job_metadata.started_at,
        completed_at=job_metadata.completed_at,
        paused_at=job_metadata.paused_at,
        embedding_types=job_metadata.embedding_types or [],
        error_message=job_metadata.error_message,
        celery_task_id=job_metadata.celery_task_id
    )


@app.patch("/api/v1/jobs/{job_id}", response_model=JobActionResponse)
async def job_action(job_id: str, action_request: JobActionRequest):
    """
    Perform action on a job: pause, resume, or cancel.

    - pause: Temporarily halt processing (can be resumed later)
    - resume: Continue a paused job from checkpoint
    - cancel: Permanently stop and cleanup job
    """
    if not job_manager or not celery_app:
        raise HTTPException(status_code=503, detail="Job management not initialized")

    action = action_request.action.lower()

    if action not in ["pause", "resume", "cancel"]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid action '{action}'. Must be: pause, resume, or cancel"
        )

    job_metadata = job_manager.get_job(job_id)
    if not job_metadata:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    try:
        success = False
        message = ""
        new_status = None

        if action == "pause":
            # Revoke the Celery task (non-terminate to allow checkpoint save)
            if job_metadata.celery_task_id:
                celery_app.control.revoke(job_metadata.celery_task_id, terminate=False)

            success = job_manager.pause_job(job_id)
            message = "Job paused successfully" if success else "Job could not be paused"
            new_status = JobStatus.PAUSED.value if success else job_metadata.status.value

        elif action == "resume":
            success = job_manager.resume_job(job_id)

            if success:
                # Resubmit to Celery with same job_id
                job = job_manager.get_job(job_id)
                # Get documents from checkpoint (would need to be stored)
                # For now, this is a simplified version
                message = "Job resumed and queued for processing"
                new_status = JobStatus.QUEUED.value
            else:
                message = "Job could not be resumed"
                new_status = job_metadata.status.value

        elif action == "cancel":
            # Revoke the Celery task (terminate immediately)
            if job_metadata.celery_task_id:
                celery_app.control.revoke(job_metadata.celery_task_id, terminate=True)

            success = job_manager.cancel_job(job_id, cleanup=True)
            message = "Job canceled and cleaned up" if success else "Job could not be canceled"
            new_status = JobStatus.CANCELED.value if success else job_metadata.status.value

        return JobActionResponse(
            job_id=job_id,
            action=action,
            success=success,
            message=message,
            new_status=new_status
        )

    except Exception as e:
        logger.error(f"Failed to perform action '{action}' on job {job_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Action failed: {str(e)}")


@app.delete("/api/v1/jobs/{job_id}", response_model=JobActionResponse)
async def cancel_job(job_id: str):
    """
    Cancel and delete a job (shorthand for PATCH with action=cancel).

    Terminates processing immediately and removes all job data.
    """
    if not job_manager or not celery_app:
        raise HTTPException(status_code=503, detail="Job management not initialized")

    job_metadata = job_manager.get_job(job_id)
    if not job_metadata:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    try:
        # Revoke the Celery task
        if job_metadata.celery_task_id:
            celery_app.control.revoke(job_metadata.celery_task_id, terminate=True)

        success = job_manager.cancel_job(job_id, cleanup=True)

        return JobActionResponse(
            job_id=job_id,
            action="cancel",
            success=success,
            message="Job canceled and deleted" if success else "Failed to cancel job",
            new_status=JobStatus.CANCELED.value if success else job_metadata.status.value
        )

    except Exception as e:
        logger.error(f"Failed to cancel job {job_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Cancellation failed: {str(e)}")


@app.get("/api/v1/jobs", response_model=JobListResponse)
async def list_jobs(
    status: Optional[str] = Query(None, description="Filter by status"),
    limit: int = Query(100, ge=1, le=1000, description="Maximum jobs to return")
):
    """
    List all jobs with optional status filter.

    Status values: queued, running, paused, completed, failed, canceled
    """
    if not job_manager:
        raise HTTPException(status_code=503, detail="Job management not initialized")

    try:
        # Parse status filter
        status_filter = None
        if status:
            try:
                status_filter = JobStatus(status.lower())
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid status '{status}'. Must be one of: " +
                           ", ".join(s.value for s in JobStatus)
                )

        # Get jobs
        jobs = job_manager.list_jobs(status=status_filter, limit=limit)

        # Convert to response format
        job_responses = []
        for job in jobs:
            progress_percent = 0.0
            if job.total_documents > 0:
                progress_percent = (job.processed_documents / job.total_documents) * 100

            job_responses.append(JobStatusResponse(
                job_id=job.job_id,
                status=job.status.value,
                total_documents=job.total_documents,
                processed_documents=job.processed_documents,
                failed_documents=job.failed_documents,
                progress_percent=round(progress_percent, 2),
                created_at=job.created_at,
                started_at=job.started_at,
                completed_at=job.completed_at,
                paused_at=job.paused_at,
                embedding_types=job.embedding_types or [],
                error_message=job.error_message,
                celery_task_id=job.celery_task_id
            ))

        return JobListResponse(
            jobs=job_responses,
            total=len(job_responses),
            status_filter=status if status else None
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to list jobs: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"List failed: {str(e)}")


@app.get("/api/v1/resources", response_model=ResourceStatsResponse)
async def get_resource_stats():
    """
    Get current resource utilization statistics.

    Returns CPU, RAM, and GPU usage information.
    """
    if not resource_manager:
        raise HTTPException(status_code=503, detail="Resource manager not initialized")

    try:
        stats = resource_manager.get_resource_stats()
        return ResourceStatsResponse(**stats)
    except Exception as e:
        logger.error(f"Failed to get resource stats: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")


# ============================================================================
# ERROR HANDLERS
# ============================================================================


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "timestamp": datetime.utcnow().isoformat() + "Z",
        },
    )


if __name__ == "__main__":
    import uvicorn

    # Setup logging
    from src.utils.logging_config import setup_logging

    setup_logging(log_level="INFO", log_file="orchestrator.log")

    # Run server
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")

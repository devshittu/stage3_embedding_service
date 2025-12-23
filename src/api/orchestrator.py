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
from typing import List, Dict, Any, Optional
from datetime import datetime
import asyncio

from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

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
)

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
config: Optional[Dict[str, Any]] = None


# ============================================================================
# STARTUP AND SHUTDOWN
# ============================================================================


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    global embedding_generator, storage_manager, config

    logger.info("Starting Stage 3 Embedding Service...")

    # Load configuration (will be loaded from config file in production)
    config = load_configuration()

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

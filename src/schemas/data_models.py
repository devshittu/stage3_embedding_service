"""
Data models for Stage 3 Embedding Generation Service.

This module defines Pydantic models for:
- Input: ProcessedDocument from Stage 2
- Output: EmbeddedDocument for Stage 4
- Internal: Vector metadata and embeddings

All models include comprehensive validation and type hints for data integrity.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, validator
from datetime import datetime


# ============================================================================
# STAGE 2 INPUT MODELS (ProcessedDocument Schema)
# ============================================================================


class Entity(BaseModel):
    """Entity extracted by Stage 2 NER service."""

    text: str = Field(..., description="Entity text (e.g., 'Joe Biden')")
    type: str = Field(
        ..., description="Entity type: PER, ORG, LOC, GPE, DATE, TIME, MONEY, MISC, EVENT"
    )
    start_char: int = Field(..., description="0-indexed position in original_text")
    end_char: int = Field(..., description="0-indexed position in original_text")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    context: str = Field(..., description="Surrounding text for disambiguation")
    entity_id: str = Field(..., description="Unique within document")


class SOATriplet(BaseModel):
    """Subject-Object-Action triplet from dependency parsing."""

    subject: Dict[str, Any] = Field(..., description="Subject with text and positions")
    action: Dict[str, Any] = Field(..., description="Action/verb with text and positions")
    object: Dict[str, Any] = Field(..., description="Object with text and positions")
    confidence: float = Field(..., ge=0.0, le=1.0)
    sentence: str = Field(..., description="Full sentence containing triplet")


class EventArgument(BaseModel):
    """Event argument with semantic role."""

    argument_role: str = Field(
        ..., description="agent, patient, time, place, instrument, beneficiary, purpose"
    )
    entity: Dict[str, Any] = Field(..., description="Entity information")
    confidence: float = Field(..., ge=0.0, le=1.0)


class Event(BaseModel):
    """Event extracted by Stage 2 Event LLM service."""

    event_id: str = Field(..., description="Unique within document")
    event_type: str = Field(..., description="ACE 2005 + custom event types")
    trigger: Dict[str, Any] = Field(..., description="Trigger word with positions")
    arguments: List[EventArgument] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(..., description="sentiment, causality, confidence")
    domain: str = Field(..., description="Domain classification (12 domains)")
    temporal_reference: Optional[str] = Field(None, description="ISO 8601 or None")
    storyline_id: Optional[str] = Field(None, description="References Storyline")


class EventLinkage(BaseModel):
    """Linkage between events across documents."""

    source_event_id: str = Field(..., description="Source event ID")
    target_event_id: str = Field(..., description="Target event ID (may cross documents)")
    link_type: str = Field(..., description="coreference, causality, temporal_sequence")
    similarity_score: float = Field(..., ge=0.0, le=1.0, description="Composite score")
    semantic_similarity: float = Field(..., ge=0.0, le=1.0)
    entity_overlap: float = Field(..., ge=0.0, le=1.0)
    temporal_proximity: float = Field(..., ge=0.0, le=1.0)
    domain_similarity: float = Field(..., ge=0.0, le=1.0)


class Storyline(BaseModel):
    """Storyline grouping events across multiple documents."""

    storyline_id: str = Field(..., description="Unique within batch")
    event_ids: List[str] = Field(..., description="Event IDs across multiple documents")
    primary_entities: List[str] = Field(..., description="Top-k most frequent entities")
    domain: str = Field(..., description="Dominant domain")
    temporal_span: Optional[List[str]] = Field(
        None, description="[earliest_date, latest_date] in ISO 8601"
    )
    storyline_summary: str = Field(..., description="Brief description")
    key_events: Optional[List[str]] = Field(None, description="Key events in storyline")


class ProcessingMetadata(BaseModel):
    """Metadata from Stage 2 processing."""

    # Model names (optional for backward compatibility)
    ner_model: Optional[str] = None
    dp_model: Optional[str] = None
    event_llm_model: Optional[str] = None

    processing_time_ms: float

    # Accept both naming conventions from Stage 2
    entities_count: Optional[int] = None
    events_count: Optional[int] = None
    soa_triplets_count: Optional[int] = None

    # For backward compatibility
    entity_count: Optional[int] = None
    event_count: Optional[int] = None
    soa_triplet_count: Optional[int] = None

    @property
    def get_entity_count(self) -> int:
        """Get entity count from either field name."""
        return self.entity_count or self.entities_count or 0

    @property
    def get_event_count(self) -> int:
        """Get event count from either field name."""
        return self.event_count or self.events_count or 0

    @property
    def get_soa_triplet_count(self) -> int:
        """Get SOA triplet count from either field name."""
        return self.soa_triplet_count or self.soa_triplets_count or 0


class Stage1Document(BaseModel):
    """Original document from Stage 1 (passthrough in ProcessedDocument)."""

    document_id: str
    version: str
    cleaned_text: str
    cleaned_title: str
    cleaned_publication_date: str
    cleaned_source_url: Optional[str] = None
    cleaned_word_count: Optional[int] = None
    cleaned_excerpt: Optional[str] = None
    cleaned_author: Optional[str] = None
    cleaned_categories: Optional[List[str]] = None
    cleaned_tags: Optional[List[str]] = None


class ProcessedDocument(BaseModel):
    """
    Complete ProcessedDocument schema from Stage 2 NLP Processing Service.

    This is the primary input to Stage 3 Embedding Generation Service.
    """

    document_id: str
    job_id: str
    processed_at: str  # ISO 8601 timestamp
    normalized_date: str  # ISO 8601 date
    original_text: str
    source_document: Stage1Document
    extracted_entities: List[Entity] = Field(default_factory=list)
    extracted_soa_triplets: List[SOATriplet] = Field(default_factory=list)
    events: List[Event] = Field(default_factory=list)
    event_linkages: List[EventLinkage] = Field(default_factory=list)
    storylines: List[Storyline] = Field(default_factory=list)
    processing_metadata: ProcessingMetadata

    @validator("processed_at", "normalized_date")
    def validate_iso8601(cls, v):
        """Validate ISO 8601 timestamp format."""
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"Invalid ISO 8601 format: {v}")
        return v


# ============================================================================
# STAGE 3 OUTPUT MODELS (Embeddings and Vector Metadata)
# ============================================================================


class EmbeddingVector(BaseModel):
    """Single embedding vector with metadata."""

    vector_id: str = Field(..., description="Unique identifier for this vector")
    vector: List[float] = Field(..., description="High-dimensional embedding (e.g., 768D)")
    embedding_type: str = Field(
        ..., description="Type: document, event, entity, storyline"
    )
    source_id: str = Field(
        ..., description="ID of source (document_id, event_id, entity_id, storyline_id)"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata for filtering/querying"
    )

    @validator("vector")
    def validate_vector_dimension(cls, v):
        """Ensure vector has expected dimensionality."""
        if len(v) < 1:
            raise ValueError("Vector must have at least 1 dimension")
        return v


class DocumentEmbedding(BaseModel):
    """Embedding for entire document (aggregated from text)."""

    document_id: str
    vector_id: str
    vector: List[float]
    text_source: str = Field(..., description="Source text that was embedded")
    normalized_date: str
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Includes domain, entities, event_count, etc.",
    )


class EventEmbedding(BaseModel):
    """Embedding for individual event."""

    event_id: str
    document_id: str
    vector_id: str
    vector: List[float]
    event_type: str
    domain: str
    storyline_id: Optional[str] = None
    event_description: str = Field(
        ..., description="Text representation of event for embedding"
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EntityEmbedding(BaseModel):
    """Embedding for entity with context."""

    entity_id: str
    document_id: str
    vector_id: str
    vector: List[float]
    entity_text: str
    entity_type: str
    context: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class StorylineEmbedding(BaseModel):
    """Embedding for storyline (aggregated from constituent events)."""

    storyline_id: str
    vector_id: str
    vector: List[float]
    event_ids: List[str]
    primary_entities: List[str]
    domain: str
    temporal_span: Optional[List[str]] = None
    storyline_summary: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EmbeddedDocument(BaseModel):
    """
    Complete embedded document output from Stage 3.

    Contains all embeddings (document, events, entities, storylines)
    with metadata preserved from Stage 2 for downstream clustering.
    """

    document_id: str
    job_id: str
    embedded_at: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat() + "Z",
        description="ISO 8601 timestamp of embedding generation",
    )
    source_processed_document: ProcessedDocument = Field(
        ..., description="Original ProcessedDocument from Stage 2"
    )

    # Embeddings
    document_embedding: Optional[DocumentEmbedding] = None
    event_embeddings: List[EventEmbedding] = Field(default_factory=list)
    entity_embeddings: List[EntityEmbedding] = Field(default_factory=list)
    storyline_embeddings: List[StorylineEmbedding] = Field(default_factory=list)

    # Processing metadata
    embedding_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Model info, embedding dimension, processing time",
    )


# ============================================================================
# BATCH PROCESSING MODELS
# ============================================================================


class BatchEmbeddingRequest(BaseModel):
    """Request to embed a batch of documents."""

    documents: List[ProcessedDocument] = Field(..., description="Batch of documents")
    embedding_types: List[str] = Field(
        default=["document", "event", "entity"],
        description="Types of embeddings to generate",
    )
    batch_metadata: Dict[str, Any] = Field(default_factory=dict)


class BatchEmbeddingResponse(BaseModel):
    """Response after batch embedding."""

    task_id: str
    status: str
    total_documents: int
    documents_processed: int = 0
    documents_failed: int = 0
    progress_percentage: float = 0.0
    estimated_completion_time: Optional[str] = None
    output_location: Dict[str, str] = Field(
        default_factory=dict, description="Paths to vector indices"
    )


# ============================================================================
# VECTOR STORAGE MODELS
# ============================================================================


class VectorIndexMetadata(BaseModel):
    """Metadata for vector index (FAISS or Pinecone)."""

    index_name: str
    index_type: str = Field(..., description="faiss, pinecone")
    dimension: int = Field(..., description="Embedding dimension (e.g., 768)")
    total_vectors: int = Field(default=0)
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    last_updated: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class VectorSearchRequest(BaseModel):
    """Request to search vector index."""

    query_vector: List[float] = Field(..., description="Query embedding")
    top_k: int = Field(default=10, ge=1, le=1000, description="Number of results")
    filter_metadata: Optional[Dict[str, Any]] = Field(
        None, description="Metadata filters (e.g., domain, event_type)"
    )
    embedding_type: Optional[str] = Field(
        None, description="Filter by embedding type"
    )


class VectorSearchResult(BaseModel):
    """Single search result from vector index."""

    vector_id: str
    source_id: str
    embedding_type: str
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class VectorSearchResponse(BaseModel):
    """Response from vector search."""

    query_id: str
    results: List[VectorSearchResult]
    search_time_ms: float
    total_results: int


# ============================================================================
# JOB LIFECYCLE MANAGEMENT MODELS
# ============================================================================


class BatchJobRequest(BaseModel):
    """Request to start a new batch embedding job."""

    documents: List[Dict[str, Any]] = Field(
        ..., description="List of ProcessedDocument objects to embed"
    )
    embedding_types: List[str] = Field(
        default=["document", "event", "entity"],
        description="Types of embeddings to generate"
    )
    job_id: Optional[str] = Field(
        None, description="Optional custom job ID (auto-generated if not provided)"
    )
    priority: int = Field(
        default=0, description="Job priority (higher = processed first)"
    )


class BatchJobResponse(BaseModel):
    """Response after submitting a batch job."""

    job_id: str
    status: str
    total_documents: int
    embedding_types: List[str]
    created_at: str
    message: str = Field(default="Job queued successfully")


class JobStatusResponse(BaseModel):
    """Response for job status query."""

    job_id: str
    status: str  # queued, running, paused, completed, failed, canceled
    total_documents: int
    processed_documents: int
    failed_documents: int
    progress_percent: float
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    paused_at: Optional[str] = None
    embedding_types: List[str] = Field(default_factory=list)
    error_message: Optional[str] = None
    celery_task_id: Optional[str] = None


class JobActionRequest(BaseModel):
    """Request to perform action on a job."""

    action: str = Field(
        ..., description="Action to perform: pause, resume, cancel"
    )


class JobActionResponse(BaseModel):
    """Response after job action."""

    job_id: str
    action: str
    success: bool
    message: str
    new_status: Optional[str] = None


class JobListResponse(BaseModel):
    """Response for listing jobs."""

    jobs: List[JobStatusResponse]
    total: int
    status_filter: Optional[str] = None


class ResourceStatsResponse(BaseModel):
    """Response for resource utilization stats."""

    model_config = {"protected_namespaces": ()}

    timestamp: str
    is_idle: bool
    model_loaded: bool
    cpu_percent: Optional[float] = None
    cpu_count: Optional[int] = None
    ram_total_gb: Optional[float] = None
    ram_used_gb: Optional[float] = None
    ram_percent: Optional[float] = None
    gpu_available: bool = False
    gpu_count: Optional[int] = None
    gpu_utilization_percent: Optional[float] = None
    gpu_temperature_c: Optional[float] = None
    gpu_memory_total_mb: Optional[float] = None
    gpu_memory_used_mb: Optional[float] = None

"""
Embedding Generation Engine for Stage 3.

This module handles the generation of high-dimensional embeddings (768D) for:
- Documents (full text)
- Events (event descriptions with context)
- Entities (entity text with surrounding context)
- Storylines (aggregated event descriptions)

Utilizes GPU acceleration with sentence-transformers for optimal performance.
"""

import logging
import time
from typing import List, Dict, Any, Optional
import torch
from sentence_transformers import SentenceTransformer
import numpy as np

from src.schemas.data_models import (
    ProcessedDocument,
    EmbeddedDocument,
    DocumentEmbedding,
    EventEmbedding,
    EntityEmbedding,
    StorylineEmbedding,
    Event,
    Entity,
    Storyline,
)

# Configure logger
logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Generates embeddings for documents, events, entities, and storylines.

    Uses sentence-transformers with GPU acceleration for high-performance
    embedding generation. Supports batch processing to maximize throughput.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        device: str = "cuda",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ):
        """
        Initialize the embedding generator.

        Args:
            model_name: HuggingFace model name for embeddings (default: all-mpnet-base-v2, 768D)
            device: Device to use ('cuda' for GPU, 'cpu' for CPU)
            batch_size: Batch size for encoding (larger = faster but more memory)
            normalize_embeddings: Whether to L2-normalize embeddings (recommended for cosine similarity)
        """
        self.model_name = model_name
        self.device = device if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings

        logger.info(f"Initializing EmbeddingGenerator with model: {model_name}")
        logger.info(f"Device: {self.device}")

        # Load sentence-transformers model with GPU fallback to CPU
        try:
            self.model = SentenceTransformer(model_name, device=self.device)
            self.embedding_dimension = self.model.get_sentence_embedding_dimension()
            logger.info(
                f"Model loaded successfully. Embedding dimension: {self.embedding_dimension}"
            )
        except RuntimeError as e:
            if "CUDA" in str(e) and self.device == "cuda":
                # CUDA error (likely OOM), fallback to CPU
                logger.warning(
                    f"CUDA error loading model ({e}), falling back to CPU"
                )
                self.device = "cpu"
                try:
                    self.model = SentenceTransformer(model_name, device="cpu")
                    self.embedding_dimension = (
                        self.model.get_sentence_embedding_dimension()
                    )
                    logger.info(
                        f"Model loaded on CPU. Embedding dimension: {self.embedding_dimension}"
                    )
                except Exception as cpu_error:
                    logger.error(f"Failed to load model on CPU: {cpu_error}")
                    raise
            else:
                logger.error(f"Failed to load model {model_name}: {e}")
                raise
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            raise

    def generate_document_embedding(
        self, processed_doc: ProcessedDocument
    ) -> DocumentEmbedding:
        """
        Generate embedding for entire document.

        Embeds the full document text to capture overall semantic meaning.
        Useful for document-level similarity and clustering.

        Args:
            processed_doc: ProcessedDocument from Stage 2

        Returns:
            DocumentEmbedding with vector and metadata
        """
        start_time = time.time()

        # Construct text to embed (title + text for better context)
        text_source = f"{processed_doc.source_document.cleaned_title}\n\n{processed_doc.original_text}"

        # Generate embedding
        vector = self._encode_single(text_source)

        # Create metadata
        metadata = {
            "title": processed_doc.source_document.cleaned_title,
            "publication_date": processed_doc.normalized_date,
            "word_count": processed_doc.source_document.cleaned_word_count or 0,
            "entity_count": processed_doc.processing_metadata.entity_count,
            "event_count": processed_doc.processing_metadata.event_count,
            "source_url": processed_doc.source_document.cleaned_source_url,
            "categories": processed_doc.source_document.cleaned_categories or [],
            "tags": processed_doc.source_document.cleaned_tags or [],
        }

        embedding_time = (time.time() - start_time) * 1000
        logger.debug(
            f"Document embedding generated for {processed_doc.document_id} in {embedding_time:.2f}ms"
        )

        return DocumentEmbedding(
            document_id=processed_doc.document_id,
            vector_id=f"doc_emb_{processed_doc.document_id}",
            vector=vector,
            text_source=text_source[:500],  # Truncate for storage
            normalized_date=processed_doc.normalized_date,
            metadata=metadata,
        )

    def generate_event_embeddings(
        self, processed_doc: ProcessedDocument
    ) -> List[EventEmbedding]:
        """
        Generate embeddings for all events in a document.

        Each event is represented by its type, trigger, arguments, and metadata,
        creating a rich semantic representation for event-level similarity.

        Args:
            processed_doc: ProcessedDocument from Stage 2

        Returns:
            List of EventEmbedding objects
        """
        if not processed_doc.events:
            logger.debug(f"No events found in document {processed_doc.document_id}")
            return []

        start_time = time.time()

        # Prepare event descriptions for batch encoding
        event_descriptions = []
        for event in processed_doc.events:
            description = self._create_event_description(event)
            event_descriptions.append(description)

        # Batch encode all events
        vectors = self._encode_batch(event_descriptions)

        # Create EventEmbedding objects
        event_embeddings = []
        for idx, event in enumerate(processed_doc.events):
            metadata = {
                "event_type": event.event_type,
                "domain": event.domain,
                "sentiment": event.metadata.get("sentiment", "neutral"),
                "causality": event.metadata.get("causality", ""),
                "confidence": event.metadata.get("confidence", 1.0),
                "temporal_reference": event.temporal_reference,
                "argument_count": len(event.arguments),
            }

            event_embedding = EventEmbedding(
                event_id=event.event_id,
                document_id=processed_doc.document_id,
                vector_id=f"event_emb_{event.event_id}",
                vector=vectors[idx],
                event_type=event.event_type,
                domain=event.domain,
                storyline_id=event.storyline_id,
                event_description=event_descriptions[idx],
                metadata=metadata,
            )
            event_embeddings.append(event_embedding)

        embedding_time = (time.time() - start_time) * 1000
        logger.debug(
            f"Generated {len(event_embeddings)} event embeddings in {embedding_time:.2f}ms"
        )

        return event_embeddings

    def generate_entity_embeddings(
        self, processed_doc: ProcessedDocument
    ) -> List[EntityEmbedding]:
        """
        Generate embeddings for all entities in a document.

        Entities are embedded with their surrounding context to capture
        contextual meaning and enable entity disambiguation.

        Args:
            processed_doc: ProcessedDocument from Stage 2

        Returns:
            List of EntityEmbedding objects
        """
        if not processed_doc.extracted_entities:
            logger.debug(f"No entities found in document {processed_doc.document_id}")
            return []

        start_time = time.time()

        # Prepare entity texts with context for batch encoding
        entity_texts = []
        for entity in processed_doc.extracted_entities:
            # Use entity text + context for richer representation
            entity_text = f"{entity.text} [{entity.type}] {entity.context}"
            entity_texts.append(entity_text)

        # Batch encode all entities
        vectors = self._encode_batch(entity_texts)

        # Create EntityEmbedding objects
        entity_embeddings = []
        for idx, entity in enumerate(processed_doc.extracted_entities):
            metadata = {
                "entity_type": entity.type,
                "confidence": entity.confidence,
                "start_char": entity.start_char,
                "end_char": entity.end_char,
            }

            entity_embedding = EntityEmbedding(
                entity_id=entity.entity_id,
                document_id=processed_doc.document_id,
                vector_id=f"entity_emb_{entity.entity_id}",
                vector=vectors[idx],
                entity_text=entity.text,
                entity_type=entity.type,
                context=entity.context,
                metadata=metadata,
            )
            entity_embeddings.append(entity_embedding)

        embedding_time = (time.time() - start_time) * 1000
        logger.debug(
            f"Generated {len(entity_embeddings)} entity embeddings in {embedding_time:.2f}ms"
        )

        return entity_embeddings

    def generate_storyline_embeddings(
        self, processed_doc: ProcessedDocument, all_events: Optional[List[Event]] = None
    ) -> List[StorylineEmbedding]:
        """
        Generate embeddings for storylines.

        Storylines are embedded by aggregating their constituent events.
        This creates a high-level semantic representation of the narrative.

        Args:
            processed_doc: ProcessedDocument from Stage 2
            all_events: Optional list of all events (for cross-document storylines)

        Returns:
            List of StorylineEmbedding objects
        """
        if not processed_doc.storylines:
            logger.debug(f"No storylines found in document {processed_doc.document_id}")
            return []

        start_time = time.time()

        # Build event lookup (for cross-document storylines)
        event_lookup = {event.event_id: event for event in processed_doc.events}
        if all_events:
            event_lookup.update({event.event_id: event for event in all_events})

        # Prepare storyline descriptions for batch encoding
        storyline_descriptions = []
        for storyline in processed_doc.storylines:
            description = self._create_storyline_description(storyline, event_lookup)
            storyline_descriptions.append(description)

        # Batch encode all storylines
        vectors = self._encode_batch(storyline_descriptions)

        # Create StorylineEmbedding objects
        storyline_embeddings = []
        for idx, storyline in enumerate(processed_doc.storylines):
            metadata = {
                "domain": storyline.domain,
                "event_count": len(storyline.event_ids),
                "entity_count": len(storyline.primary_entities),
                "temporal_span_days": self._calculate_temporal_span_days(
                    storyline.temporal_span
                ),
            }

            storyline_embedding = StorylineEmbedding(
                storyline_id=storyline.storyline_id,
                vector_id=f"storyline_emb_{storyline.storyline_id}",
                vector=vectors[idx],
                event_ids=storyline.event_ids,
                primary_entities=storyline.primary_entities,
                domain=storyline.domain,
                temporal_span=storyline.temporal_span,
                storyline_summary=storyline.storyline_summary,
                metadata=metadata,
            )
            storyline_embeddings.append(storyline_embedding)

        embedding_time = (time.time() - start_time) * 1000
        logger.debug(
            f"Generated {len(storyline_embeddings)} storyline embeddings in {embedding_time:.2f}ms"
        )

        return storyline_embeddings

    def generate_all_embeddings(
        self, processed_doc: ProcessedDocument
    ) -> EmbeddedDocument:
        """
        Generate all embeddings for a document (document, events, entities, storylines).

        This is the main entry point for embedding generation.

        Args:
            processed_doc: ProcessedDocument from Stage 2

        Returns:
            EmbeddedDocument with all embeddings and metadata
        """
        start_time = time.time()
        logger.info(f"Generating embeddings for document {processed_doc.document_id}")

        # Generate all embedding types
        document_embedding = self.generate_document_embedding(processed_doc)
        event_embeddings = self.generate_event_embeddings(processed_doc)
        entity_embeddings = self.generate_entity_embeddings(processed_doc)
        storyline_embeddings = self.generate_storyline_embeddings(processed_doc)

        total_time = (time.time() - start_time) * 1000

        # Create embedding metadata
        embedding_metadata = {
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dimension,
            "device": self.device,
            "processing_time_ms": total_time,
            "document_embedding_count": 1 if document_embedding else 0,
            "event_embedding_count": len(event_embeddings),
            "entity_embedding_count": len(entity_embeddings),
            "storyline_embedding_count": len(storyline_embeddings),
            "total_vectors": 1
            + len(event_embeddings)
            + len(entity_embeddings)
            + len(storyline_embeddings),
        }

        logger.info(
            f"Generated {embedding_metadata['total_vectors']} embeddings "
            f"for {processed_doc.document_id} in {total_time:.2f}ms"
        )

        return EmbeddedDocument(
            document_id=processed_doc.document_id,
            job_id=processed_doc.job_id,
            source_processed_document=processed_doc,
            document_embedding=document_embedding,
            event_embeddings=event_embeddings,
            entity_embeddings=entity_embeddings,
            storyline_embeddings=storyline_embeddings,
            embedding_metadata=embedding_metadata,
        )

    # ========================================================================
    # PRIVATE HELPER METHODS
    # ========================================================================

    def _encode_single(self, text: str) -> List[float]:
        """Encode a single text into an embedding vector."""
        vector = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return vector.tolist()

    def _encode_batch(self, texts: List[str]) -> List[List[float]]:
        """Encode a batch of texts into embedding vectors."""
        if not texts:
            return []

        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def _create_event_description(self, event: Event) -> str:
        """
        Create a rich text description of an event for embedding.

        Format: [EVENT_TYPE] [DOMAIN] Trigger: {trigger_text}. Arguments: {arg1}, {arg2}, ...
        """
        # Start with event type and domain
        description_parts = [f"[{event.event_type}]", f"[{event.domain}]"]

        # Add trigger
        trigger_text = event.trigger.get("text", "")
        if trigger_text:
            description_parts.append(f"Trigger: {trigger_text}.")

        # Add arguments with roles
        if event.arguments:
            arg_texts = []
            for arg in event.arguments:
                role = arg.argument_role
                entity_text = arg.entity.get("text", "")
                if entity_text:
                    arg_texts.append(f"{role}: {entity_text}")

            if arg_texts:
                description_parts.append("Arguments: " + ", ".join(arg_texts))

        # Add sentiment and causality if present
        sentiment = event.metadata.get("sentiment")
        if sentiment and sentiment != "neutral":
            description_parts.append(f"Sentiment: {sentiment}")

        causality = event.metadata.get("causality")
        if causality:
            description_parts.append(f"Causality: {causality}")

        return " ".join(description_parts)

    def _create_storyline_description(
        self, storyline: Storyline, event_lookup: Dict[str, Event]
    ) -> str:
        """
        Create a rich text description of a storyline for embedding.

        Aggregates event descriptions and primary entities.
        """
        # Start with domain and summary
        description_parts = [
            f"[{storyline.domain}]",
            f"Storyline: {storyline.storyline_summary}.",
        ]

        # Add primary entities
        if storyline.primary_entities:
            entities_str = ", ".join(storyline.primary_entities[:5])  # Top 5
            description_parts.append(f"Key entities: {entities_str}.")

        # Add event types from constituent events
        event_types = []
        for event_id in storyline.event_ids[:10]:  # Limit to first 10 events
            event = event_lookup.get(event_id)
            if event:
                event_types.append(event.event_type)

        if event_types:
            unique_types = list(set(event_types))[:5]  # Top 5 unique types
            description_parts.append(f"Event types: {', '.join(unique_types)}.")

        return " ".join(description_parts)

    def _calculate_temporal_span_days(
        self, temporal_span: Optional[List[str]]
    ) -> int:
        """Calculate the number of days in a temporal span."""
        if not temporal_span or len(temporal_span) < 2:
            return 0

        try:
            from datetime import datetime

            start = datetime.fromisoformat(temporal_span[0].replace("Z", "+00:00"))
            end = datetime.fromisoformat(temporal_span[1].replace("Z", "+00:00"))
            return (end - start).days
        except Exception as e:
            logger.warning(f"Failed to calculate temporal span: {e}")
            return 0

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dimension,
            "device": self.device,
            "batch_size": self.batch_size,
            "normalize_embeddings": self.normalize_embeddings,
        }

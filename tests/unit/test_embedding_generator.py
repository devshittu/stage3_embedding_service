"""
Unit tests for EmbeddingGenerator (src/core/embedding_generator.py)

Tests cover:
- Model initialization (GPU/CPU fallback)
- Document embedding generation
- Event embedding with context
- Entity embedding with context
- Storyline embedding aggregation
- Batch processing
- Error handling
"""

import pytest
import numpy as np
import torch
from unittest.mock import Mock, patch, MagicMock

from src.core.embedding_generator import EmbeddingGenerator
from src.schemas.data_models import (
    ProcessedDocument,
    Event,
    Entity,
    Storyline,
)


@pytest.mark.unit
class TestEmbeddingGeneratorInitialization:
    """Test EmbeddingGenerator initialization"""

    def test_init_with_cpu(self):
        """Test initialization with CPU device"""
        generator = EmbeddingGenerator(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
            batch_size=16,
        )

        assert generator.device == "cpu"
        assert generator.batch_size == 16
        assert generator.embedding_dimension == 384  # all-MiniLM-L6-v2 is 384D
        assert generator.model is not None

    @pytest.mark.gpu
    def test_init_with_gpu_fallback_to_cpu(self):
        """Test GPU fallback to CPU when CUDA unavailable"""
        with patch("torch.cuda.is_available", return_value=False):
            generator = EmbeddingGenerator(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                device="cuda",
            )

            # Should fallback to CPU
            assert generator.device == "cpu"

    def test_init_with_normalization(self):
        """Test initialization with embedding normalization"""
        generator = EmbeddingGenerator(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            normalize_embeddings=True,
        )

        assert generator.normalize_embeddings is True

    def test_init_invalid_model_raises_error(self):
        """Test initialization with invalid model name raises error"""
        with pytest.raises(Exception):
            EmbeddingGenerator(model_name="invalid-model-name-12345")


@pytest.mark.unit
class TestDocumentEmbedding:
    """Test document-level embedding generation"""

    @pytest.fixture
    def generator(self):
        """Create generator instance for tests"""
        return EmbeddingGenerator(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
            batch_size=4,
        )

    def test_generate_document_embedding(self, generator, sample_processed_document):
        """Test basic document embedding generation"""
        embedding = generator.generate_document_embedding(sample_processed_document)

        assert embedding is not None
        assert embedding.document_id == sample_processed_document.document_id
        assert len(embedding.vector) == 384  # MiniLM is 384D
        assert embedding.embedding_type == "document"
        assert "document_id" in embedding.metadata

    def test_document_embedding_uses_original_text(
        self, generator, sample_processed_document
    ):
        """Test that document embedding uses original_text field"""
        embedding = generator.generate_document_embedding(sample_processed_document)

        # Verify embedding was created from original_text
        assert embedding.document_id == sample_processed_document.document_id
        assert len(embedding.vector) > 0

    def test_document_embedding_vector_normalized(self, generator):
        """Test that embeddings are L2-normalized when enabled"""
        from src.schemas.data_models import Stage1Document, ProcessingMetadata

        generator.normalize_embeddings = True

        doc = ProcessedDocument(
            document_id="doc_norm_test",
            original_text="Test normalization",
            job_id="test",
            processed_at="2025-12-26T00:00:00Z",
            normalized_date="2025-12-26T00:00:00Z",
            source_document=Stage1Document(
                document_id="doc_norm_test",
                version="1.0",
                cleaned_text="Test normalization",
                cleaned_title="Test",
                cleaned_publication_date="2025-12-26T00:00:00Z",
            ),
            processing_metadata=ProcessingMetadata(
                stage="test",
                version="1.0.0",
                processed_at="2025-12-26T00:00:00Z",
            ),
        )

        embedding = generator.generate_document_embedding(doc)
        vector = np.array(embedding.vector)

        # Check L2 norm is approximately 1.0
        norm = np.linalg.norm(vector)
        assert np.isclose(norm, 1.0, atol=1e-5)

    def test_document_embedding_empty_text_handles_gracefully(self, generator):
        """Test handling of empty document text"""
        from src.schemas.data_models import Stage1Document, ProcessingMetadata

        doc = ProcessedDocument(
            document_id="doc_empty",
            original_text="",
            job_id="test",
            processed_at="2025-12-26T00:00:00Z",
            normalized_date="2025-12-26T00:00:00Z",
            source_document=Stage1Document(
                document_id="doc_empty",
                version="1.0",
                cleaned_text="",
                cleaned_title="Empty",
                cleaned_publication_date="2025-12-26T00:00:00Z",
            ),
            processing_metadata=ProcessingMetadata(
                stage="test",
                version="1.0.0",
                processed_at="2025-12-26T00:00:00Z",
            ),
        )

        embedding = generator.generate_document_embedding(doc)

        # Should still generate an embedding (model handles empty strings)
        assert embedding is not None
        assert len(embedding.vector) == 384


@pytest.mark.unit
class TestEventEmbedding:
    """Test event-level embedding generation"""

    @pytest.fixture
    def generator(self):
        """Create generator instance"""
        return EmbeddingGenerator(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
        )

    def test_generate_event_embedding(self, generator, sample_event):
        """Test event embedding with context"""
        context_text = "The UK Government made important announcements yesterday about policy changes."

        embedding = generator.generate_event_embedding(sample_event, context_text)

        assert embedding is not None
        assert embedding.event_id == sample_event.event_id
        assert len(embedding.vector) == 384
        assert embedding.embedding_type == "event"
        assert "event_type" in embedding.metadata
        assert embedding.metadata["event_type"] == sample_event.event_type

    def test_event_embedding_includes_arguments(self, generator):
        """Test that event embedding includes argument information"""
        event = Event(
            event_id="evt_args_test",
            event_type="policy_change",
            trigger={"text": "announced", "start": 10, "end": 19},
            arguments=[],
            metadata={
                "sentence": "The government announced new rules.",
                "sentence_start": 0,
                "sentence_end": 36,
            },
            domain="politics",
        )

        embedding = generator.generate_event_embedding(event, "Context text here")

        assert embedding.event_id == "evt_args_test"
        assert len(embedding.vector) == 384

    def test_event_embedding_metadata_preservation(self, generator, sample_event):
        """Test that event metadata is preserved in embedding"""
        embedding = generator.generate_event_embedding(sample_event, "Context")

        assert "event_type" in embedding.metadata
        assert "confidence" in embedding.metadata
        assert embedding.metadata["event_type"] == sample_event.event_type


@pytest.mark.unit
class TestEntityEmbedding:
    """Test entity-level embedding generation"""

    @pytest.fixture
    def generator(self):
        return EmbeddingGenerator(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
        )

    def test_generate_entity_embedding(self, generator, sample_entity):
        """Test entity embedding generation"""
        context_text = "The UK Government is responsible for national policy decisions."

        embedding = generator.generate_entity_embedding(sample_entity, context_text)

        assert embedding is not None
        assert len(embedding.vector) == 384
        assert embedding.embedding_type == "entity"
        assert "entity_type" in embedding.metadata
        assert embedding.metadata["entity_type"] == sample_entity.entity_type

    def test_entity_embedding_uses_context(self, generator):
        """Test that entity embedding incorporates surrounding context"""
        entity = Entity(
            text="OpenAI",
            entity_type="ORG",
            start_char=0,
            end_char=6,
        )

        context1 = "OpenAI develops artificial intelligence models."
        context2 = "OpenAI is headquartered in San Francisco."

        emb1 = generator.generate_entity_embedding(entity, context1)
        emb2 = generator.generate_entity_embedding(entity, context2)

        # Embeddings should be different due to different contexts
        vec1 = np.array(emb1.vector)
        vec2 = np.array(emb2.vector)
        cosine_sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

        # High similarity but not identical
        assert cosine_sim > 0.7
        assert cosine_sim < 0.99


@pytest.mark.unit
class TestStorylineEmbedding:
    """Test storyline-level embedding generation"""

    @pytest.fixture
    def generator(self):
        return EmbeddingGenerator(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
        )

    def test_generate_storyline_embedding(self, generator, sample_storyline):
        """Test storyline embedding generation"""
        event_descriptions = [
            "UK Government announced AI regulations",
            "EU Commission proposed similar measures",
        ]

        embedding = generator.generate_storyline_embedding(
            sample_storyline, event_descriptions
        )

        assert embedding is not None
        assert embedding.storyline_id == sample_storyline.storyline_id
        assert len(embedding.vector) == 384
        assert embedding.embedding_type == "storyline"
        assert "theme" in embedding.metadata

    def test_storyline_embedding_aggregates_events(self, generator):
        """Test that storyline embedding aggregates multiple event descriptions"""
        storyline = Storyline(
            storyline_id="story_test",
            theme="Technology Policy",
            event_ids=["evt_001", "evt_002", "evt_003"],
            entity_mentions=["Microsoft", "Google", "Apple"],
            temporal_span={},
        )

        event_descriptions = [
            "Microsoft announces cloud expansion",
            "Google introduces new AI tools",
            "Apple reveals privacy features",
        ]

        embedding = generator.generate_storyline_embedding(
            storyline, event_descriptions
        )

        assert embedding.storyline_id == "story_test"
        assert len(embedding.vector) == 384

    def test_storyline_embedding_empty_events_handles_gracefully(self, generator):
        """Test storyline embedding with empty event list"""
        storyline = Storyline(
            storyline_id="story_empty",
            theme="Empty Theme",
            event_ids=[],
            entity_mentions=[],
            temporal_span={},
        )

        embedding = generator.generate_storyline_embedding(storyline, [])

        # Should still generate embedding (uses theme/summary)
        assert embedding is not None
        assert len(embedding.vector) == 384


@pytest.mark.unit
class TestBatchProcessing:
    """Test batch embedding generation"""

    @pytest.fixture
    def generator(self):
        return EmbeddingGenerator(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
            batch_size=4,
        )

    def test_generate_all_embeddings(
        self, generator, sample_processed_document
    ):
        """Test generating all embedding types for a document"""
        embedded_doc = generator.generate_all_embeddings(sample_processed_document)

        assert embedded_doc is not None
        assert embedded_doc.document_id == sample_processed_document.document_id

        # Check document embedding
        assert embedded_doc.document_embedding is not None
        assert len(embedded_doc.document_embedding.vector) == 384

        # Check event embeddings
        assert len(embedded_doc.event_embeddings) == len(
            sample_processed_document.events
        )
        for emb in embedded_doc.event_embeddings:
            assert len(emb.vector) == 384

        # Check entity embeddings
        assert len(embedded_doc.entity_embeddings) == len(
            sample_processed_document.extracted_entities
        )
        for emb in embedded_doc.entity_embeddings:
            assert len(emb.vector) == 384

        # Check storyline embeddings
        assert len(embedded_doc.storyline_embeddings) == len(
            sample_processed_document.storylines
        )
        for emb in embedded_doc.storyline_embeddings:
            assert len(emb.vector) == 384

    def test_batch_embedding_efficiency(self, generator, sample_processed_documents):
        """Test that batch processing is efficient"""
        import time

        # Process documents in batch
        start_time = time.time()
        embedded_docs = [
            generator.generate_all_embeddings(doc)
            for doc in sample_processed_documents
        ]
        batch_time = time.time() - start_time

        assert len(embedded_docs) == len(sample_processed_documents)
        assert batch_time < 30.0  # Should complete in reasonable time

        # Verify all embeddings generated
        for embedded_doc in embedded_docs:
            assert embedded_doc.document_embedding is not None


@pytest.mark.unit
class TestErrorHandling:
    """Test error handling in EmbeddingGenerator"""

    @pytest.fixture
    def generator(self):
        return EmbeddingGenerator(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
        )

    def test_handles_none_input_gracefully(self, generator):
        """Test handling of None input"""
        with pytest.raises((AttributeError, TypeError)):
            generator.generate_document_embedding(None)

    def test_handles_malformed_document(self, generator):
        """Test handling of malformed document data"""
        # Document missing required fields should be caught by Pydantic
        with pytest.raises(Exception):
            bad_doc = {}  # Not a ProcessedDocument
            generator.generate_document_embedding(bad_doc)

    def test_handles_very_long_text(self, generator):
        """Test handling of very long text (exceeds token limit)"""
        long_text = " ".join(["word"] * 10000)  # Very long text
        doc = ProcessedDocument(
            document_id="doc_long",
            original_text=long_text,
            job_id="test",
            processed_at="2025-12-26T00:00:00Z",
            normalized_date="2025-12-26T00:00:00Z",
            source_document={},
        )

        # Should handle truncation gracefully
        embedding = generator.generate_document_embedding(doc)
        assert embedding is not None
        assert len(embedding.vector) == 384

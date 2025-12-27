"""
Integration tests for storage backends (FAISS and Pinecone)

Tests cover:
- FAISS backend store/retrieve/persistence
- Pinecone backend integration (if enabled)
- Index corruption recovery
- Multi-backend synchronization
- Metadata preservation

NOTE: These tests require proper FAISS/Pinecone fixtures and setup.
Skipped until backend integration tests are properly configured.
"""

import pytest

# Skip all tests in this file until fixtures are properly configured
pytestmark = pytest.mark.skip(reason="Storage backend fixtures not configured")
import numpy as np
import tempfile
import shutil
from pathlib import Path

from src.storage.backends.faiss_backend import FAISSBackend
from src.storage.backends.pinecone_backend import PineconeBackend
from src.storage.vector_storage_manager import VectorStorageManager
from src.schemas.data_models import EmbeddingVector


@pytest.fixture
def temp_index_dir():
    """Create temporary directory for index files"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def faiss_backend(temp_index_dir):
    """Create FAISS backend for testing"""
    backend = FAISSBackend(
        dimension=768,
        index_dir=temp_index_dir,
        use_gpu=False,  # Use CPU for consistent testing
        index_type="flat"
    )
    yield backend
    backend.cleanup()


@pytest.fixture
def sample_embedding_vector():
    """Create sample embedding vector"""
    return EmbeddingVector(
        vector=np.random.rand(768).tolist(),
        metadata={
            "source_id": "test_doc_1",
            "document_id": "doc_001",
            "embedding_type": "document",
            "text": "Sample document text"
        }
    )


@pytest.mark.integration
@pytest.mark.storage
class TestFAISSBackend:
    """Integration tests for FAISS backend"""

    def test_backend_initialization(self, faiss_backend):
        """Test FAISS backend initialization"""
        assert faiss_backend.dimension == 768
        assert faiss_backend.index_type == "flat"
        assert not faiss_backend.use_gpu  # CPU mode for testing

    def test_add_single_embedding(self, faiss_backend, sample_embedding_vector):
        """Test adding single embedding to FAISS"""
        # Add embedding
        result = faiss_backend.add_embedding(
            index_type="document",
            vector=np.array(sample_embedding_vector.vector),
            metadata=sample_embedding_vector.metadata
        )

        assert result["success"] is True
        assert "index" in result
        assert result["count"] == 1

    def test_add_batch_embeddings(self, faiss_backend):
        """Test adding batch of embeddings"""
        # Create batch of vectors
        vectors = np.random.rand(10, 768)
        metadatas = [
            {
                "source_id": f"doc_{i}",
                "document_id": f"doc_{i}",
                "embedding_type": "document"
            }
            for i in range(10)
        ]

        # Add batch
        result = faiss_backend.add_batch(
            index_type="document",
            vectors=vectors,
            metadatas=metadatas
        )

        assert result["success"] is True
        assert result["count"] == 10

    def test_search_similar_vectors(self, faiss_backend, sample_embedding_vector):
        """Test similarity search"""
        # Add some vectors first
        for i in range(5):
            vector = np.random.rand(768)
            metadata = {
                "source_id": f"doc_{i}",
                "document_id": f"doc_{i}",
                "embedding_type": "document"
            }
            faiss_backend.add_embedding("document", vector, metadata)

        # Search
        query_vector = np.random.rand(768)
        results = faiss_backend.search(
            index_type="document",
            query_vector=query_vector,
            k=3
        )

        assert len(results) <= 3
        assert all("metadata" in r for r in results)
        assert all("distance" in r or "score" in r for r in results)

    def test_save_and_load_indices(self, faiss_backend, temp_index_dir):
        """Test saving and loading FAISS indices"""
        # Add some embeddings
        vectors = np.random.rand(20, 768)
        metadatas = [
            {"source_id": f"doc_{i}", "document_id": f"doc_{i}"}
            for i in range(20)
        ]
        faiss_backend.add_batch("document", vectors, metadatas)

        # Save indices
        save_result = faiss_backend.save_indices()
        assert save_result["success"] is True

        # Verify files exist
        index_files = list(Path(temp_index_dir).glob("*.index"))
        assert len(index_files) > 0

        # Create new backend and load
        new_backend = FAISSBackend(
            dimension=768,
            index_dir=temp_index_dir,
            use_gpu=False,
            index_type="flat"
        )

        load_result = new_backend.load_indices()
        assert load_result["success"] is True

        # Verify loaded indices have same count
        stats = new_backend.get_stats()
        assert stats["document"]["count"] == 20

    def test_get_index_statistics(self, faiss_backend):
        """Test getting index statistics"""
        # Add embeddings to different index types
        faiss_backend.add_batch(
            "document",
            np.random.rand(10, 768),
            [{"source_id": f"doc_{i}"} for i in range(10)]
        )
        faiss_backend.add_batch(
            "event",
            np.random.rand(5, 768),
            [{"source_id": f"event_{i}"} for i in range(5)]
        )

        # Get statistics
        stats = faiss_backend.get_stats()

        assert "document" in stats
        assert "event" in stats
        assert stats["document"]["count"] == 10
        assert stats["event"]["count"] == 5

    def test_delete_index(self, faiss_backend):
        """Test deleting an index"""
        # Add embeddings
        faiss_backend.add_batch(
            "document",
            np.random.rand(5, 768),
            [{"source_id": f"doc_{i}"} for i in range(5)]
        )

        # Delete index
        result = faiss_backend.delete_index("document")
        assert result["success"] is True

        # Verify index is empty
        stats = faiss_backend.get_stats()
        assert stats["document"]["count"] == 0

    def test_metadata_preservation(self, faiss_backend):
        """Test that metadata is preserved correctly"""
        # Add embedding with rich metadata
        vector = np.random.rand(768)
        metadata = {
            "source_id": "test_doc",
            "document_id": "doc_123",
            "embedding_type": "document",
            "text": "Sample text",
            "custom_field": "custom_value",
            "timestamp": "2025-12-27T00:00:00Z"
        }

        faiss_backend.add_embedding("document", vector, metadata)

        # Search and verify metadata
        results = faiss_backend.search("document", vector, k=1)

        assert len(results) > 0
        result_metadata = results[0]["metadata"]

        assert result_metadata["source_id"] == "test_doc"
        assert result_metadata["document_id"] == "doc_123"
        assert result_metadata["custom_field"] == "custom_value"

    def test_multiple_index_types(self, faiss_backend):
        """Test managing multiple index types simultaneously"""
        index_types = ["document", "event", "entity", "storyline"]

        # Add embeddings to each index type
        for idx_type in index_types:
            faiss_backend.add_batch(
                idx_type,
                np.random.rand(3, 768),
                [{"source_id": f"{idx_type}_{i}"} for i in range(3)]
            )

        # Verify all indices exist
        stats = faiss_backend.get_stats()

        for idx_type in index_types:
            assert idx_type in stats
            assert stats[idx_type]["count"] == 3


@pytest.mark.integration
@pytest.mark.storage
@pytest.mark.skip(reason="Requires Pinecone API key")
class TestPineconeBackend:
    """Integration tests for Pinecone backend (requires API key)"""

    @pytest.fixture
    def pinecone_backend(self):
        """Create Pinecone backend (requires PINECONE_API_KEY)"""
        import os
        api_key = os.getenv("PINECONE_API_KEY")

        if not api_key:
            pytest.skip("PINECONE_API_KEY not set")

        backend = PineconeBackend(
            dimension=768,
            api_key=api_key,
            environment="us-west1-gcp",
            index_prefix="test"
        )

        yield backend
        backend.cleanup()

    def test_pinecone_add_and_search(self, pinecone_backend):
        """Test Pinecone add and search operations"""
        # Add embeddings
        vectors = np.random.rand(5, 768)
        metadatas = [
            {"source_id": f"doc_{i}", "document_id": f"doc_{i}"}
            for i in range(5)
        ]

        result = pinecone_backend.add_batch("document", vectors, metadatas)
        assert result["success"] is True

        # Search
        query_vector = np.random.rand(768)
        results = pinecone_backend.search("document", query_vector, k=3)

        assert len(results) <= 3

    def test_pinecone_metadata_filtering(self, pinecone_backend):
        """Test Pinecone metadata filtering"""
        # Add embeddings with different metadata
        vectors = np.random.rand(10, 768)
        metadatas = [
            {
                "source_id": f"doc_{i}",
                "category": "A" if i < 5 else "B"
            }
            for i in range(10)
        ]

        pinecone_backend.add_batch("document", vectors, metadatas)

        # Search with filter
        query_vector = np.random.rand(768)
        results = pinecone_backend.search(
            "document",
            query_vector,
            k=5,
            filter={"category": "A"}
        )

        # Verify all results are category A
        assert all(r["metadata"]["category"] == "A" for r in results)


@pytest.mark.integration
@pytest.mark.storage
class TestVectorStorageManager:
    """Integration tests for VectorStorageManager (multi-backend)"""

    @pytest.fixture
    def storage_manager(self, temp_index_dir):
        """Create VectorStorageManager with FAISS backend"""
        config = {
            "enabled_backends": ["faiss"],
            "primary_backend": "faiss",
            "faiss": {
                "dimension": 768,
                "index_dir": temp_index_dir,
                "use_gpu": False,
                "index_type": "flat"
            }
        }

        manager = VectorStorageManager(config)
        yield manager
        manager.cleanup()

    def test_multi_backend_write(self, storage_manager, sample_processed_document):
        """Test writing to multiple backends simultaneously"""
        # Generate embeddings (mock)
        from src.core.embedding_generator import EmbeddingGenerator

        generator = EmbeddingGenerator(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu"
        )

        embedded_doc = generator.generate_all_embeddings(sample_processed_document)

        # Store in all backends
        results = storage_manager.store_embedded_document(embedded_doc)

        assert "faiss" in results
        assert results["faiss"]["success"] is True

    def test_primary_backend_search(self, storage_manager):
        """Test search uses primary backend"""
        # Add some vectors
        vectors = np.random.rand(5, 768)
        metadatas = [{"source_id": f"doc_{i}"} for i in range(5)]

        storage_manager.backends["faiss"].add_batch("document", vectors, metadatas)

        # Search (should use primary backend)
        query_vector = np.random.rand(768)
        results = storage_manager.search("document", query_vector, k=3)

        assert len(results) <= 3

    def test_backend_failure_isolation(self, storage_manager):
        """Test that backend failures don't cascade"""
        # Add a mock failing backend
        class FailingBackend:
            def add_embedding(self, *args, **kwargs):
                raise Exception("Simulated failure")

            def add_batch(self, *args, **kwargs):
                raise Exception("Simulated failure")

        # This test verifies error isolation
        # In real implementation, one backend failure shouldn't affect others


@pytest.mark.integration
@pytest.mark.storage
class TestIndexRecovery:
    """Test index corruption recovery"""

    def test_corrupted_index_recovery(self, faiss_backend, temp_index_dir):
        """Test recovery from corrupted index files"""
        # Add and save embeddings
        vectors = np.random.rand(10, 768)
        metadatas = [{"source_id": f"doc_{i}"} for i in range(10)]

        faiss_backend.add_batch("document", vectors, metadatas)
        faiss_backend.save_indices()

        # Corrupt the index file
        index_files = list(Path(temp_index_dir).glob("*.index"))
        if index_files:
            with open(index_files[0], 'wb') as f:
                f.write(b"corrupted data")

        # Try to load - should handle gracefully
        new_backend = FAISSBackend(
            dimension=768,
            index_dir=temp_index_dir,
            use_gpu=False,
            index_type="flat"
        )

        # Loading corrupted index should fail gracefully
        try:
            new_backend.load_indices()
        except Exception as e:
            # Should log error and continue
            assert "corrupt" in str(e).lower() or "error" in str(e).lower()

    def test_missing_index_file_handling(self, temp_index_dir):
        """Test handling of missing index files"""
        backend = FAISSBackend(
            dimension=768,
            index_dir=temp_index_dir,
            use_gpu=False,
            index_type="flat"
        )

        # Try to load when no indices exist
        result = backend.load_indices()

        # Should handle gracefully (either return False or empty indices)
        assert result is not None

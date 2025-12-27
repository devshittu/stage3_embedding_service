"""
Shared pytest fixtures for Stage 3 Embedding Service tests.

This module provides reusable fixtures for testing all components:
- Mock Redis clients
- Sample ProcessedDocuments
- Mock embedding generators
- Mock storage backends
- Test configuration
"""

import os
import tempfile
import shutil
from typing import Dict, List, Any
from datetime import datetime
from pathlib import Path

import pytest
import redis
from unittest.mock import Mock, MagicMock
import numpy as np

from src.schemas.data_models import (
    ProcessedDocument,
    Event,
    Entity,
    Storyline,
    EventArgument,
    EventLinkage,
    EmbeddingVector,
    SOATriplet,
    Stage1Document,
    ProcessingMetadata,
)


# ============================================================================
# Session-scoped fixtures (setup once per test session)
# ============================================================================

@pytest.fixture(scope="session")
def test_data_dir():
    """Create temporary directory for test data"""
    temp_dir = tempfile.mkdtemp(prefix="stage3_test_")
    yield Path(temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture(scope="session")
def test_config():
    """Test configuration"""
    return {
        "embedding": {
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",  # Smaller model for tests
            "device": "cpu",  # Force CPU for tests
            "batch_size": 4,
            "normalize_embeddings": True,
        },
        "storage": {
            "enabled_backends": ["faiss"],
            "primary_backend": "faiss",
            "faiss": {
                "storage_dir": "test_indices",
                "use_gpu": False,
                "index_type": "flat",
            },
        },
        "batch": {
            "default_batch_size": 10,
            "worker_prefetch_multiplier": 1,
        },
        "job_lifecycle": {
            "enable_job_queue": True,
            "max_concurrent_jobs": 1,
            "enable_checkpoints": True,
            "checkpoint_interval": 5,
        },
    }


# ============================================================================
# Function-scoped fixtures (fresh instance per test)
# ============================================================================

@pytest.fixture
def mock_redis():
    """Mock Redis client"""
    mock_client = MagicMock(spec=redis.Redis)

    # In-memory store for testing
    _store = {}
    _sets = {}
    _lists = {}

    def get(key):
        return _store.get(key)

    def set(key, value, ex=None):
        _store[key] = value
        return True

    def setex(key, time, value):
        """Set with expiration (used by JobManager)"""
        _store[key] = value
        return True

    def delete(*keys):
        for key in keys:
            _store.pop(key, None)
            _sets.pop(key, None)
            _lists.pop(key, None)
        return len(keys)

    def sadd(key, *values):
        import builtins
        if key not in _sets:
            _sets[key] = builtins.set()
        _sets[key].update(values)
        return len(values)

    def smembers(key):
        import builtins
        return _sets.get(key, builtins.set())

    def sismember(key, value):
        import builtins
        return value in _sets.get(key, builtins.set())

    def srem(key, *values):
        """Remove from set"""
        if key in _sets:
            for value in values:
                _sets[key].discard(value)
            return len(values)
        return 0

    def lpush(key, *values):
        if key not in _lists:
            _lists[key] = []
        _lists[key].extend(reversed(values))
        return len(_lists[key])

    def rpush(key, *values):
        """Right push to list"""
        if key not in _lists:
            _lists[key] = []
        _lists[key].extend(values)
        return len(_lists[key])

    def lpop(key):
        """Left pop from list"""
        if key in _lists and _lists[key]:
            return _lists[key].pop(0)
        return None

    def rpop(key):
        if key in _lists and _lists[key]:
            return _lists[key].pop()
        return None

    def lrem(key, count, value):
        """Remove from list"""
        if key in _lists:
            try:
                while value in _lists[key]:
                    _lists[key].remove(value)
                return 1
            except ValueError:
                return 0
        return 0

    def llen(key):
        return len(_lists.get(key, []))

    def keys(pattern):
        """Get keys matching pattern"""
        import fnmatch
        pattern_str = pattern if isinstance(pattern, str) else pattern.decode('utf-8')
        pattern_str = pattern_str.replace('*', '.*')
        import re
        regex = re.compile(pattern_str)
        matching = [k for k in _store.keys() if regex.match(k)]
        return matching

    def expire(key, time):
        """Set expiration (no-op in mock)"""
        return True

    def ping():
        return True

    def exists(key):
        return key in _store or key in _sets or key in _lists

    mock_client.get.side_effect = get
    mock_client.set.side_effect = set
    mock_client.setex.side_effect = setex
    mock_client.delete.side_effect = delete
    mock_client.sadd.side_effect = sadd
    mock_client.smembers.side_effect = smembers
    mock_client.sismember.side_effect = sismember
    mock_client.srem.side_effect = srem
    mock_client.lpush.side_effect = lpush
    mock_client.rpush.side_effect = rpush
    mock_client.lpop.side_effect = lpop
    mock_client.rpop.side_effect = rpop
    mock_client.lrem.side_effect = lrem
    mock_client.llen.side_effect = llen
    mock_client.keys.side_effect = keys
    mock_client.expire.side_effect = expire
    mock_client.ping.side_effect = ping
    mock_client.exists.side_effect = exists

    # Add reference to internal stores for test verification
    mock_client._store = _store
    mock_client._sets = _sets
    mock_client._lists = _lists

    return mock_client


@pytest.fixture
def sample_entity():
    """Create a sample Entity"""
    return Entity(
        text="UK Government",
        type="ORG",
        start_char=0,
        end_char=13,
        confidence=0.95,
        context="The UK Government announced new AI regulations yesterday.",
        entity_id="ent_001",
    )


@pytest.fixture
def sample_event():
    """Create a sample Event"""
    return Event(
        event_id="evt_001",
        event_type="policy_announcement",
        trigger={
            "text": "announced",
            "start": 50,
            "end": 59,
            "lemma": "announce"
        },
        arguments=[
            EventArgument(
                argument_role="agent",
                entity={"text": "UK Government", "entity_type": "ORG"},
                confidence=0.95,
            ),
            EventArgument(
                argument_role="time",
                entity={"text": "yesterday", "entity_type": "DATE"},
                confidence=0.90,
            ),
        ],
        metadata={
            "sentence": "The UK Government announced new AI regulations yesterday.",
            "sentence_start": 0,
            "sentence_end": 57,
            "confidence": 0.88,
            "sentiment": "neutral",
            "causality": "Policy follows pilot program",
        },
        domain="politics",
    )


@pytest.fixture
def sample_storyline():
    """Create a sample Storyline"""
    return Storyline(
        storyline_id="story_001",
        event_ids=["evt_001", "evt_002"],
        primary_entities=["UK Government", "EU Commission"],
        domain="politics",
        temporal_span=["2025-12-01T00:00:00Z", "2025-12-26T00:00:00Z"],
        storyline_summary="Government bodies announce AI regulations",
        key_events=["evt_001", "evt_002"],
    )


@pytest.fixture
def sample_processed_document(sample_event, sample_entity, sample_storyline):
    """Create a sample ProcessedDocument"""
    from src.schemas.data_models import Stage1Document, ProcessingMetadata

    return ProcessedDocument(
        document_id="doc_test_001",
        job_id="job_test_batch",
        processed_at=datetime.utcnow().isoformat(),
        normalized_date="2025-12-26T00:00:00Z",
        original_text="The UK Government announced new AI regulations yesterday. This follows a pilot program.",
        source_document=Stage1Document(
            document_id="doc_test_001",
            version="1.0",
            cleaned_text="The UK Government announced new AI regulations yesterday. This follows a pilot program.",
            cleaned_title="AI Regulations Announced",
            cleaned_publication_date="2025-12-26T00:00:00Z",
        ),
        processing_metadata=ProcessingMetadata(
            processing_time_ms=1234.56,
            entities_count=1,
            events_count=1,
            soa_triplets_count=1,
        ),
        extracted_entities=[sample_entity],
        events=[sample_event],
        event_linkages=[
            EventLinkage(
                source_event_id="evt_001",
                target_event_id="evt_002",
                link_type="causality",
                similarity_score=0.85,
                semantic_similarity=0.80,
                entity_overlap=0.75,
                temporal_proximity=0.90,
                domain_similarity=0.95,
            )
        ],
        storylines=[sample_storyline],
        extracted_soa_triplets=[
            SOATriplet(
                subject={"text": "UK Government", "type": "ORG", "start": 0, "end": 13},
                action={"text": "announced", "lemma": "announce", "start": 14, "end": 23},
                object={"text": "AI regulations", "type": "POLICY", "start": 24, "end": 38},
                confidence=0.90,
                sentence="The UK Government announced AI regulations yesterday.",
            )
        ],
    )


@pytest.fixture
def sample_processed_documents(sample_entity, sample_event, sample_storyline):
    """Create multiple sample ProcessedDocuments for batch testing"""
    from src.schemas.data_models import Stage1Document, ProcessingMetadata

    documents = []
    for i in range(5):
        # Create new Stage1Document with unique ID
        source_doc = Stage1Document(
            document_id=f"doc_test_{i:03d}",
            version="1.0",
            cleaned_text=f"The UK Government announced new AI regulations yesterday. This follows a pilot program. Document {i}.",
            cleaned_title=f"AI Regulations Announced - Document {i}",
            cleaned_publication_date="2025-12-26T00:00:00Z",
        )

        # Create new ProcessedDocument
        doc = ProcessedDocument(
            document_id=f"doc_test_{i:03d}",
            job_id="job_test_batch",
            processed_at=datetime.utcnow().isoformat(),
            normalized_date="2025-12-26T00:00:00Z",
            original_text=f"The UK Government announced new AI regulations yesterday. This follows a pilot program. Document {i}.",
            source_document=source_doc,
            processing_metadata=ProcessingMetadata(
                processing_time_ms=1234.56,
                entities_count=1,
                events_count=1,
                soa_triplets_count=1,
            ),
            extracted_entities=[sample_entity],
            events=[sample_event],
            event_linkages=[
                EventLinkage(
                    source_event_id="evt_001",
                    target_event_id="evt_002",
                    link_type="causality",
                    similarity_score=0.85,
                    semantic_similarity=0.80,
                    entity_overlap=0.75,
                    temporal_proximity=0.90,
                    domain_similarity=0.95,
                )
            ],
            storylines=[sample_storyline],
            extracted_soa_triplets=[
                SOATriplet(
                    subject={"text": "UK Government", "type": "ORG", "start": 0, "end": 13},
                    action={"text": "announced", "lemma": "announce", "start": 14, "end": 23},
                    object={"text": "AI regulations", "type": "POLICY", "start": 24, "end": 38},
                    confidence=0.90,
                    sentence="The UK Government announced AI regulations yesterday.",
                )
            ],
        )
        documents.append(doc)
    return documents


@pytest.fixture
def sample_embedding_vector():
    """Create a sample embedding vector (768D)"""
    return EmbeddingVector(
        vector=np.random.rand(768).tolist(),
        source_id="doc_test_001",
        embedding_type="document",
        metadata={
            "document_id": "doc_test_001",
            "model": "all-mpnet-base-v2",
            "created_at": datetime.utcnow().isoformat(),
        },
    )


@pytest.fixture
def mock_embedding_generator():
    """Mock EmbeddingGenerator for testing"""
    mock_gen = Mock()

    # Mock embedding generation methods
    def generate_embedding(dimension=768):
        return np.random.rand(dimension).astype(np.float32)

    mock_gen.embedding_dimension = 768
    mock_gen.device = "cpu"
    mock_gen.model_name = "test-model"

    # Mock methods that return embeddings
    mock_gen.encode.return_value = generate_embedding()
    mock_gen.generate_document_embedding.return_value = Mock(
        document_id="doc_test_001",
        vector=generate_embedding().tolist(),
    )

    return mock_gen


@pytest.fixture
def mock_vector_storage():
    """Mock vector storage backend"""
    mock_storage = Mock()

    # In-memory index simulation
    _indices = {
        "documents": [],
        "events": [],
        "entities": [],
        "storylines": [],
    }

    def insert_vectors(index_name, vectors, metadata=None):
        if index_name in _indices:
            _indices[index_name].extend(vectors)
            return {"success": True, "inserted": len(vectors)}
        return {"success": False, "error": "Invalid index"}

    def search(index_name, query_vector, top_k=10):
        if index_name in _indices:
            # Mock search results
            return [
                {"id": i, "score": 0.95 - (i * 0.05), "metadata": {}}
                for i in range(min(top_k, len(_indices[index_name])))
            ]
        return []

    mock_storage.insert_vectors.side_effect = insert_vectors
    mock_storage.search.side_effect = search
    mock_storage.get_index_stats.return_value = {
        "total_vectors": sum(len(idx) for idx in _indices.values()),
        "indices": _indices,
    }

    # Add reference to internal store
    mock_storage._indices = _indices

    return mock_storage


@pytest.fixture
def temp_faiss_dir(test_data_dir):
    """Temporary directory for FAISS indices"""
    faiss_dir = test_data_dir / "faiss_indices"
    faiss_dir.mkdir(exist_ok=True)
    yield faiss_dir
    # Cleanup handled by test_data_dir fixture


@pytest.fixture
def clean_redis_keys(mock_redis):
    """Cleanup Redis keys after each test"""
    yield mock_redis
    # Clear all test data
    mock_redis._store.clear()
    mock_redis._sets.clear()
    mock_redis._lists.clear()


# ============================================================================
# Auto-use fixtures (automatically applied to all tests)
# ============================================================================

@pytest.fixture(autouse=True)
def setup_test_environment(monkeypatch):
    """Setup test environment variables"""
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")  # Force CPU for tests
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent.parent))


# ============================================================================
# Parametrized fixtures for testing multiple scenarios
# ============================================================================

@pytest.fixture(params=["flat", "ivf", "hnsw"])
def faiss_index_type(request):
    """Parametrize FAISS index types"""
    return request.param


@pytest.fixture(params=[1, 5, 10, 50])
def batch_sizes(request):
    """Parametrize batch sizes for testing"""
    return request.param


@pytest.fixture(params=["document", "event", "entity", "storyline"])
def embedding_types(request):
    """Parametrize embedding types"""
    return request.param

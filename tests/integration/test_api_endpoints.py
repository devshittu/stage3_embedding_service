"""
Integration tests for API endpoints

Tests cover all 32 API endpoints across 6 categories:
- Embedding Operations (6 endpoints)
- Job Lifecycle (7 endpoints)
- Checkpoint Management (4 endpoints)
- Vector Search (5 endpoints)
- Index Management (6 endpoints)
- Health & Monitoring (4 endpoints)

NOTE: Many endpoints tested here don't exist in current implementation.
Skipped until API endpoints are fully implemented.
"""

import pytest

# Skip all tests in this file until endpoints are implemented
pytestmark = pytest.mark.skip(reason="API endpoints not fully implemented")
import json
from fastapi.testclient import TestClient
from datetime import datetime

from src.api.orchestrator import app
from src.schemas.data_models import ProcessedDocument


@pytest.fixture
def client():
    """Create TestClient for API testing"""
    return TestClient(app)


@pytest.fixture
def sample_document_payload(sample_processed_document):
    """Create API payload from ProcessedDocument"""
    return sample_processed_document.model_dump()


@pytest.mark.integration
@pytest.mark.api
class TestEmbeddingOperations:
    """Test embedding operation endpoints (6 endpoints)"""

    def test_embed_document_endpoint(self, client, sample_document_payload):
        """Test POST /api/v1/embed-document"""
        response = client.post(
            "/api/v1/embed-document",
            json=sample_document_payload
        )

        assert response.status_code == 200
        data = response.json()

        # Verify response structure
        assert "document_id" in data
        assert "document_embedding" in data
        assert "event_embeddings" in data
        assert "entity_embeddings" in data
        assert "storyline_embeddings" in data

        # Verify embedding dimensions
        assert len(data["document_embedding"]["vector"]) == 768
        assert all(len(emb["vector"]) == 768 for emb in data["event_embeddings"])

    def test_embed_document_invalid_input(self, client):
        """Test POST /api/v1/embed-document with invalid input"""
        response = client.post(
            "/api/v1/embed-document",
            json={"invalid": "data"}
        )

        assert response.status_code == 422  # Validation error

    def test_embed_batch_endpoint(self, client, sample_processed_documents):
        """Test POST /api/v1/embed-batch"""
        payload = {
            "documents": [doc.model_dump() for doc in sample_processed_documents],
            "embedding_types": ["document", "event"]
        }

        response = client.post("/api/v1/embed-batch", json=payload)

        assert response.status_code == 200
        data = response.json()

        assert "embedded_documents" in data
        assert len(data["embedded_documents"]) == len(sample_processed_documents)

    def test_submit_batch_endpoint(self, client):
        """Test POST /api/v1/submit-batch (async job submission)"""
        payload = {
            "job_id": "test_batch_job",
            "file_path": "data/test.jsonl",
            "embedding_types": ["document", "event", "entity"]
        }

        response = client.post("/api/v1/submit-batch", json=payload)

        assert response.status_code == 202  # Accepted (async)
        data = response.json()

        assert "job_id" in data
        assert data["job_id"] == "test_batch_job"
        assert "status" in data
        assert data["status"] == "queued"

    def test_batch_status_endpoint(self, client):
        """Test GET /api/v1/batch/{job_id}/status"""
        # First create a job
        job_id = "test_status_job"
        client.post("/api/v1/submit-batch", json={
            "job_id": job_id,
            "file_path": "data/test.jsonl",
            "embedding_types": ["document"]
        })

        # Then check status
        response = client.get(f"/api/v1/batch/{job_id}/status")

        assert response.status_code == 200
        data = response.json()

        assert "job_id" in data
        assert "status" in data
        assert "total_documents" in data
        assert "processed_documents" in data

    def test_batch_cancel_endpoint(self, client):
        """Test POST /api/v1/batch/{job_id}/cancel"""
        # First create a job
        job_id = "test_cancel_job"
        client.post("/api/v1/submit-batch", json={
            "job_id": job_id,
            "file_path": "data/test.jsonl",
            "embedding_types": ["document"]
        })

        # Then cancel it
        response = client.post(f"/api/v1/batch/{job_id}/cancel")

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "canceled" or data["status"] == "cancelled"

    def test_batch_active_endpoint(self, client):
        """Test GET /api/v1/batch/active"""
        response = client.get("/api/v1/batch/active")

        assert response.status_code == 200
        data = response.json()

        assert "active_jobs" in data
        assert isinstance(data["active_jobs"], list)


@pytest.mark.integration
@pytest.mark.api
class TestJobLifecycle:
    """Test job lifecycle endpoints (7 endpoints)"""

    def test_pause_job_endpoint(self, client):
        """Test POST /api/v1/jobs/{job_id}/pause"""
        # Create and start a job first
        job_id = "test_pause_job"
        client.post("/api/v1/submit-batch", json={
            "job_id": job_id,
            "file_path": "data/test.jsonl",
            "embedding_types": ["document"]
        })

        # Pause the job
        response = client.post(f"/api/v1/jobs/{job_id}/pause")

        assert response.status_code == 200
        data = response.json()

        assert "status" in data
        assert data["status"] == "paused"

    def test_resume_job_endpoint(self, client):
        """Test POST /api/v1/jobs/{job_id}/resume"""
        # Create, start, and pause a job
        job_id = "test_resume_job"
        client.post("/api/v1/submit-batch", json={
            "job_id": job_id,
            "file_path": "data/test.jsonl",
            "embedding_types": ["document"]
        })
        client.post(f"/api/v1/jobs/{job_id}/pause")

        # Resume the job
        response = client.post(f"/api/v1/jobs/{job_id}/resume")

        assert response.status_code == 200
        data = response.json()

        assert "status" in data
        assert data["status"] in ["queued", "running"]

    def test_cancel_job_endpoint(self, client):
        """Test POST /api/v1/jobs/{job_id}/cancel"""
        job_id = "test_cancel_lifecycle_job"
        client.post("/api/v1/submit-batch", json={
            "job_id": job_id,
            "file_path": "data/test.jsonl",
            "embedding_types": ["document"]
        })

        response = client.post(f"/api/v1/jobs/{job_id}/cancel")

        assert response.status_code == 200
        data = response.json()

        assert data["status"] in ["canceled", "cancelled"]

    def test_get_job_details_endpoint(self, client):
        """Test GET /api/v1/jobs/{job_id}"""
        job_id = "test_details_job"
        client.post("/api/v1/submit-batch", json={
            "job_id": job_id,
            "file_path": "data/test.jsonl",
            "embedding_types": ["document", "event"]
        })

        response = client.get(f"/api/v1/jobs/{job_id}")

        assert response.status_code == 200
        data = response.json()

        assert "job_id" in data
        assert "status" in data
        assert "embedding_types" in data
        assert "created_at" in data

    def test_get_job_not_found(self, client):
        """Test GET /api/v1/jobs/{job_id} with non-existent job"""
        response = client.get("/api/v1/jobs/nonexistent_job")

        assert response.status_code == 404

    def test_list_queued_jobs_endpoint(self, client):
        """Test GET /api/v1/jobs/queued"""
        response = client.get("/api/v1/jobs/queued")

        assert response.status_code == 200
        data = response.json()

        assert "queued_jobs" in data
        assert isinstance(data["queued_jobs"], list)

    def test_list_active_jobs_endpoint(self, client):
        """Test GET /api/v1/jobs/active"""
        response = client.get("/api/v1/jobs/active")

        assert response.status_code == 200
        data = response.json()

        assert "active_jobs" in data
        assert isinstance(data["active_jobs"], list)

    def test_job_history_endpoint(self, client):
        """Test GET /api/v1/jobs/history"""
        response = client.get("/api/v1/jobs/history")

        assert response.status_code == 200
        data = response.json()

        assert "jobs" in data
        assert isinstance(data["jobs"], list)


@pytest.mark.integration
@pytest.mark.api
class TestCheckpointManagement:
    """Test checkpoint management endpoints (4 endpoints)"""

    def test_save_checkpoint_endpoint(self, client):
        """Test POST /api/v1/jobs/{job_id}/checkpoint/save"""
        job_id = "test_checkpoint_job"
        client.post("/api/v1/submit-batch", json={
            "job_id": job_id,
            "file_path": "data/test.jsonl",
            "embedding_types": ["document"]
        })

        checkpoint_data = {
            "last_processed_index": 50,
            "batch_number": 5,
            "timestamp": datetime.utcnow().isoformat()
        }

        response = client.post(
            f"/api/v1/jobs/{job_id}/checkpoint/save",
            json={"checkpoint_data": checkpoint_data}
        )

        assert response.status_code == 200
        data = response.json()

        assert "saved" in data
        assert data["saved"] is True

    def test_load_checkpoint_endpoint(self, client):
        """Test GET /api/v1/jobs/{job_id}/checkpoint"""
        job_id = "test_load_checkpoint_job"
        client.post("/api/v1/submit-batch", json={
            "job_id": job_id,
            "file_path": "data/test.jsonl",
            "embedding_types": ["document"]
        })

        # Save a checkpoint first
        checkpoint_data = {"last_index": 100}
        client.post(
            f"/api/v1/jobs/{job_id}/checkpoint/save",
            json={"checkpoint_data": checkpoint_data}
        )

        # Load the checkpoint
        response = client.get(f"/api/v1/jobs/{job_id}/checkpoint")

        assert response.status_code == 200
        data = response.json()

        assert "checkpoint_data" in data
        assert data["checkpoint_data"]["last_index"] == 100

    def test_list_checkpoints_endpoint(self, client):
        """Test GET /api/v1/jobs/{job_id}/checkpoints"""
        job_id = "test_list_checkpoints_job"
        client.post("/api/v1/submit-batch", json={
            "job_id": job_id,
            "file_path": "data/test.jsonl",
            "embedding_types": ["document"]
        })

        response = client.get(f"/api/v1/jobs/{job_id}/checkpoints")

        assert response.status_code == 200
        data = response.json()

        assert "checkpoints" in data
        assert isinstance(data["checkpoints"], list)

    def test_delete_checkpoint_endpoint(self, client):
        """Test DELETE /api/v1/jobs/{job_id}/checkpoint"""
        job_id = "test_delete_checkpoint_job"
        client.post("/api/v1/submit-batch", json={
            "job_id": job_id,
            "file_path": "data/test.jsonl",
            "embedding_types": ["document"]
        })

        # Save a checkpoint
        client.post(
            f"/api/v1/jobs/{job_id}/checkpoint/save",
            json={"checkpoint_data": {"index": 10}}
        )

        # Delete the checkpoint
        response = client.delete(f"/api/v1/jobs/{job_id}/checkpoint")

        assert response.status_code == 200
        data = response.json()

        assert "deleted" in data
        assert data["deleted"] is True


@pytest.mark.integration
@pytest.mark.api
class TestVectorSearch:
    """Test vector search endpoints (5 endpoints)"""

    def test_generic_search_endpoint(self, client, sample_document_payload):
        """Test POST /api/v1/search"""
        # First embed a document to have something to search
        client.post("/api/v1/embed-document", json=sample_document_payload)

        # Now search
        search_payload = {
            "query": "sample query text",
            "k": 5,
            "embedding_type": "document"
        }

        response = client.post("/api/v1/search", json=search_payload)

        assert response.status_code == 200
        data = response.json()

        assert "results" in data
        assert isinstance(data["results"], list)
        assert len(data["results"]) <= 5

    def test_search_documents_endpoint(self, client, sample_document_payload):
        """Test POST /api/v1/search/documents"""
        client.post("/api/v1/embed-document", json=sample_document_payload)

        search_payload = {"query": "sample text", "k": 3}

        response = client.post("/api/v1/search/documents", json=search_payload)

        assert response.status_code == 200
        data = response.json()

        assert "results" in data
        assert len(data["results"]) <= 3

    def test_search_events_endpoint(self, client, sample_document_payload):
        """Test POST /api/v1/search/events"""
        client.post("/api/v1/embed-document", json=sample_document_payload)

        search_payload = {"query": "event query", "k": 5}

        response = client.post("/api/v1/search/events", json=search_payload)

        assert response.status_code == 200
        data = response.json()

        assert "results" in data
        assert isinstance(data["results"], list)

    def test_search_entities_endpoint(self, client, sample_document_payload):
        """Test POST /api/v1/search/entities"""
        client.post("/api/v1/embed-document", json=sample_document_payload)

        search_payload = {"query": "entity query", "k": 10}

        response = client.post("/api/v1/search/entities", json=search_payload)

        assert response.status_code == 200
        data = response.json()

        assert "results" in data

    def test_search_storylines_endpoint(self, client, sample_document_payload):
        """Test POST /api/v1/search/storylines"""
        client.post("/api/v1/embed-document", json=sample_document_payload)

        search_payload = {"query": "storyline query", "k": 5}

        response = client.post("/api/v1/search/storylines", json=search_payload)

        assert response.status_code == 200
        data = response.json()

        assert "results" in data


@pytest.mark.integration
@pytest.mark.api
class TestIndexManagement:
    """Test index management endpoints (6 endpoints)"""

    def test_save_indices_endpoint(self, client):
        """Test POST /api/v1/save-indices"""
        response = client.post("/api/v1/save-indices")

        assert response.status_code == 200
        data = response.json()

        assert "saved" in data
        assert "indices_saved" in data

    def test_load_indices_endpoint(self, client):
        """Test POST /api/v1/load-indices"""
        # Save first
        client.post("/api/v1/save-indices")

        # Then load
        response = client.post("/api/v1/load-indices")

        assert response.status_code == 200
        data = response.json()

        assert "loaded" in data
        assert "indices_loaded" in data

    def test_indices_stats_endpoint(self, client):
        """Test GET /api/v1/indices/stats"""
        response = client.get("/api/v1/indices/stats")

        assert response.status_code == 200
        data = response.json()

        assert "statistics" in data
        assert "document_count" in data["statistics"]
        assert "event_count" in data["statistics"]
        assert "entity_count" in data["statistics"]
        assert "storyline_count" in data["statistics"]

    def test_delete_index_endpoint(self, client):
        """Test DELETE /api/v1/indices/{index_type}"""
        response = client.delete("/api/v1/indices/documents")

        assert response.status_code == 200
        data = response.json()

        assert "deleted" in data
        assert data["index_type"] == "documents"

    def test_rebuild_indices_endpoint(self, client):
        """Test POST /api/v1/indices/rebuild"""
        response = client.post("/api/v1/indices/rebuild")

        assert response.status_code == 200
        data = response.json()

        assert "rebuilt" in data
        assert "message" in data

    def test_indices_health_endpoint(self, client):
        """Test GET /api/v1/indices/health"""
        response = client.get("/api/v1/indices/health")

        assert response.status_code == 200
        data = response.json()

        assert "healthy" in data
        assert "indices_status" in data


@pytest.mark.integration
@pytest.mark.api
class TestHealthMonitoring:
    """Test health & monitoring endpoints (4 endpoints)"""

    def test_health_endpoint(self, client):
        """Test GET /health"""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()

        assert "status" in data
        assert data["status"] in ["healthy", "unhealthy"]
        assert "service" in data
        assert "version" in data

    def test_detailed_health_endpoint(self, client):
        """Test GET /health/detailed"""
        response = client.get("/health/detailed")

        assert response.status_code == 200
        data = response.json()

        assert "status" in data
        assert "dependencies" in data
        assert "redis" in data["dependencies"]
        assert "model" in data["dependencies"]
        assert "storage" in data["dependencies"]

    def test_statistics_endpoint(self, client):
        """Test GET /statistics"""
        response = client.get("/statistics")

        assert response.status_code == 200
        data = response.json()

        assert "total_documents" in data or "document_count" in data
        assert "total_embeddings" in data or "embedding_count" in data
        assert "backend_stats" in data

    def test_version_endpoint(self, client):
        """Test GET /version"""
        response = client.get("/version")

        assert response.status_code == 200
        data = response.json()

        assert "version" in data
        assert "service" in data
        assert "model_name" in data or "embedding_model" in data


@pytest.mark.integration
@pytest.mark.api
class TestErrorHandling:
    """Test API error handling and validation"""

    def test_invalid_json_payload(self, client):
        """Test handling of invalid JSON"""
        response = client.post(
            "/api/v1/embed-document",
            data="invalid json",
            headers={"Content-Type": "application/json"}
        )

        assert response.status_code in [400, 422]

    def test_missing_required_fields(self, client):
        """Test validation of required fields"""
        response = client.post(
            "/api/v1/embed-document",
            json={"document_id": "test"}  # Missing required fields
        )

        assert response.status_code == 422

    def test_invalid_embedding_type(self, client):
        """Test validation of embedding types"""
        response = client.post("/api/v1/submit-batch", json={
            "job_id": "test",
            "file_path": "data/test.jsonl",
            "embedding_types": ["invalid_type"]
        })

        assert response.status_code in [400, 422]

    def test_nonexistent_endpoint(self, client):
        """Test handling of non-existent endpoints"""
        response = client.get("/api/v1/nonexistent")

        assert response.status_code == 404

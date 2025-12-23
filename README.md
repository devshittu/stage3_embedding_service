# Stage 3: Embedding Generation Service

**Version:** 1.0.0
**Last Updated:** December 15, 2025

## Overview

The Stage 3 Embedding Generation Service is a high-performance, production-ready microservice within the Sequential Storytelling Pipeline that transforms structured NLP outputs from Stage 2 into high-dimensional vector embeddings (768D) for downstream clustering and graph construction.

### Key Features

- **Multi-Level Embeddings**: Generates embeddings for documents, events, entities, and storylines
- **GPU-Accelerated**: Optimized for NVIDIA RTX A4000 with 16GB VRAM
- **Dual Storage Backends**: FAISS (local) and Pinecone (cloud) support
- **Batch Processing**: Celery-based distributed processing for large-scale operations
- **RESTful API**: FastAPI-based interface with OpenAPI documentation
- **Event-Driven**: Consumes from Redis Streams, Kafka, or webhooks
- **Production-Ready**: Docker Compose deployment with health checks and monitoring

## Position in Pipeline

```
Stage 2 (NLP Processing)  →  Stage 3 (Embedding Generation)  →  Stage 4 (Clustering)
   ↓ ProcessedDocument         ↓ EmbeddedDocument                 ↓ Clustered Storylines
```

**Input**: ProcessedDocument JSON objects with events, entities, relationships, and storylines
**Output**: 768D embedding vectors stored in FAISS/Pinecone indices
**Hardware**: AMD Threadripper (48 cores), 160GB RAM, RTX A4000 GPU

## Quick Start

### Prerequisites

- Docker Engine 29.1.2+
- Docker Compose 5.0.0+
- NVIDIA GPU with 8GB+ VRAM (16GB recommended)
- CUDA 12.1+ compatible GPU
- 32GB+ RAM (160GB recommended)
- HuggingFace account and API token

### Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd stage3_embedding_service
   ```

2. **Create environment file**:
   ```bash
   cp .env.example .env
   # Edit .env and add your HUGGINGFACE_TOKEN
   ```

3. **Build and start services**:
   ```bash
   docker compose build
   docker compose up -d
   ```

4. **Verify services are running**:
   ```bash
   docker compose ps
   docker logs embedding-orchestrator -f
   ```

5. **Check health**:
   ```bash
   curl http://localhost:8000/health
   ```

### First Embedding Generation

```bash
# Example: Embed a document from Stage 2
curl -X POST "http://localhost:8000/api/v1/embed-document" \
  -H "Content-Type: application/json" \
  -d @sample_processed_document.json
```

## Architecture

### System Components

```
┌─────────────────────────────────────────────────────────────┐
│                    API Layer (FastAPI)                       │
│  - /api/v1/embed-document      - /api/v1/search            │
│  - /api/v1/submit-batch        - /health                   │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────────┐
│              Embedding Generator                             │
│  Model: sentence-transformers/all-mpnet-base-v2 (768D)      │
│  Device: CUDA (GPU-accelerated)                            │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────────┐
│            Vector Storage Manager                            │
│  Backends: FAISS (local), Pinecone (cloud)                  │
│  Indices: documents, events, entities, storylines           │
└─────────────────────────────────────────────────────────────┘
```

### Service Architecture

- **Orchestrator**: FastAPI server (port 8000)
- **Celery Worker**: Batch processing with GPU
- **Celery Beat**: Periodic tasks (index saves)
- **Redis**: Message broker and cache
- **Flower**: Celery monitoring UI (port 5555, optional)

## Configuration

### Main Configuration File

Edit `config/settings.yaml` for detailed settings:

```yaml
embedding:
  model_name: "sentence-transformers/all-mpnet-base-v2"
  device: "cuda"
  batch_size: 32
  normalize_embeddings: true

storage:
  enabled_backends: ["faiss"]
  primary_backend: "faiss"

  faiss:
    storage_dir: "data/vector_indices"
    use_gpu: true
    index_type: "flat"  # flat, ivf, hnsw
```

### Environment Variables

Key variables in `.env`:

- `HUGGINGFACE_TOKEN`: Required for model downloads
- `CUDA_VISIBLE_DEVICES`: GPU device ID (default: 0)
- `LOG_LEVEL`: Logging level (default: INFO)
- `PINECONE_API_KEY`: Optional for Pinecone backend

## API Reference

### Base URL

```
http://localhost:8000
```

### Endpoints

#### 1. Embed Single Document

**POST** `/api/v1/embed-document`

Generates embeddings for a ProcessedDocument from Stage 2.

**Request Body**:
```json
{
  "document": {
    "document_id": "doc_001",
    "job_id": "batch_123",
    "processed_at": "2025-12-15T10:00:00Z",
    "normalized_date": "2025-12-15T00:00:00Z",
    "original_text": "Article text...",
    "source_document": {...},
    "extracted_entities": [...],
    "events": [...],
    "event_linkages": [...],
    "storylines": [...]
  },
  "embedding_types": ["document", "event", "entity"]
}
```

**Response**:
```json
{
  "status": "success",
  "document_id": "doc_001",
  "embedded_at": "2025-12-15T10:00:05Z",
  "processing_time_ms": 234.5,
  "total_vectors": 42,
  "storage_results": {
    "faiss": {
      "document": {"success": true, "inserted": 1},
      "event": {"success": true, "inserted": 15},
      "entity": {"success": true, "inserted": 26}
    }
  }
}
```

#### 2. Submit Batch Job

**POST** `/api/v1/submit-batch`

Submits batch of documents for asynchronous processing.

**Request Body**:
```json
{
  "documents": [...],
  "embedding_types": ["document", "event", "entity", "storyline"]
}
```

**Response**:
```json
{
  "task_id": "1864dc3c-9cbd-4b01-a493-d570c6e55f1f",
  "status": "submitted",
  "total_documents": 100,
  "documents_processed": 0,
  "progress_percentage": 0.0
}
```

#### 3. Search Similar Vectors

**POST** `/api/v1/search`

Search for similar vectors in the database.

**Request Body**:
```json
{
  "embedding_type": "event",
  "query_vector": [0.1, 0.2, ..., 0.3],
  "top_k": 10,
  "filter_metadata": {
    "domain": "diplomatic",
    "event_type": "contact_meet"
  }
}
```

**Response**:
```json
{
  "query_id": "search_123",
  "results": [
    {
      "vector_id": "event_emb_doc_001_event_0",
      "source_id": "doc_001_event_0",
      "embedding_type": "event",
      "similarity_score": 0.95,
      "metadata": {...}
    }
  ],
  "search_time_ms": 12.3,
  "total_results": 10
}
```

#### 4. Health Check

**GET** `/health`

Returns service health status.

**Response**:
```json
{
  "status": "healthy",
  "timestamp": "2025-12-15T10:00:00Z",
  "embedding_model": {
    "model_name": "sentence-transformers/all-mpnet-base-v2",
    "embedding_dimension": 768,
    "device": "cuda"
  },
  "storage_backends": {
    "faiss": {
      "status": "healthy",
      "indices_count": 4
    }
  }
}
```

#### 5. Get Statistics

**GET** `/statistics`

Returns service statistics.

**Response**:
```json
{
  "enabled_backends": ["faiss"],
  "primary_backend": "faiss",
  "backends": {
    "faiss": {
      "indices": [
        {"name": "documents", "total_vectors": 1000, "dimension": 768},
        {"name": "events", "total_vectors": 5000, "dimension": 768}
      ],
      "total_vectors": 6000
    }
  }
}
```

### API Documentation

Interactive API documentation available at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Input Adapters

### 1. JSONL Files

Read ProcessedDocuments from JSONL files:

```python
from src.input_adapters.jsonl_adapter import JSONLAdapter

# Read all documents
adapter = JSONLAdapter("data/extracted_events_2025-12-15.jsonl")
documents = adapter.read_all()

# Stream documents (for large files)
for doc in adapter.stream():
    # Process document
    pass

# Read in batches
for batch in adapter.read_batch(batch_size=100):
    # Process batch
    pass
```

### 2. Event Streams

Consume events from Stage 2:

**Redis Streams**:
```python
from src.input_adapters.event_stream_adapter import RedisStreamsAdapter

adapter = RedisStreamsAdapter(
    redis_url="redis://localhost:6379/1",
    stream_name="nlp-events",
    consumer_group="stage3-embeddings"
)

for doc in adapter.consume():
    # Process document
    pass
```

**Kafka**:
```python
from src.input_adapters.event_stream_adapter import KafkaAdapter

adapter = KafkaAdapter(
    kafka_brokers="localhost:9092",
    topic="nlp-document-events",
    group_id="stage3-embeddings"
)

for doc in adapter.consume():
    # Process document
    pass
```

## Vector Storage

### FAISS Backend (Local)

**Advantages**:
- No external dependencies
- GPU acceleration
- Fast for small to medium datasets (<10M vectors)
- Free and open-source

**Configuration**:
```yaml
storage:
  enabled_backends: ["faiss"]
  faiss:
    storage_dir: "data/vector_indices"
    use_gpu: true
    index_type: "flat"  # Options: flat, ivf, hnsw
```

**Index Types**:
- **flat**: Exact search, best quality, slower for large datasets
- **ivf**: Approximate search with clustering, faster
- **hnsw**: Hierarchical navigable small world, best speed/quality tradeoff

### Pinecone Backend (Cloud)

**Advantages**:
- Fully managed cloud service
- Automatic scaling
- Built-in metadata filtering
- No infrastructure management

**Configuration**:
```yaml
storage:
  enabled_backends: ["pinecone"]
  pinecone:
    api_key: "${PINECONE_API_KEY}"
    environment: "us-west1-gcp"
    cloud: "aws"
    region: "us-east-1"
```

**Setup**:
1. Create Pinecone account: https://www.pinecone.io/
2. Get API key from dashboard
3. Add to `.env`: `PINECONE_API_KEY=your-key-here`
4. Update `config/settings.yaml` to enable Pinecone

### Multi-Backend Support

Enable both backends for redundancy:

```yaml
storage:
  enabled_backends: ["faiss", "pinecone"]
  primary_backend: "faiss"  # Used for searches
```

## Batch Processing

### Submit Batch via API

```bash
curl -X POST "http://localhost:8000/api/v1/submit-batch" \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [...],
    "embedding_types": ["document", "event", "entity"]
  }'
```

### Process JSONL File

```bash
# Via Celery task
docker exec embedding-celery-worker python -c "
from src.api.celery_worker import embed_from_jsonl_task
result = embed_from_jsonl_task.delay('data/extracted_events_2025-12-15.jsonl')
print(f'Task ID: {result.id}')
"
```

### Monitor Progress

**Flower UI**: http://localhost:5555 (if enabled)

```bash
# Start with monitoring
docker compose --profile monitoring up -d
```

**Check Celery tasks**:
```bash
docker exec embedding-celery-worker celery -A src.api.celery_worker:celery_app inspect active
docker exec embedding-celery-worker celery -A src.api.celery_worker:celery_app inspect stats
```

## Performance Optimization

### GPU Utilization

**Current Configuration**:
- Device: CUDA (RTX A4000, 16GB VRAM)
- Batch size: 32
- FP32 precision (can enable FP16 for 2x speedup)

**Enable FP16** (experimental):
```yaml
embedding:
  use_fp16: true
```

### Throughput Estimates

| Component | Throughput | Notes |
|-----------|------------|-------|
| Document Embedding | ~500 docs/hour | Single worker |
| Event Embedding | ~2000 events/hour | Batched processing |
| Entity Embedding | ~3000 entities/hour | Batched processing |
| Vector Storage (FAISS GPU) | ~10K inserts/sec | Bulk operations |

### Scaling

**Horizontal Scaling** (Multiple Workers):
```yaml
services:
  celery-worker:
    deploy:
      replicas: 3  # 3 workers
```

**Note**: Each worker needs dedicated GPU. For single GPU, use concurrency=1.

## Monitoring and Logging

### Logs

**View logs**:
```bash
# Orchestrator logs
docker logs embedding-orchestrator -f

# Celery worker logs
docker logs embedding-celery-worker -f

# All logs
docker compose logs -f
```

**Log files**:
- `logs/embedding_service.log`: Main service log (JSON format)
- `logs/celery_worker.log`: Celery worker log

### Health Checks

```bash
# Service health
curl http://localhost:8000/health

# Docker health
docker compose ps
```

### Metrics

```bash
# Get statistics
curl http://localhost:8000/statistics

# Celery stats
docker exec embedding-celery-worker celery -A src.api.celery_worker:celery_app inspect stats
```

## Troubleshooting

### Common Issues

#### 1. GPU Not Detected

**Symptoms**: Service uses CPU instead of GPU

**Solutions**:
```bash
# Check NVIDIA Docker runtime
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi

# Verify CUDA_VISIBLE_DEVICES
docker exec embedding-orchestrator nvidia-smi

# Check Docker Compose GPU configuration
docker compose config | grep -A 5 "reservations"
```

#### 2. Out of Memory (OOM)

**Symptoms**: Process killed, logs show OOM

**Solutions**:
- Reduce `batch_size` in `config/settings.yaml`
- Enable `use_fp16` for lower memory usage
- Reduce Celery `worker_prefetch_multiplier`

#### 3. Model Download Fails

**Symptoms**: HuggingFace connection error

**Solutions**:
```bash
# Check HuggingFace token
echo $HUGGINGFACE_TOKEN

# Manual download
docker exec embedding-orchestrator python -c "
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')
"
```

#### 4. Redis Connection Error

**Symptoms**: Cannot connect to Redis

**Solutions**:
```bash
# Check Redis is running
docker compose ps redis

# Test connection
docker exec embedding-redis redis-cli ping

# Restart Redis
docker compose restart redis
```

## Development

### Run Tests

```bash
# Install dev dependencies
pip install -r requirements.txt

# Run tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=html
```

### Code Quality

```bash
# Format code
black src/ tests/

# Lint code
flake8 src/ tests/

# Type check
mypy src/
```

### Local Development (without Docker)

```bash
# Create virtual environment
python3.11 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start Redis locally
redis-server

# Run orchestrator
python src/api/orchestrator.py

# Run Celery worker
celery -A src.api.celery_worker:celery_app worker --loglevel=info
```

## Production Deployment

### Security Checklist

- [ ] Change default passwords in `.env`
- [ ] Use secrets manager (AWS Secrets Manager, HashiCorp Vault)
- [ ] Enable API authentication (JWT, OAuth2)
- [ ] Configure firewall rules
- [ ] Enable TLS/SSL for API endpoints
- [ ] Restrict CORS origins in `config/settings.yaml`
- [ ] Regular security audits

### Performance Tuning

- [ ] Tune FAISS index type (ivf, hnsw for large datasets)
- [ ] Configure Redis persistence and eviction policies
- [ ] Set up load balancer for multiple orchestrator instances
- [ ] Enable Prometheus metrics for monitoring
- [ ] Configure log rotation and archiving

### Backup and Recovery

```bash
# Backup vector indices
docker compose exec orchestrator python -c "
from src.storage.vector_storage_manager import VectorStorageManager
manager = VectorStorageManager({'enabled_backends': ['faiss']})
manager.save_all_indices()
"

# Backup Redis data
docker compose exec redis redis-cli SAVE

# Copy backups
docker cp embedding-orchestrator:/app/data/vector_indices ./backups/
```

## Integration with Pipeline

### Stage 2 → Stage 3 Handover

**Input**: JSONL files from Stage 2
```bash
# Location: data/extracted_events_YYYY-MM-DD.jsonl
# Schema: ProcessedDocument (see handover doc)
```

**Event-Based Integration**:
1. Stage 2 publishes events to Redis Streams
2. Stage 3 consumes and processes
3. Automatic embedding generation

### Stage 3 → Stage 4 Handover

**Output**: Vector indices for clustering

**FAISS Indices**:
- `data/vector_indices/documents.index`
- `data/vector_indices/events.index`
- `data/vector_indices/entities.index`
- `data/vector_indices/storylines.index`

**Metadata**: Stored alongside indices for filtering

## Contributing

### Code Structure

```
src/
├── schemas/          # Data models (Pydantic)
├── core/             # Embedding generation logic
├── storage/          # Vector storage backends
│   └── backends/     # FAISS, Pinecone implementations
├── input_adapters/   # JSONL, events, API inputs
├── api/              # FastAPI orchestrator, Celery workers
└── utils/            # Logging, monitoring utilities
```

### Adding New Features

1. Create feature branch
2. Implement with tests
3. Update documentation
4. Submit pull request

## License

[Specify License]

## Support

For issues and questions:
- GitHub Issues: [repository-url]/issues
- Documentation: [repository-url]/docs
- Contact: [contact-email]

## Acknowledgments

- HuggingFace for sentence-transformers
- FAISS for vector similarity search
- FastAPI for web framework
- Celery for distributed task processing

---

**Generated with**: Claude Code v2.0.60
**Last Updated**: December 15, 2025

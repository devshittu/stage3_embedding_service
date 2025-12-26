# Batch Lifecycle Management Features

## Overview

The Stage 3 Embedding Service now includes advanced batch lifecycle management capabilities for robust, scalable, and user-controllable batch processing. These features enable non-blocking job submission, pause/resume functionality, progressive persistence, and intelligent resource management.

## Key Features

### 1. Non-Blocking Job Submission

Submit batch embedding jobs asynchronously without blocking the API:

```bash
# Submit a batch job
curl -X POST "http://localhost:8100/api/v1/jobs/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [...],
    "embedding_types": ["document", "event", "entity"],
    "job_id": "my_custom_job_id"  # Optional
  }'

# Response (202 Accepted)
{
  "job_id": "job_abc123def",
  "status": "queued",
  "total_documents": 1000,
  "embedding_types": ["document", "event", "entity"],
  "created_at": "2025-12-23T10:00:00Z",
  "message": "Job queued successfully. Use GET /api/v1/jobs/{job_id} to track progress."
}
```

### 2. Real-Time Job Status Tracking

Monitor job progress in real-time:

```bash
# Get job status
curl "http://localhost:8100/api/v1/jobs/job_abc123def"

# Response
{
  "job_id": "job_abc123def",
  "status": "running",
  "total_documents": 1000,
  "processed_documents": 450,
  "failed_documents": 2,
  "progress_percent": 45.0,
  "created_at": "2025-12-23T10:00:00Z",
  "started_at": "2025-12-23T10:00:05Z",
  "embedding_types": ["document", "event", "entity"],
  "celery_task_id": "job_abc123def"
}
```

### 3. Pause/Resume with Checkpoints

Pause and resume jobs without data loss:

```bash
# Pause a running job
curl -X PATCH "http://localhost:8100/api/v1/jobs/job_abc123def" \
  -H "Content-Type: application/json" \
  -d '{"action": "pause"}'

# Resume a paused job
curl -X PATCH "http://localhost:8100/api/v1/jobs/job_abc123def" \
  -H "Content-Type: application/json" \
  -d '{"action": "resume"}'
```

**How It Works:**
- On pause: Current progress saved to Redis checkpoint
- Already-processed documents tracked in Redis set
- On resume: Skips processed documents, continues from last point
- No duplicate processing or data loss

### 4. Job Cancellation

Cancel jobs and cleanup resources:

```bash
# Cancel a job (DELETE method)
curl -X DELETE "http://localhost:8100/api/v1/jobs/job_abc123def"

# Or use PATCH with action
curl -X PATCH "http://localhost:8100/api/v1/jobs/job_abc123def" \
  -H "Content-Type: application/json" \
  -d '{"action": "cancel"}'
```

**What Happens:**
- Celery task immediately terminated
- All Redis keys cleaned up (metadata, checkpoints, processed docs)
- Resources released (GPU cache cleared)
- Job marked as canceled in history

### 5. Progressive Persistence

Documents are saved immediately after processing:

**Benefits:**
- No data loss on interruption
- Partial results available even if job fails
- Resume from any point
- Real-time availability of embeddings

**Implementation:**
- Each document saved to vector store immediately
- Document ID added to Redis "processed" set
- Checkpoint updated every 10 documents (configurable)

### 6. Resource Lifecycle Management

Intelligent GPU/CPU/Memory management:

**Idle Detection:**
- Monitors activity with 5-minute timeout
- Enters low-resource mode when idle
- Automatically unloads models
- Clears GPU cache

**GPU Memory Management:**
- Monitors GPU memory usage
- Auto-clears cache at 14GB threshold (16GB GPU)
- Prevents OOM crashes
- Periodic checks every 10 documents

**Get Resource Stats:**
```bash
curl "http://localhost:8100/api/v1/resources"

# Response
{
  "timestamp": "2025-12-23T10:30:00Z",
  "is_idle": false,
  "model_loaded": true,
  "cpu_percent": 45.2,
  "cpu_count": 48,
  "ram_total_gb": 160.0,
  "ram_used_gb": 85.3,
  "ram_percent": 53.3,
  "gpu_available": true,
  "gpu_count": 1,
  "gpu_utilization_percent": 78.5,
  "gpu_temperature_c": 68.0,
  "gpu_memory_total_mb": 16384.0,
  "gpu_memory_used_mb": 12800.0
}
```

### 7. Job Listing and Filtering

List all jobs with status filtering:

```bash
# List all jobs
curl "http://localhost:8100/api/v1/jobs"

# Filter by status
curl "http://localhost:8100/api/v1/jobs?status=running&limit=20"

# Response
{
  "jobs": [
    {
      "job_id": "job_abc123def",
      "status": "running",
      "progress_percent": 45.0,
      ...
    }
  ],
  "total": 5,
  "status_filter": "running"
}
```

**Available Statuses:**
- `queued`: Waiting in queue
- `running`: Currently processing
- `paused`: Temporarily halted
- `completed`: Successfully finished
- `failed`: Terminated with errors
- `canceled`: User-canceled

## CLI Commands

All features accessible via CLI:

```bash
# Check job status
python cli.py job-status job_abc123def

# Pause a job
python cli.py job-action job_abc123def pause

# Resume a job
python cli.py job-action job_abc123def resume

# Cancel a job
python cli.py job-action job_abc123def cancel

# List jobs
python cli.py list-jobs --status running --limit 10

# Get resource statistics
python cli.py resources
```

## Architecture

### Redis Data Structure

```
# Job metadata
job:{job_id}:metadata         -> JSON (status, counts, timestamps)

# Document tracking
job:{job_id}:documents        -> SET (all document IDs)
job:{job_id}:processed        -> SET (processed document IDs)
job:{job_id}:failed           -> SET (failed document IDs)

# Checkpoints
job:{job_id}:checkpoint       -> JSON (last processed index, timestamp)

# Queue management
embedding_job:queue           -> LIST (FIFO job queue)
embedding_job:active          -> SET (currently running jobs)
```

### Processing Flow

```
1. Submit Job (POST /api/v1/jobs/batch)
   ↓
2. Create metadata in Redis
   ↓
3. Add to job queue
   ↓
4. Celery picks up from queue (FIFO)
   ↓
5. Process documents one-by-one:
   - Generate embeddings
   - Save to vector store (progressive)
   - Mark as processed in Redis
   - Update checkpoint every 10 docs
   - Check for pause/cancel signals
   ↓
6. Complete job
   - Update status
   - Remove from active set
   - Trigger resource cleanup
```

## Configuration

All features configurable in `config/settings.yaml`:

```yaml
job_lifecycle:
  enable_job_queue: true
  max_concurrent_jobs: 1           # GPU limitation
  job_ttl_days: 7                  # Metadata retention

  enable_checkpoints: true
  checkpoint_interval: 10          # Save every 10 documents
  checkpoint_ttl_days: 7

  enable_resource_management: true
  idle_timeout_seconds: 300        # 5 minutes
  gpu_memory_threshold_mb: 14000   # For 16GB GPU
  enable_idle_mode: true

  enable_progressive_persistence: true
  persistence_batch_size: 1        # Immediate save
```

## Testing with Infrastructure

### Prerequisites

1. Start infrastructure:
```bash
cd ../infrastructure
./scripts/start.sh
```

2. Start Stage 3 with infrastructure:
```bash
cd ../stage3_embedding_service
./run-with-infrastructure.sh start
```

### Test Scenarios

#### Scenario 1: Basic Job Submission and Tracking

```bash
# 1. Prepare test data
cat > test_data.json <<EOF
{
  "documents": [
    {"document_id": "doc_001", "original_text": "Test document 1", ...},
    {"document_id": "doc_002", "original_text": "Test document 2", ...}
  ],
  "embedding_types": ["document", "event"]
}
EOF

# 2. Submit job
JOB_ID=$(curl -s -X POST "http://localhost/api/v1/embeddings/jobs/batch" \
  -H "Content-Type: application/json" \
  -d @test_data.json | jq -r '.job_id')

echo "Job ID: $JOB_ID"

# 3. Monitor progress
watch -n 2 "curl -s http://localhost/api/v1/embeddings/jobs/$JOB_ID | jq"
```

#### Scenario 2: Pause and Resume

```bash
# 1. Submit large batch
JOB_ID=$(curl -s -X POST "http://localhost/api/v1/embeddings/jobs/batch" \
  -H "Content-Type: application/json" \
  -d @large_batch.json | jq -r '.job_id')

# 2. Wait for some progress
sleep 30

# 3. Pause the job
curl -X PATCH "http://localhost/api/v1/embeddings/jobs/$JOB_ID" \
  -H "Content-Type: application/json" \
  -d '{"action": "pause"}' | jq

# 4. Verify paused status
curl -s "http://localhost/api/v1/embeddings/jobs/$JOB_ID" | jq '.status'
# Should show: "paused"

# 5. Resume the job
curl -X PATCH "http://localhost/api/v1/embeddings/jobs/$JOB_ID" \
  -H "Content-Type: application/json" \
  -d '{"action": "resume"}' | jq

# 6. Verify resumed
curl -s "http://localhost/api/v1/embeddings/jobs/$JOB_ID" | jq '.status'
# Should show: "queued" or "running"
```

#### Scenario 3: Cancellation

```bash
# 1. Submit job
JOB_ID=$(curl -s -X POST "http://localhost/api/v1/embeddings/jobs/batch" \
  -H "Content-Type: application/json" \
  -d @test_data.json | jq -r '.job_id')

# 2. Cancel immediately
curl -X DELETE "http://localhost/api/v1/embeddings/jobs/$JOB_ID" | jq

# 3. Verify canceled
curl -s "http://localhost/api/v1/embeddings/jobs/$JOB_ID" | jq '.status'
# Should show: "canceled"
```

#### Scenario 4: Resource Monitoring

```bash
# Monitor resources while job runs
while true; do
  clear
  curl -s "http://localhost/api/v1/embeddings/resources" | jq
  sleep 5
done
```

#### Scenario 5: Multiple Concurrent Jobs

```bash
# Submit multiple jobs (will queue)
for i in {1..5}; do
  JOB_ID=$(curl -s -X POST "http://localhost/api/v1/embeddings/jobs/batch" \
    -H "Content-Type: application/json" \
    -d @test_data.json | jq -r '.job_id')
  echo "Submitted job: $JOB_ID"
done

# List all jobs
curl -s "http://localhost/api/v1/embeddings/jobs" | jq
```

## Error Handling

### OOM (Out of Memory)

**Automatic Recovery:**
- GPU memory monitored every 10 documents
- Cache cleared at 14GB threshold
- Worker restart after 50 tasks
- Checkpoint saved before restart

### Task Termination

**Graceful Handling:**
- SoftTimeLimitExceeded caught
- Checkpoint saved with current progress
- Job marked as paused
- Can be resumed later

### Network Failures

**Progressive Persistence Benefits:**
- Already-processed documents safe
- Resume from last checkpoint
- No duplicate processing

## Performance Considerations

### GPU Serialization

- Only 1 concurrent batch job (GPU limitation)
- Additional jobs queued in Redis
- FIFO processing order
- Worker prefetch_multiplier=1

### Memory Management

- Checkpoint every 10 documents (configurable)
- Progressive persistence per document
- Automatic cleanup on idle (5min)
- GPU cache clearing at threshold

### Scalability

- Redis-based job queue supports multiple API instances
- Horizontal scaling of API servers (all connect to same Redis)
- Worker scaling requires additional GPUs
- Job metadata TTL prevents unbounded growth (7 days)

## Troubleshooting

### Job Stuck in "queued" Status

**Diagnosis:**
```bash
# Check if workers are running
docker logs embeddings-celery-worker

# Check active jobs
curl http://localhost/api/v1/embeddings/jobs?status=running
```

**Fix:**
- Ensure Celery worker is running
- Check for worker errors in logs
- Verify Redis connection

### Pause Not Working

**Diagnosis:**
```bash
# Check job status
curl http://localhost/api/v1/embeddings/jobs/{job_id}

# Check Celery task
docker exec embeddings-celery-worker celery -A src.api.celery_worker:celery_app inspect active
```

**Fix:**
- Job must be in "running" state to pause
- Check Celery worker logs for revocation confirmation
- Verify Redis connection

### Resource Stats Not Available

**Diagnosis:**
```bash
# Check resource manager initialization
docker logs embeddings-orchestrator | grep "resource manager"
```

**Fix:**
- Ensure GPUtil and psutil installed
- Check GPU driver compatibility
- Verify CUDA availability

## Best Practices

1. **Job Naming:** Use descriptive job_ids for easier tracking
2. **Batch Sizing:** Limit batches to 1000-5000 documents for optimal performance
3. **Monitoring:** Use resource stats endpoint to monitor GPU usage
4. **Checkpoints:** Default 10-document interval works well; adjust for very large/small docs
5. **Cleanup:** Cancel unused jobs to free Redis memory
6. **Testing:** Always test pause/resume with small batches first
7. **Logging:** Monitor celery-worker logs for detailed processing information

## API Reference

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/jobs/batch` | Submit batch job (non-blocking) |
| GET | `/api/v1/jobs/{job_id}` | Get job status |
| PATCH | `/api/v1/jobs/{job_id}` | Pause/resume/cancel job |
| DELETE | `/api/v1/jobs/{job_id}` | Cancel and delete job |
| GET | `/api/v1/jobs` | List jobs with filtering |
| GET | `/api/v1/resources` | Get resource statistics |

### Job States

```
queued → running → completed
          ↓           ↑
        paused ───────┘
          ↓
       canceled
          ↓
        failed
```

## Monitoring and Observability

### Prometheus Metrics

(If enabled in config)

- `embedding_jobs_total{status}`: Total jobs by status
- `embedding_job_duration_seconds`: Job processing duration
- `embedding_documents_processed_total`: Total documents processed
- `embedding_gpu_memory_bytes`: GPU memory usage

### Logs

**Structured Logging:**
```json
{
  "timestamp": "2025-12-23T10:00:00Z",
  "level": "INFO",
  "logger": "celery_worker",
  "message": "Job job_abc123def: Processed 450/1000",
  "job_id": "job_abc123def",
  "progress_percent": 45.0,
  "documents_processed": 450,
  "documents_total": 1000
}
```

**Key Log Locations:**
- Orchestrator: `logs/orchestrator.log`
- Celery Worker: `logs/celery_worker.log`
- Via Docker: `docker logs embeddings-celery-worker`

## Security Considerations

1. **Job ID Validation:** Job IDs limited to alphanumeric + underscores
2. **Resource Limits:** Max concurrent jobs enforced (GPU protection)
3. **TTL Enforcement:** Old jobs auto-cleaned after 7 days
4. **Rate Limiting:** Can be enabled in API config
5. **Authentication:** Add API key auth for production (not included)

## Backward Compatibility

All existing functionality preserved:

- Original `/api/v1/submit-batch` endpoint still works
- Legacy `embed_batch_task` Celery task unchanged
- No breaking changes to data models
- Configuration backward compatible (new features opt-in)

New lifecycle features are additive and optional.

## Future Enhancements

Potential improvements:

1. **Priority Queuing:** Higher-priority jobs processed first
2. **Job Dependencies:** Chain jobs with dependencies
3. **Webhooks:** Notifications on status changes
4. **WebSockets:** Real-time progress streaming
5. **Job Scheduling:** Cron-like scheduled jobs
6. **Multi-GPU Support:** Parallel processing across multiple GPUs
7. **Distributed Checkpointing:** Store checkpoints in S3/object storage
8. **Job Analytics:** Historical performance metrics

## Support

For issues or questions:

- GitHub Issues: [repository]/issues
- Documentation: README.md, ARCHITECTURE.md
- Logs: Check Docker logs for detailed error messages
- Health: Use `/health` endpoint to verify service status

"""
Integration tests for large-scale batch processing

Tests cover:
- Processing 100+ documents from real dataset
- Memory leak detection
- Performance benchmarks
- Checkpoint recovery under load
- Resource management under stress
- Progress tracking accuracy

Uses: data/extracted_events_2025-12-14.jsonl (253 documents, 6.7MB)
"""

import pytest
import json
import time
import psutil
import uuid
from pathlib import Path
from datetime import datetime

from src.utils.job_manager import JobManager, JobStatus
from src.core.embedding_generator import EmbeddingGenerator
from src.storage.vector_storage_manager import VectorStorageManager
from src.input_adapters.jsonl_adapter import JSONLAdapter
from src.utils.resource_manager import ResourceManager


@pytest.fixture
def large_test_file():
    """Path to large-scale test data (253 documents)"""
    return "/home/mshittu/projects/nlp/stage3_embedding_service/data/extracted_events_2025-12-14.jsonl"


@pytest.fixture
def jsonl_adapter(large_test_file):
    """Create JSONL adapter for large file"""
    return JSONLAdapter(large_test_file)


@pytest.fixture
def large_scale_job_manager(mock_redis):
    """Create JobManager for large-scale tests"""
    return JobManager(mock_redis, key_prefix="large_scale_test")


@pytest.fixture
def embedding_generator_cpu():
    """Create CPU-based EmbeddingGenerator for consistent testing"""
    return EmbeddingGenerator(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
        batch_size=8  # Smaller batch for testing
    )


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.large_scale
class TestLargeScaleBatchProcessing:
    """Test processing large batches (100+ documents)"""

    def test_verify_test_data_exists(self, large_test_file):
        """Verify large-scale test data file exists"""
        path = Path(large_test_file)

        assert path.exists(), f"Test file not found: {large_test_file}"
        assert path.stat().st_size > 1_000_000, "Test file should be > 1MB"

    def test_count_documents_in_large_file(self, jsonl_adapter):
        """Test counting documents in large file"""
        # Read all documents
        documents = jsonl_adapter.read_all()

        assert len(documents) > 100, "Should have more than 100 documents"
        print(f"\nTotal documents in test file: {len(documents)}")

    def test_process_100_documents_batch(
        self,
        large_scale_job_manager,
        embedding_generator_cpu,
        jsonl_adapter
    ):
        """Test processing 100 documents with progress tracking"""
        # Read first 100 documents
        documents = jsonl_adapter.read_batch(batch_size=100)

        assert len(documents) == 100

        # Create job
        job_id = f"large_batch_100_{uuid.uuid4().hex[:8]}"
        doc_ids = [doc.document_id for doc in documents]

        large_scale_job_manager.create_job(
            job_id=job_id,
            total_documents=len(documents),
            embedding_types=["document"],
            document_ids=doc_ids
        )

        # Start job
        large_scale_job_manager.start_job(job_id, "task_100_docs")

        # Track processing time and memory
        start_time = time.time()
        start_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB

        # Process each document
        processed_count = 0
        failed_count = 0

        for i, doc in enumerate(documents):
            try:
                # Generate embeddings
                embedded_doc = embedding_generator_cpu.generate_all_embeddings(doc)

                # Mark as processed
                large_scale_job_manager.mark_document_processed(
                    job_id,
                    doc.document_id,
                    success=True
                )
                processed_count += 1

                # Log progress every 10 documents
                if (i + 1) % 10 == 0:
                    print(f"  Processed {i + 1}/100 documents...")

            except Exception as e:
                print(f"  Failed to process document {i}: {e}")
                large_scale_job_manager.mark_document_processed(
                    job_id,
                    doc.document_id,
                    success=False
                )
                failed_count += 1

        # Complete job
        large_scale_job_manager.complete_job(job_id, success=True)

        # Calculate metrics
        elapsed_time = time.time() - start_time
        end_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
        memory_increase = end_memory - start_memory

        # Verify job completion
        job = large_scale_job_manager.get_job(job_id)

        assert job.status == JobStatus.COMPLETED
        assert job.processed_documents == processed_count
        assert job.failed_documents == failed_count
        assert processed_count >= 95, "Should process at least 95% successfully"

        # Print performance metrics
        print(f"\n  Performance Metrics:")
        print(f"    Total time: {elapsed_time:.2f}s")
        print(f"    Avg time per doc: {(elapsed_time / len(documents)) * 1000:.2f}ms")
        print(f"    Throughput: {len(documents) / elapsed_time:.2f} docs/sec")
        print(f"    Memory increase: {memory_increase:.2f} MB")
        print(f"    Success rate: {(processed_count / len(documents)) * 100:.1f}%")

        # Performance assertions
        assert elapsed_time < 600, "Should complete within 10 minutes"
        assert memory_increase < 1000, "Memory increase should be < 1GB"

    def test_process_all_253_documents(
        self,
        large_scale_job_manager,
        embedding_generator_cpu,
        jsonl_adapter
    ):
        """Test processing all 253 documents from large file"""
        # Read all documents
        documents = jsonl_adapter.read_all()

        assert len(documents) == 253, "Should have 253 documents"

        # Create job
        job_id = f"large_batch_full_{uuid.uuid4().hex[:8]}"
        doc_ids = [doc.document_id for doc in documents]

        large_scale_job_manager.create_job(
            job_id=job_id,
            total_documents=len(documents),
            embedding_types=["document", "event"],  # Multiple types
            document_ids=doc_ids
        )

        large_scale_job_manager.start_job(job_id, "task_253_docs")

        # Track metrics
        start_time = time.time()
        checkpoint_interval = 50  # Save checkpoint every 50 docs

        # Process documents with checkpointing
        for i, doc in enumerate(documents):
            try:
                embedded_doc = embedding_generator_cpu.generate_all_embeddings(doc)

                large_scale_job_manager.mark_document_processed(
                    job_id,
                    doc.document_id,
                    success=True
                )

                # Save checkpoint periodically
                if (i + 1) % checkpoint_interval == 0:
                    checkpoint_data = {
                        "last_index": i,
                        "processed_count": i + 1,
                        "timestamp": datetime.utcnow().isoformat()
                    }
                    large_scale_job_manager.save_checkpoint(job_id, checkpoint_data)
                    print(f"  Checkpoint saved at document {i + 1}/253")

            except Exception as e:
                print(f"  Error processing document {i}: {e}")
                large_scale_job_manager.mark_document_processed(
                    job_id,
                    doc.document_id,
                    success=False
                )

        # Complete job
        elapsed_time = time.time() - start_time
        large_scale_job_manager.complete_job(job_id, success=True)

        # Verify completion
        job = large_scale_job_manager.get_job(job_id)

        assert job.status == JobStatus.COMPLETED
        assert job.processed_documents >= 240, "Should process at least 95%"

        print(f"\n  Full batch metrics:")
        print(f"    Total documents: 253")
        print(f"    Total time: {elapsed_time:.2f}s")
        print(f"    Avg time per doc: {(elapsed_time / 253) * 1000:.2f}ms")
        print(f"    Processed: {job.processed_documents}")
        print(f"    Failed: {job.failed_documents}")


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.large_scale
class TestLargeScaleCheckpointRecovery:
    """Test checkpoint recovery with large batches"""

    def test_checkpoint_recovery_large_batch(
        self,
        large_scale_job_manager,
        embedding_generator_cpu,
        jsonl_adapter
    ):
        """Test recovering from checkpoint in large batch"""
        # Read 150 documents
        documents = jsonl_adapter.read_batch(batch_size=150)

        job_id = f"checkpoint_recovery_{uuid.uuid4().hex[:8]}"
        doc_ids = [doc.document_id for doc in documents]

        # Phase 1: Initial processing (up to 75 docs, then "crash")
        large_scale_job_manager.create_job(
            job_id=job_id,
            total_documents=len(documents),
            embedding_types=["document"],
            document_ids=doc_ids
        )

        large_scale_job_manager.start_job(job_id, "task_recovery_phase1")

        checkpoint_interval = 25

        # Process first 75 documents with checkpoints
        for i in range(75):
            try:
                embedded_doc = embedding_generator_cpu.generate_all_embeddings(
                    documents[i]
                )

                large_scale_job_manager.mark_document_processed(
                    job_id,
                    documents[i].document_id,
                    success=True
                )

                # Save checkpoint every 25 docs
                if (i + 1) % checkpoint_interval == 0:
                    checkpoint_data = {
                        "last_index": i,
                        "processed_count": i + 1,
                        "timestamp": datetime.utcnow().isoformat()
                    }
                    large_scale_job_manager.save_checkpoint(job_id, checkpoint_data)

            except Exception as e:
                print(f"Error: {e}")
                large_scale_job_manager.mark_document_processed(
                    job_id,
                    documents[i].document_id,
                    success=False
                )

        # Simulate crash - pause job
        large_scale_job_manager.pause_job(job_id)

        # Verify checkpoint was saved
        checkpoint = large_scale_job_manager.load_checkpoint(job_id)
        assert checkpoint is not None
        assert checkpoint["last_index"] >= 49  # Last checkpoint at 50 or 75

        # Phase 2: Recovery - resume from checkpoint
        large_scale_job_manager.resume_job(job_id)
        large_scale_job_manager.start_job(job_id, "task_recovery_phase2")

        last_checkpoint_index = checkpoint["last_index"]

        # Continue processing from checkpoint
        for i in range(last_checkpoint_index + 1, len(documents)):
            try:
                embedded_doc = embedding_generator_cpu.generate_all_embeddings(
                    documents[i]
                )

                large_scale_job_manager.mark_document_processed(
                    job_id,
                    documents[i].document_id,
                    success=True
                )

            except Exception as e:
                large_scale_job_manager.mark_document_processed(
                    job_id,
                    documents[i].document_id,
                    success=False
                )

        # Complete job
        large_scale_job_manager.complete_job(job_id, success=True)

        # Verify final state
        job = large_scale_job_manager.get_job(job_id)

        assert job.status == JobStatus.COMPLETED
        assert job.processed_documents >= 140, "Should complete most documents"

        print(f"\n  Checkpoint recovery metrics:")
        print(f"    Checkpoint index: {last_checkpoint_index}")
        print(f"    Final processed: {job.processed_documents}/150")


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.large_scale
class TestMemoryLeakDetection:
    """Test for memory leaks during large-scale processing"""

    def test_memory_stability_long_batch(
        self,
        large_scale_job_manager,
        embedding_generator_cpu,
        jsonl_adapter
    ):
        """Test memory stability over 100 document batch"""
        documents = jsonl_adapter.read_batch(batch_size=100)

        job_id = f"memory_test_{uuid.uuid4().hex[:8]}"

        large_scale_job_manager.create_job(
            job_id=job_id,
            total_documents=len(documents),
            embedding_types=["document"]
        )

        large_scale_job_manager.start_job(job_id, "task_memory_test")

        # Track memory at intervals
        memory_samples = []
        sample_interval = 10

        for i, doc in enumerate(documents):
            try:
                embedded_doc = embedding_generator_cpu.generate_all_embeddings(doc)

                large_scale_job_manager.mark_document_processed(
                    job_id,
                    doc.document_id,
                    success=True
                )

                # Sample memory every 10 documents
                if (i + 1) % sample_interval == 0:
                    current_memory = psutil.Process().memory_info().rss / 1024 / 1024
                    memory_samples.append(current_memory)

            except Exception:
                large_scale_job_manager.mark_document_processed(
                    job_id,
                    doc.document_id,
                    success=False
                )

        large_scale_job_manager.complete_job(job_id, success=True)

        # Analyze memory pattern
        if len(memory_samples) >= 2:
            memory_start = memory_samples[0]
            memory_end = memory_samples[-1]
            memory_increase = memory_end - memory_start

            print(f"\n  Memory analysis:")
            print(f"    Start: {memory_start:.2f} MB")
            print(f"    End: {memory_end:.2f} MB")
            print(f"    Increase: {memory_increase:.2f} MB")
            print(f"    Samples: {memory_samples}")

            # Memory should not increase excessively (no major leak)
            assert memory_increase < 500, "Memory increase should be < 500MB"


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.large_scale
class TestPerformanceBenchmarks:
    """Performance benchmarking with large batches"""

    def test_throughput_benchmark(
        self,
        large_scale_job_manager,
        embedding_generator_cpu,
        jsonl_adapter
    ):
        """Benchmark throughput with 100 documents"""
        documents = jsonl_adapter.read_batch(batch_size=100)

        job_id = f"benchmark_{uuid.uuid4().hex[:8]}"

        large_scale_job_manager.create_job(
            job_id=job_id,
            total_documents=len(documents),
            embedding_types=["document", "event"]
        )

        large_scale_job_manager.start_job(job_id, "task_benchmark")

        # Measure processing time for each document
        processing_times = []

        for doc in documents:
            doc_start = time.time()

            try:
                embedded_doc = embedding_generator_cpu.generate_all_embeddings(doc)

                large_scale_job_manager.mark_document_processed(
                    job_id,
                    doc.document_id,
                    success=True
                )

                doc_time = time.time() - doc_start
                processing_times.append(doc_time)

            except Exception:
                large_scale_job_manager.mark_document_processed(
                    job_id,
                    doc.document_id,
                    success=False
                )

        large_scale_job_manager.complete_job(job_id, success=True)

        # Calculate statistics
        if processing_times:
            avg_time = sum(processing_times) / len(processing_times)
            min_time = min(processing_times)
            max_time = max(processing_times)
            median_time = sorted(processing_times)[len(processing_times) // 2]

            print(f"\n  Throughput benchmark:")
            print(f"    Documents: {len(documents)}")
            print(f"    Avg time: {avg_time * 1000:.2f}ms")
            print(f"    Min time: {min_time * 1000:.2f}ms")
            print(f"    Max time: {max_time * 1000:.2f}ms")
            print(f"    Median time: {median_time * 1000:.2f}ms")
            print(f"    Throughput: {1 / avg_time:.2f} docs/sec")

            # Performance assertions (reasonable for CPU processing)
            assert avg_time < 5.0, "Average time should be < 5s per document"
            assert max_time < 15.0, "Max time should be < 15s per document"

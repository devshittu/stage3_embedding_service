#!/usr/bin/env python3
"""
Stage 3 Embedding Service - Command Line Interface

Provides CLI for interacting with the embedding service locally or remotely.
Can be used with docker exec or directly.

Usage:
    # Local
    python cli.py embed-file data/extracted_events_2025-12-15.jsonl

    # Remote (docker exec)
    docker exec embedding-orchestrator python cli.py embed-file \
        data/input.jsonl

    # Check health
    docker exec embedding-orchestrator python cli.py health

    # Get statistics
    docker exec embedding-orchestrator python cli.py stats
"""

import sys
import json
import time
import click
import requests
from pathlib import Path


# Service endpoints (updated to avoid Stage 2 port conflicts)
API_BASE_URL = "http://localhost:8100"


@click.group()
@click.option('--api-url', default=API_BASE_URL, help='API base URL')
@click.pass_context
def cli(ctx, api_url):
    """Stage 3 Embedding Service CLI"""
    ctx.ensure_object(dict)
    ctx.obj['API_URL'] = api_url


@cli.command()
@click.pass_context
def health(ctx):
    """Check service health"""
    api_url = ctx.obj['API_URL']

    click.echo("Checking service health...")

    try:
        response = requests.get(f"{api_url}/health", timeout=10)

        if response.status_code == 200:
            data = response.json()
            click.echo(
                click.style("✓ Service is HEALTHY", fg='green', bold=True)
            )
            click.echo("\nService Details:")
            click.echo(f"  Status: {data.get('status')}")
            click.echo(f"  Timestamp: {data.get('timestamp')}")

            # Embedding model info
            model_info = data.get('embedding_model', {})
            click.echo("\nEmbedding Model:")
            click.echo(f"  Model: {model_info.get('model_name')}")
            dim = model_info.get('embedding_dimension')
            click.echo(f"  Dimension: {dim}")
            click.echo(f"  Device: {model_info.get('device')}")

            # Storage backends
            backends = data.get('storage_backends', {})
            click.echo("\nStorage Backends:")
            for name, status in backends.items():
                is_healthy = status.get('status') == 'healthy'
                status_icon = "✓" if is_healthy else "✗"
                click.echo(
                    f"  {status_icon} {name}: {status.get('status')}"
                )

            return 0
        else:
            click.echo(
                click.style(
                    f"✗ Service unhealthy: {response.status_code}",
                    fg='red'
                )
            )
            return 1

    except requests.exceptions.ConnectionError:
        click.echo(click.style("✗ Cannot connect to service", fg='red'))
        click.echo(f"   API URL: {api_url}")
        return 1
    except Exception:
        click.echo(click.style("✗ Error occurred", fg='red'))
        return 1


@cli.command()
@click.pass_context
def stats(ctx):
    """Get service statistics"""
    api_url = ctx.obj['API_URL']

    click.echo("Fetching statistics...")

    try:
        response = requests.get(f"{api_url}/statistics", timeout=10)

        if response.status_code == 200:
            data = response.json()

            click.echo(click.style("\nService Statistics", fg='cyan', bold=True))
            click.echo(f"Timestamp: {data.get('timestamp')}")
            click.echo(f"Primary Backend: {data.get('primary_backend')}")

            backends = data.get('backends', {})
            for backend_name, backend_data in backends.items():
                click.echo(f"\n{backend_name.upper()} Backend:")
                click.echo(f"  Total Vectors: {backend_data.get('total_vectors', 0):,}")

                indices = backend_data.get('indices', [])
                if indices:
                    click.echo("  Indices:")
                    for idx in indices:
                        vectors = idx['total_vectors']
                        dim = idx['dimension']
                        click.echo(
                            f"    • {idx['name']}: {vectors:,} "
                            f"vectors ({dim}D)"
                        )

            return 0
        else:
            click.echo(
                click.style(
                    f"✗ Failed to get stats: {response.status_code}",
                    fg='red'
                )
            )
            return 1

    except Exception as e:
        click.echo(click.style(f"✗ Error: {e}", fg='red'))
        return 1


@cli.command()
@click.argument('file_path', type=click.Path(exists=True))
@click.option('--embedding-types', default='document,event,entity', help='Comma-separated embedding types')
@click.option('--batch-size', default=100, help='Batch size for processing')
@click.pass_context
def embed_file(ctx, file_path, embedding_types, batch_size):
    """
    Embed documents from JSONL file

    FILE_PATH: Path to JSONL file with ProcessedDocument objects
    """
    api_url = ctx.obj['API_URL']
    file_path = Path(file_path)

    click.echo(f"Processing file: {file_path}")
    click.echo(f"Embedding types: {embedding_types}")
    click.echo(f"Batch size: {batch_size}")

    # Read and parse JSONL file
    documents = []
    click.echo("\nReading JSONL file...")

    try:
        with open(file_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                    documents.append(doc)
                except json.JSONDecodeError as e:
                    click.echo(click.style(f"  Warning: Invalid JSON at line {line_num}", fg='yellow'))

        click.echo(click.style(f"✓ Loaded {len(documents)} documents", fg='green'))

    except Exception as e:
        click.echo(click.style(f"✗ Error reading file: {e}", fg='red'))
        return 1

    if not documents:
        click.echo(click.style("✗ No valid documents found", fg='red'))
        return 1

    # Submit batch job
    click.echo("\nSubmitting batch job...")

    embedding_type_list = [t.strip() for t in embedding_types.split(',')]

    payload = {
        "documents": documents,
        "embedding_types": embedding_type_list
    }

    try:
        response = requests.post(
            f"{api_url}/api/v1/submit-batch",
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            data = response.json()
            task_id = data.get('task_id')

            click.echo(click.style(f"✓ Batch job submitted", fg='green'))
            click.echo(f"  Task ID: {task_id}")
            click.echo(f"  Total documents: {data.get('total_documents')}")

            # Monitor progress
            click.echo("\nMonitoring progress...")
            with click.progressbar(length=len(documents), label='Processing') as bar:
                last_processed = 0
                while True:
                    time.sleep(2)

                    # Note: Progress tracking would require additional API endpoint
                    # For now, we'll just show the submission was successful
                    bar.update(len(documents) - last_processed)
                    break

            click.echo(click.style("\n✓ Batch processing started", fg='green'))
            click.echo("\nCheck logs with: docker logs embedding-celery-worker -f")
            return 0

        else:
            click.echo(click.style(f"✗ Failed to submit batch: {response.status_code}", fg='red'))
            click.echo(response.text)
            return 1

    except Exception as e:
        click.echo(click.style(f"✗ Error submitting batch: {e}", fg='red'))
        return 1


@cli.command()
@click.argument('document_file', type=click.Path(exists=True))
@click.pass_context
def embed_single(ctx, document_file):
    """
    Embed a single document from JSON file

    DOCUMENT_FILE: Path to JSON file with ProcessedDocument
    """
    api_url = ctx.obj['API_URL']

    click.echo(f"Processing document: {document_file}")

    try:
        with open(document_file, 'r') as f:
            document = json.load(f)

        payload = {
            "document": document,
            "embedding_types": ["document", "event", "entity"]
        }

        click.echo("Sending request...")
        response = requests.post(
            f"{api_url}/api/v1/embed-document",
            json=payload,
            timeout=60
        )

        if response.status_code == 200:
            data = response.json()

            click.echo(click.style("\n✓ Embedding completed", fg='green'))
            click.echo(f"  Document ID: {data.get('document_id')}")
            click.echo(f"  Processing time: {data.get('processing_time_ms'):.2f}ms")
            click.echo(f"  Total vectors: {data.get('total_vectors')}")

            storage_results = data.get('storage_results', {})
            click.echo("\n  Storage Results:")
            for backend, results in storage_results.items():
                click.echo(f"    {backend}:")
                for emb_type, result in results.items():
                    status_icon = "✓" if result.get('success') else "✗"
                    click.echo(f"      {status_icon} {emb_type}: {result.get('inserted', 0)} vectors")

            return 0
        else:
            click.echo(click.style(f"✗ Failed: {response.status_code}", fg='red'))
            click.echo(response.text)
            return 1

    except Exception as e:
        click.echo(click.style(f"✗ Error: {e}", fg='red'))
        return 1


@cli.command()
@click.argument('query_text')
@click.option('--embedding-type', default='event', help='Type of embedding to search')
@click.option('--top-k', default=10, help='Number of results')
@click.pass_context
def search(ctx, query_text, embedding_type, top_k):
    """
    Search for similar embeddings

    QUERY_TEXT: Text to search for
    """
    api_url = ctx.obj['API_URL']

    click.echo(f"Searching for: {query_text}")
    click.echo(f"Type: {embedding_type}")
    click.echo(f"Top K: {top_k}")

    # First, we need to embed the query text
    # This is a simplified version - in production, call an embed endpoint
    click.echo(
        click.style("\nNote: Search requires query embedding", fg='yellow')
    )
    click.echo(
        "This is a placeholder - implement query embedding "
        "endpoint for full functionality"
    )

    return 0


@cli.command()
@click.pass_context
def save_indices(ctx):
    """Save all vector indices to disk"""
    api_url = ctx.obj['API_URL']

    click.echo("Saving indices...")

    try:
        response = requests.post(f"{api_url}/api/v1/save-indices", timeout=60)

        if response.status_code == 200:
            click.echo(click.style("✓ Indices saved successfully", fg='green'))
            return 0
        else:
            click.echo(click.style(f"✗ Failed to save indices", fg='red'))
            return 1

    except Exception as e:
        click.echo(click.style(f"✗ Error: {e}", fg='red'))
        return 1


@cli.command()
@click.pass_context
def load_indices(ctx):
    """Load vector indices from disk"""
    api_url = ctx.obj['API_URL']

    click.echo("Loading indices...")

    try:
        response = requests.post(f"{api_url}/api/v1/load-indices", timeout=60)

        if response.status_code == 200:
            click.echo(click.style("✓ Indices loaded successfully", fg='green'))
            return 0
        else:
            click.echo(click.style(f"✗ Failed to load indices", fg='red'))
            return 1

    except Exception as e:
        click.echo(click.style(f"✗ Error: {e}", fg='red'))
        return 1


@cli.command()
@click.argument('job_id')
@click.pass_context
def job_status(ctx, job_id):
    """
    Get status of a batch job

    JOB_ID: Job identifier to check
    """
    api_url = ctx.obj['API_URL']

    click.echo(f"Fetching status for job {job_id}...")

    try:
        response = requests.get(f"{api_url}/api/v1/jobs/{job_id}", timeout=10)

        if response.status_code == 200:
            data = response.json()

            click.echo(click.style(f"\nJob: {job_id}", fg='cyan', bold=True))
            click.echo(f"Status: {data['status']}")
            processed = data['processed_documents']
            total = data['total_documents']
            progress = data['progress_percent']
            click.echo(f"Progress: {progress:.1f}% ({processed}/{total})")
            click.echo(f"Failed: {data['failed_documents']}")
            click.echo(f"Created: {data['created_at']}")

            if data.get('started_at'):
                click.echo(f"Started: {data['started_at']}")
            if data.get('completed_at'):
                click.echo(f"Completed: {data['completed_at']}")
            if data.get('paused_at'):
                click.echo(f"Paused: {data['paused_at']}")
            if data.get('error_message'):
                click.echo(click.style(f"Error: {data['error_message']}", fg='red'))

            return 0
        elif response.status_code == 404:
            click.echo(click.style(f"✗ Job {job_id} not found", fg='red'))
            return 1
        else:
            click.echo(
                click.style(
                    f"✗ Failed to get status: {response.status_code}",
                    fg='red'
                )
            )
            return 1

    except Exception as e:
        click.echo(click.style(f"✗ Error: {e}", fg='red'))
        return 1


@cli.command()
@click.argument('job_id')
@click.argument('action', type=click.Choice(['pause', 'resume', 'cancel']))
@click.pass_context
def job_action(ctx, job_id, action):
    """
    Perform action on a batch job

    JOB_ID: Job identifier
    ACTION: Action to perform (pause, resume, cancel)
    """
    api_url = ctx.obj['API_URL']

    click.echo(f"Performing '{action}' on job {job_id}...")

    try:
        if action == 'cancel':
            # Use DELETE endpoint
            response = requests.delete(f"{api_url}/api/v1/jobs/{job_id}", timeout=30)
        else:
            # Use PATCH endpoint
            response = requests.patch(
                f"{api_url}/api/v1/jobs/{job_id}",
                json={"action": action},
                timeout=30
            )

        if response.status_code == 200:
            data = response.json()
            if data.get('success'):
                click.echo(click.style(f"✓ {data['message']}", fg='green'))
                click.echo(f"New status: {data.get('new_status', 'unknown')}")
                return 0
            else:
                click.echo(click.style(f"✗ {data['message']}", fg='red'))
                return 1
        else:
            click.echo(click.style(f"✗ Failed: {response.status_code}", fg='red'))
            click.echo(response.text)
            return 1

    except Exception as e:
        click.echo(click.style(f"✗ Error: {e}", fg='red'))
        return 1


@cli.command()
@click.option('--status', help='Filter by status (queued, running, paused, completed, failed, canceled)')
@click.option('--limit', default=20, help='Maximum jobs to show')
@click.pass_context
def list_jobs(ctx, status, limit):
    """List all batch jobs"""
    api_url = ctx.obj['API_URL']

    click.echo("Fetching jobs...")

    try:
        params = {'limit': limit}
        if status:
            params['status'] = status

        response = requests.get(f"{api_url}/api/v1/jobs", params=params, timeout=10)

        if response.status_code == 200:
            data = response.json()
            jobs = data.get('jobs', [])

            if not jobs:
                click.echo("No jobs found")
                return 0

            click.echo(click.style(f"\nFound {len(jobs)} jobs:", fg='cyan', bold=True))

            for job in jobs:
                status_color = {
                    'running': 'green',
                    'completed': 'green',
                    'failed': 'red',
                    'canceled': 'yellow',
                    'paused': 'yellow',
                    'queued': 'blue'
                }.get(job['status'], 'white')

                click.echo(f"\n  Job: {job['job_id']}")
                status_text = click.style(job['status'], fg=status_color)
                click.echo(f"  Status: {status_text}")
                processed = job['processed_documents']
                total = job['total_documents']
                progress = job['progress_percent']
                click.echo(f"  Progress: {progress:.1f}% ({processed}/{total})")
                click.echo(f"  Created: {job['created_at']}")

            return 0
        else:
            click.echo(
                click.style(
                    f"✗ Failed to list jobs: {response.status_code}",
                    fg='red'
                )
            )
            return 1

    except Exception as e:
        click.echo(click.style(f"✗ Error: {e}", fg='red'))
        return 1


@cli.command()
@click.pass_context
def resources(ctx):
    """Get resource utilization statistics"""
    api_url = ctx.obj['API_URL']

    click.echo("Fetching resource stats...")

    try:
        response = requests.get(f"{api_url}/api/v1/resources", timeout=10)

        if response.status_code == 200:
            data = response.json()

            click.echo(click.style("\nResource Utilization", fg='cyan', bold=True))
            click.echo(f"Timestamp: {data.get('timestamp')}")
            click.echo(f"Idle: {data.get('is_idle')}")
            click.echo(f"Model Loaded: {data.get('model_loaded')}")

            click.echo("\nCPU:")
            click.echo(f"  Utilization: {data.get('cpu_percent', 0):.1f}%")
            click.echo(f"  Cores: {data.get('cpu_count', 0)}")

            click.echo("\nRAM:")
            click.echo(f"  Total: {data.get('ram_total_gb', 0):.1f} GB")
            click.echo(f"  Used: {data.get('ram_used_gb', 0):.1f} GB")
            click.echo(f"  Utilization: {data.get('ram_percent', 0):.1f}%")

            if data.get('gpu_available'):
                click.echo("\nGPU:")
                click.echo(f"  Count: {data.get('gpu_count', 0)}")
                util = data.get('gpu_utilization_percent', 0)
                temp = data.get('gpu_temperature_c', 0)
                mem_total = data.get('gpu_memory_total_mb', 0)
                mem_used = data.get('gpu_memory_used_mb', 0)
                click.echo(f"  Utilization: {util:.1f}%")
                click.echo(f"  Temperature: {temp:.1f}°C")
                click.echo(f"  Memory Total: {mem_total:.0f} MB")
                click.echo(f"  Memory Used: {mem_used:.0f} MB")
            else:
                click.echo("\nGPU: Not available")

            return 0
        else:
            click.echo(
                click.style(
                    f"✗ Failed to get stats: {response.status_code}",
                    fg='red'
                )
            )
            return 1

    except Exception as e:
        click.echo(click.style(f"✗ Error: {e}", fg='red'))
        return 1


@cli.command()
def version():
    """Show version information"""
    click.echo("Stage 3 Embedding Service CLI")
    click.echo("Version: 1.0.0")
    click.echo("Python: " + sys.version.split()[0])


if __name__ == '__main__':
    sys.exit(cli(obj={}))

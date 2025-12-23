"""
JSONL Input Adapter.

Reads ProcessedDocument objects from JSONL files output by Stage 2.
Supports batch reading and streaming for large files.
"""

import json
import logging
from typing import Iterator, List
from pathlib import Path

from src.schemas.data_models import ProcessedDocument

logger = logging.getLogger(__name__)


class JSONLAdapter:
    """
    Adapter for reading ProcessedDocument from JSONL files.

    Supports:
    - Batch reading (load all documents into memory)
    - Streaming (iterate over documents one at a time)
    - Error handling (skip invalid documents)
    - Progress tracking
    """

    def __init__(self, file_path: str, skip_invalid: bool = True):
        """
        Initialize JSONL adapter.

        Args:
            file_path: Path to JSONL file
            skip_invalid: Whether to skip invalid documents or raise error
        """
        self.file_path = Path(file_path)
        self.skip_invalid = skip_invalid

        if not self.file_path.exists():
            raise FileNotFoundError(f"JSONL file not found: {file_path}")

        logger.info(f"Initialized JSONLAdapter for {file_path}")

    def read_all(self) -> List[ProcessedDocument]:
        """
        Read all documents from JSONL file into memory.

        Use for small to medium files. For large files, use stream() instead.

        Returns:
            List of ProcessedDocument objects
        """
        documents = []
        errors = 0

        logger.info(f"Reading all documents from {self.file_path}")

        with open(self.file_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                    doc = ProcessedDocument(**data)
                    documents.append(doc)

                except json.JSONDecodeError as e:
                    errors += 1
                    logger.error(f"JSON decode error at line {line_num}: {e}")
                    if not self.skip_invalid:
                        raise

                except Exception as e:
                    errors += 1
                    logger.error(f"Validation error at line {line_num}: {e}")
                    if not self.skip_invalid:
                        raise

        logger.info(
            f"Read {len(documents)} documents from {self.file_path} ({errors} errors skipped)"
        )
        return documents

    def stream(self) -> Iterator[ProcessedDocument]:
        """
        Stream documents from JSONL file one at a time.

        Use for large files to avoid loading entire file into memory.

        Yields:
            ProcessedDocument objects one at a time
        """
        logger.info(f"Streaming documents from {self.file_path}")

        with open(self.file_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                    doc = ProcessedDocument(**data)
                    yield doc

                except json.JSONDecodeError as e:
                    logger.error(f"JSON decode error at line {line_num}: {e}")
                    if not self.skip_invalid:
                        raise

                except Exception as e:
                    logger.error(f"Validation error at line {line_num}: {e}")
                    if not self.skip_invalid:
                        raise

    def read_batch(self, batch_size: int) -> Iterator[List[ProcessedDocument]]:
        """
        Read documents in batches.

        Args:
            batch_size: Number of documents per batch

        Yields:
            Lists of ProcessedDocument objects
        """
        logger.info(f"Reading documents in batches of {batch_size} from {self.file_path}")

        batch = []
        for doc in self.stream():
            batch.append(doc)

            if len(batch) >= batch_size:
                yield batch
                batch = []

        # Yield remaining documents
        if batch:
            yield batch

    def count_documents(self) -> int:
        """
        Count total number of valid documents in file.

        Returns:
            Number of valid documents
        """
        count = 0
        with open(self.file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        json.loads(line)
                        count += 1
                    except json.JSONDecodeError:
                        if not self.skip_invalid:
                            raise

        return count

    @staticmethod
    def find_jsonl_files(directory: str, pattern: str = "*.jsonl") -> List[Path]:
        """
        Find all JSONL files in a directory matching a pattern.

        Args:
            directory: Directory to search
            pattern: Glob pattern (default: *.jsonl)

        Returns:
            List of Path objects
        """
        dir_path = Path(directory)
        if not dir_path.exists():
            logger.error(f"Directory not found: {directory}")
            return []

        files = list(dir_path.glob(pattern))
        logger.info(f"Found {len(files)} JSONL files in {directory}")
        return files


class MultiJSONLAdapter:
    """
    Adapter for reading from multiple JSONL files.

    Useful for processing batches of files from Stage 2.
    """

    def __init__(self, file_paths: List[str], skip_invalid: bool = True):
        """
        Initialize multi-file JSONL adapter.

        Args:
            file_paths: List of JSONL file paths
            skip_invalid: Whether to skip invalid documents
        """
        self.file_paths = [Path(p) for p in file_paths]
        self.skip_invalid = skip_invalid

        # Validate files exist
        missing = [str(p) for p in self.file_paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"JSONL files not found: {missing}")

        logger.info(f"Initialized MultiJSONLAdapter with {len(self.file_paths)} files")

    def stream_all(self) -> Iterator[ProcessedDocument]:
        """
        Stream documents from all files sequentially.

        Yields:
            ProcessedDocument objects from all files
        """
        for file_path in self.file_paths:
            logger.info(f"Streaming from {file_path}")
            adapter = JSONLAdapter(str(file_path), skip_invalid=self.skip_invalid)

            for doc in adapter.stream():
                yield doc

    def read_all(self) -> List[ProcessedDocument]:
        """
        Read all documents from all files.

        Returns:
            List of ProcessedDocument objects from all files
        """
        all_documents = []

        for file_path in self.file_paths:
            logger.info(f"Reading from {file_path}")
            adapter = JSONLAdapter(str(file_path), skip_invalid=self.skip_invalid)
            documents = adapter.read_all()
            all_documents.extend(documents)

        logger.info(f"Read total of {len(all_documents)} documents from {len(self.file_paths)} files")
        return all_documents

    def count_total_documents(self) -> int:
        """
        Count total documents across all files.

        Returns:
            Total number of valid documents
        """
        total = 0
        for file_path in self.file_paths:
            adapter = JSONLAdapter(str(file_path), skip_invalid=self.skip_invalid)
            total += adapter.count_documents()

        return total

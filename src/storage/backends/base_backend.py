"""
Abstract base class for vector storage backends.

Defines the interface that all vector storage backends must implement.
Supports FAISS (local), Pinecone (cloud), and extensibility for future backends.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
import logging

from src.schemas.data_models import (
    EmbeddingVector,
    VectorIndexMetadata,
    VectorSearchRequest,
    VectorSearchResult,
)

logger = logging.getLogger(__name__)


class VectorStorageBackend(ABC):
    """
    Abstract base class for vector storage backends.

    All storage backends (FAISS, Pinecone, etc.) must implement this interface
    to ensure consistent behavior and interchangeability.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the storage backend.

        Args:
            config: Configuration dictionary specific to this backend
        """
        self.config = config
        self.backend_name = self.__class__.__name__
        logger.info(f"Initializing {self.backend_name} with config: {config}")

    @abstractmethod
    def create_index(
        self, index_name: str, dimension: int, metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Create a new vector index.

        Args:
            index_name: Name of the index to create
            dimension: Dimensionality of vectors (e.g., 768)
            metadata: Optional metadata for the index

        Returns:
            True if successful, False otherwise
        """
        pass

    @abstractmethod
    def insert_vectors(
        self, index_name: str, vectors: List[EmbeddingVector]
    ) -> Dict[str, Any]:
        """
        Insert vectors into an index.

        Args:
            index_name: Name of the index
            vectors: List of EmbeddingVector objects to insert

        Returns:
            Dictionary with insertion statistics (count, failed, time, etc.)
        """
        pass

    @abstractmethod
    def search(
        self, index_name: str, query: VectorSearchRequest
    ) -> List[VectorSearchResult]:
        """
        Search for similar vectors in an index.

        Args:
            index_name: Name of the index to search
            query: VectorSearchRequest with query vector and parameters

        Returns:
            List of VectorSearchResult objects
        """
        pass

    @abstractmethod
    def get_vector(self, index_name: str, vector_id: str) -> Optional[EmbeddingVector]:
        """
        Retrieve a specific vector by ID.

        Args:
            index_name: Name of the index
            vector_id: ID of the vector to retrieve

        Returns:
            EmbeddingVector if found, None otherwise
        """
        pass

    @abstractmethod
    def delete_vectors(self, index_name: str, vector_ids: List[str]) -> Dict[str, Any]:
        """
        Delete vectors from an index.

        Args:
            index_name: Name of the index
            vector_ids: List of vector IDs to delete

        Returns:
            Dictionary with deletion statistics
        """
        pass

    @abstractmethod
    def get_index_metadata(self, index_name: str) -> Optional[VectorIndexMetadata]:
        """
        Get metadata for an index.

        Args:
            index_name: Name of the index

        Returns:
            VectorIndexMetadata if index exists, None otherwise
        """
        pass

    @abstractmethod
    def list_indices(self) -> List[str]:
        """
        List all available indices.

        Returns:
            List of index names
        """
        pass

    @abstractmethod
    def delete_index(self, index_name: str) -> bool:
        """
        Delete an entire index.

        Args:
            index_name: Name of the index to delete

        Returns:
            True if successful, False otherwise
        """
        pass

    @abstractmethod
    def save_index(self, index_name: str, path: str) -> bool:
        """
        Save index to disk (for local backends like FAISS).

        Args:
            index_name: Name of the index
            path: File path to save to

        Returns:
            True if successful, False otherwise
        """
        pass

    @abstractmethod
    def load_index(self, index_name: str, path: str) -> bool:
        """
        Load index from disk (for local backends like FAISS).

        Args:
            index_name: Name of the index
            path: File path to load from

        Returns:
            True if successful, False otherwise
        """
        pass

    def health_check(self) -> Dict[str, Any]:
        """
        Check the health status of the backend.

        Returns:
            Dictionary with health status information
        """
        try:
            indices = self.list_indices()
            return {
                "backend": self.backend_name,
                "status": "healthy",
                "indices_count": len(indices),
                "indices": indices,
            }
        except Exception as e:
            logger.error(f"Health check failed for {self.backend_name}: {e}")
            return {
                "backend": self.backend_name,
                "status": "unhealthy",
                "error": str(e),
            }

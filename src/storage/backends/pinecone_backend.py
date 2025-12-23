"""
Pinecone Vector Storage Backend.

Implements cloud-based vector storage using Pinecone.
Provides managed, scalable vector database with built-in metadata filtering.
"""

import time
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

from src.storage.backends.base_backend import VectorStorageBackend
from src.schemas.data_models import (
    EmbeddingVector,
    VectorIndexMetadata,
    VectorSearchRequest,
    VectorSearchResult,
)

logger = logging.getLogger(__name__)

# Pinecone is optional dependency
try:
    import pinecone
    from pinecone import Pinecone, ServerlessSpec

    PINECONE_AVAILABLE = True
except ImportError:
    PINECONE_AVAILABLE = False
    logger.warning("Pinecone not installed. Install with: pip install pinecone-client")


class PineconeBackend(VectorStorageBackend):
    """
    Pinecone-based vector storage backend.

    Features:
    - Cloud-based managed service (no infrastructure management)
    - Automatic scaling and high availability
    - Built-in metadata filtering
    - Real-time updates
    - Global deployment options

    Requires:
    - Pinecone API key
    - Pinecone environment (e.g., us-west1-gcp)
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Pinecone backend.

        Args:
            config: Configuration with keys:
                - api_key: Pinecone API key
                - environment: Pinecone environment (e.g., us-west1-gcp)
                - cloud: Cloud provider (aws, gcp, azure)
                - region: Cloud region
        """
        if not PINECONE_AVAILABLE:
            raise ImportError(
                "Pinecone is not installed. Install with: pip install pinecone-client"
            )

        super().__init__(config)

        self.api_key = config.get("api_key")
        self.environment = config.get("environment", "us-west1-gcp")
        self.cloud = config.get("cloud", "aws")
        self.region = config.get("region", "us-east-1")

        if not self.api_key:
            raise ValueError("Pinecone API key is required")

        # Initialize Pinecone client
        try:
            self.pc = Pinecone(api_key=self.api_key)
            logger.info(f"Pinecone client initialized (environment: {self.environment})")
        except Exception as e:
            logger.error(f"Failed to initialize Pinecone client: {e}")
            raise

        # Cache for index objects
        self.index_cache = {}

    def create_index(
        self, index_name: str, dimension: int, metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Create a new Pinecone index."""
        try:
            # Check if index already exists
            existing_indices = self.pc.list_indexes()
            if index_name in [idx.name for idx in existing_indices]:
                logger.warning(f"Index {index_name} already exists in Pinecone")
                return False

            # Create serverless index
            self.pc.create_index(
                name=index_name,
                dimension=dimension,
                metric="cosine",  # cosine similarity (standard for embeddings)
                spec=ServerlessSpec(cloud=self.cloud, region=self.region),
            )

            logger.info(
                f"Created Pinecone index: {index_name} (dimension: {dimension}, region: {self.region})"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to create Pinecone index {index_name}: {e}")
            return False

    def insert_vectors(
        self, index_name: str, vectors: List[EmbeddingVector]
    ) -> Dict[str, Any]:
        """Insert vectors into Pinecone index."""
        start_time = time.time()

        try:
            index = self._get_index(index_name)
            if not index:
                return {
                    "success": False,
                    "error": f"Index {index_name} does not exist",
                    "inserted": 0,
                }

            # Prepare vectors for Pinecone format
            pinecone_vectors = []
            for v in vectors:
                pinecone_vectors.append(
                    {
                        "id": v.vector_id,
                        "values": v.vector,
                        "metadata": {
                            "source_id": v.source_id,
                            "embedding_type": v.embedding_type,
                            **v.metadata,  # Include all custom metadata
                        },
                    }
                )

            # Upsert vectors (batch size: 100 for optimal performance)
            batch_size = 100
            for i in range(0, len(pinecone_vectors), batch_size):
                batch = pinecone_vectors[i : i + batch_size]
                index.upsert(vectors=batch)

            elapsed_time = (time.time() - start_time) * 1000
            logger.info(
                f"Inserted {len(vectors)} vectors into Pinecone index {index_name} in {elapsed_time:.2f}ms"
            )

            return {
                "success": True,
                "inserted": len(vectors),
                "time_ms": elapsed_time,
            }

        except Exception as e:
            logger.error(f"Failed to insert vectors into Pinecone index {index_name}: {e}")
            return {
                "success": False,
                "error": str(e),
                "inserted": 0,
            }

    def search(
        self, index_name: str, query: VectorSearchRequest
    ) -> List[VectorSearchResult]:
        """Search for similar vectors in Pinecone index."""
        try:
            start_time = time.time()
            index = self._get_index(index_name)
            if not index:
                logger.error(f"Index {index_name} does not exist")
                return []

            # Build filter from metadata
            pinecone_filter = {}
            if query.filter_metadata:
                pinecone_filter.update(query.filter_metadata)
            if query.embedding_type:
                pinecone_filter["embedding_type"] = query.embedding_type

            # Search
            search_results = index.query(
                vector=query.query_vector,
                top_k=query.top_k,
                filter=pinecone_filter if pinecone_filter else None,
                include_metadata=True,
            )

            # Convert to VectorSearchResult format
            results = []
            for match in search_results.matches:
                metadata = match.metadata or {}

                result = VectorSearchResult(
                    vector_id=match.id,
                    source_id=metadata.get("source_id", ""),
                    embedding_type=metadata.get("embedding_type", ""),
                    similarity_score=float(match.score),
                    metadata={
                        k: v
                        for k, v in metadata.items()
                        if k not in ["source_id", "embedding_type"]
                    },
                )
                results.append(result)

            search_time = (time.time() - start_time) * 1000
            logger.debug(
                f"Pinecone search in {index_name} returned {len(results)} results in {search_time:.2f}ms"
            )

            return results

        except Exception as e:
            logger.error(f"Pinecone search failed in {index_name}: {e}")
            return []

    def get_vector(self, index_name: str, vector_id: str) -> Optional[EmbeddingVector]:
        """Retrieve a specific vector by ID from Pinecone."""
        try:
            index = self._get_index(index_name)
            if not index:
                return None

            # Fetch vector by ID
            fetch_result = index.fetch(ids=[vector_id])

            if vector_id not in fetch_result.vectors:
                return None

            vector_data = fetch_result.vectors[vector_id]
            metadata = vector_data.metadata or {}

            return EmbeddingVector(
                vector_id=vector_id,
                vector=vector_data.values,
                embedding_type=metadata.get("embedding_type", ""),
                source_id=metadata.get("source_id", ""),
                metadata={
                    k: v
                    for k, v in metadata.items()
                    if k not in ["source_id", "embedding_type"]
                },
            )

        except Exception as e:
            logger.error(
                f"Failed to retrieve vector {vector_id} from Pinecone index {index_name}: {e}"
            )
            return None

    def delete_vectors(self, index_name: str, vector_ids: List[str]) -> Dict[str, Any]:
        """Delete vectors from Pinecone index."""
        try:
            index = self._get_index(index_name)
            if not index:
                return {"success": False, "error": f"Index {index_name} does not exist"}

            # Delete vectors by IDs
            index.delete(ids=vector_ids)

            logger.info(f"Deleted {len(vector_ids)} vectors from Pinecone index {index_name}")

            return {
                "success": True,
                "deleted": len(vector_ids),
            }

        except Exception as e:
            logger.error(f"Failed to delete vectors from Pinecone index {index_name}: {e}")
            return {"success": False, "error": str(e)}

    def get_index_metadata(self, index_name: str) -> Optional[VectorIndexMetadata]:
        """Get metadata for a Pinecone index."""
        try:
            index = self._get_index(index_name)
            if not index:
                return None

            # Get index stats
            stats = index.describe_index_stats()

            return VectorIndexMetadata(
                index_name=index_name,
                index_type="pinecone",
                dimension=stats.dimension,
                total_vectors=stats.total_vector_count,
                metadata={
                    "namespaces": stats.namespaces,
                    "cloud": self.cloud,
                    "region": self.region,
                },
            )

        except Exception as e:
            logger.error(f"Failed to get metadata for Pinecone index {index_name}: {e}")
            return None

    def list_indices(self) -> List[str]:
        """List all Pinecone indices."""
        try:
            indices = self.pc.list_indexes()
            return [idx.name for idx in indices]
        except Exception as e:
            logger.error(f"Failed to list Pinecone indices: {e}")
            return []

    def delete_index(self, index_name: str) -> bool:
        """Delete a Pinecone index."""
        try:
            self.pc.delete_index(index_name)

            # Remove from cache
            if index_name in self.index_cache:
                del self.index_cache[index_name]

            logger.info(f"Deleted Pinecone index {index_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to delete Pinecone index {index_name}: {e}")
            return False

    def save_index(self, index_name: str, path: str = None) -> bool:
        """
        Save Pinecone index.

        Note: Pinecone is cloud-based and doesn't require manual saving.
        This method is a no-op for compatibility with the backend interface.
        """
        logger.info(
            f"Pinecone index {index_name} is cloud-based and automatically persisted"
        )
        return True

    def load_index(self, index_name: str, path: str = None) -> bool:
        """
        Load Pinecone index.

        Note: Pinecone indices are always available in the cloud.
        This method just verifies the index exists.
        """
        try:
            index = self._get_index(index_name)
            if index:
                logger.info(f"Pinecone index {index_name} is available")
                return True
            else:
                logger.error(f"Pinecone index {index_name} not found")
                return False
        except Exception as e:
            logger.error(f"Failed to load Pinecone index {index_name}: {e}")
            return False

    def _get_index(self, index_name: str):
        """Get or create an index connection (cached)."""
        if index_name not in self.index_cache:
            try:
                self.index_cache[index_name] = self.pc.Index(index_name)
            except Exception as e:
                logger.error(f"Failed to connect to Pinecone index {index_name}: {e}")
                return None

        return self.index_cache[index_name]

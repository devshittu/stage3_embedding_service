"""
FAISS Vector Storage Backend.

Implements local vector storage using Facebook AI Similarity Search (FAISS).
Optimized for large-scale similarity search with GPU acceleration support.
"""

import os
import json
import time
import logging
from typing import List, Dict, Any, Optional
import numpy as np
import faiss

from src.storage.backends.base_backend import VectorStorageBackend
from src.schemas.data_models import (
    EmbeddingVector,
    VectorIndexMetadata,
    VectorSearchRequest,
    VectorSearchResult,
)

logger = logging.getLogger(__name__)


class FAISSBackend(VectorStorageBackend):
    """
    FAISS-based vector storage backend.

    Features:
    - Local storage (no external dependencies)
    - GPU acceleration support
    - Efficient similarity search (IVF, PQ, HNSW)
    - Metadata storage alongside vectors
    - Persistent storage to disk
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize FAISS backend.

        Args:
            config: Configuration with keys:
                - storage_dir: Directory to store indices
                - use_gpu: Whether to use GPU acceleration
                - index_type: Type of index (flat, ivf, hnsw)
                - nlist: Number of clusters for IVF (default: 100)
        """
        super().__init__(config)

        self.storage_dir = config.get("storage_dir", "data/vector_indices")
        self.use_gpu = config.get("use_gpu", True)
        self.index_type = config.get("index_type", "flat")
        self.nlist = config.get("nlist", 100)  # For IVF indices

        # Create storage directory
        os.makedirs(self.storage_dir, exist_ok=True)

        # In-memory index storage
        self.indices = {}  # index_name -> faiss.Index
        self.metadata_store = {}  # index_name -> {vector_id -> metadata}
        self.id_map = {}  # index_name -> {vector_id -> internal_id}
        self.reverse_id_map = {}  # index_name -> {internal_id -> vector_id}

        # GPU resources
        self.gpu_resources = None
        if self.use_gpu and faiss.get_num_gpus() > 0:
            logger.info(f"FAISS GPU support enabled. GPUs available: {faiss.get_num_gpus()}")
            self.gpu_resources = faiss.StandardGpuResources()
        else:
            logger.info("FAISS running on CPU")
            self.use_gpu = False

    def create_index(
        self, index_name: str, dimension: int, metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Create a new FAISS index."""
        try:
            if index_name in self.indices:
                logger.warning(f"Index {index_name} already exists")
                return False

            # Create FAISS index based on type
            if self.index_type == "flat":
                # Flat L2 index (exact search, best quality)
                index = faiss.IndexFlatL2(dimension)
            elif self.index_type == "ivf":
                # IVF index (approximate search, faster)
                quantizer = faiss.IndexFlatL2(dimension)
                index = faiss.IndexIVFFlat(quantizer, dimension, self.nlist)
            elif self.index_type == "hnsw":
                # HNSW index (hierarchical navigable small world)
                index = faiss.IndexHNSWFlat(dimension, 32)
            else:
                logger.error(f"Unknown index type: {self.index_type}")
                return False

            # Move to GPU if available
            if self.use_gpu:
                index = faiss.index_cpu_to_gpu(self.gpu_resources, 0, index)

            self.indices[index_name] = index
            self.metadata_store[index_name] = {}
            self.id_map[index_name] = {}
            self.reverse_id_map[index_name] = {}

            logger.info(f"Created FAISS index: {index_name} (dimension: {dimension}, type: {self.index_type})")
            return True

        except Exception as e:
            logger.error(f"Failed to create index {index_name}: {e}")
            return False

    def insert_vectors(
        self, index_name: str, vectors: List[EmbeddingVector]
    ) -> Dict[str, Any]:
        """Insert vectors into FAISS index."""
        start_time = time.time()

        if index_name not in self.indices:
            return {
                "success": False,
                "error": f"Index {index_name} does not exist",
                "inserted": 0,
            }

        try:
            index = self.indices[index_name]
            metadata_store = self.metadata_store[index_name]
            id_map = self.id_map[index_name]
            reverse_id_map = self.reverse_id_map[index_name]

            # Prepare vectors for insertion
            vector_array = np.array([v.vector for v in vectors], dtype=np.float32)

            # Train index if needed (for IVF)
            if self.index_type == "ivf" and not index.is_trained:
                logger.info(f"Training IVF index {index_name}...")
                index.train(vector_array)

            # Get current size for ID mapping
            current_size = index.ntotal

            # Insert vectors
            index.add(vector_array)

            # Store metadata and create ID mappings
            for i, embedding_vector in enumerate(vectors):
                internal_id = current_size + i
                vector_id = embedding_vector.vector_id

                id_map[vector_id] = internal_id
                reverse_id_map[internal_id] = vector_id

                metadata_store[vector_id] = {
                    "source_id": embedding_vector.source_id,
                    "embedding_type": embedding_vector.embedding_type,
                    "metadata": embedding_vector.metadata,
                }

            elapsed_time = (time.time() - start_time) * 1000
            logger.info(
                f"Inserted {len(vectors)} vectors into {index_name} in {elapsed_time:.2f}ms"
            )

            return {
                "success": True,
                "inserted": len(vectors),
                "total_vectors": index.ntotal,
                "time_ms": elapsed_time,
            }

        except Exception as e:
            logger.error(f"Failed to insert vectors into {index_name}: {e}")
            return {
                "success": False,
                "error": str(e),
                "inserted": 0,
            }

    def search(
        self, index_name: str, query: VectorSearchRequest
    ) -> List[VectorSearchResult]:
        """Search for similar vectors in FAISS index."""
        if index_name not in self.indices:
            logger.error(f"Index {index_name} does not exist")
            return []

        try:
            start_time = time.time()
            index = self.indices[index_name]
            metadata_store = self.metadata_store[index_name]
            reverse_id_map = self.reverse_id_map[index_name]

            # Prepare query vector
            query_vector = np.array([query.query_vector], dtype=np.float32)

            # Search
            distances, indices = index.search(query_vector, query.top_k)

            # Convert results
            results = []
            for i, (distance, internal_id) in enumerate(zip(distances[0], indices[0])):
                if internal_id == -1:  # FAISS returns -1 for empty slots
                    continue

                vector_id = reverse_id_map.get(internal_id)
                if not vector_id:
                    continue

                vector_metadata = metadata_store.get(vector_id, {})

                # Apply metadata filters if provided
                if query.filter_metadata:
                    if not self._matches_filters(vector_metadata, query.filter_metadata):
                        continue

                # Apply embedding type filter
                if query.embedding_type:
                    if vector_metadata.get("embedding_type") != query.embedding_type:
                        continue

                # Convert L2 distance to similarity score (1 / (1 + distance))
                similarity_score = 1.0 / (1.0 + float(distance))

                result = VectorSearchResult(
                    vector_id=vector_id,
                    source_id=vector_metadata.get("source_id", ""),
                    embedding_type=vector_metadata.get("embedding_type", ""),
                    similarity_score=similarity_score,
                    metadata=vector_metadata.get("metadata", {}),
                )
                results.append(result)

            search_time = (time.time() - start_time) * 1000
            logger.debug(
                f"Search in {index_name} returned {len(results)} results in {search_time:.2f}ms"
            )

            return results[:query.top_k]  # Ensure we don't exceed top_k after filtering

        except Exception as e:
            logger.error(f"Search failed in {index_name}: {e}")
            return []

    def get_vector(self, index_name: str, vector_id: str) -> Optional[EmbeddingVector]:
        """Retrieve a specific vector by ID."""
        if index_name not in self.indices:
            return None

        try:
            id_map = self.id_map[index_name]
            metadata_store = self.metadata_store[index_name]
            index = self.indices[index_name]

            internal_id = id_map.get(vector_id)
            if internal_id is None:
                return None

            # Reconstruct vector (move to CPU if on GPU)
            if self.use_gpu:
                index_cpu = faiss.index_gpu_to_cpu(index)
                vector = index_cpu.reconstruct(internal_id)
            else:
                vector = index.reconstruct(internal_id)

            vector_metadata = metadata_store.get(vector_id, {})

            return EmbeddingVector(
                vector_id=vector_id,
                vector=vector.tolist(),
                embedding_type=vector_metadata.get("embedding_type", ""),
                source_id=vector_metadata.get("source_id", ""),
                metadata=vector_metadata.get("metadata", {}),
            )

        except Exception as e:
            logger.error(f"Failed to retrieve vector {vector_id} from {index_name}: {e}")
            return None

    def delete_vectors(self, index_name: str, vector_ids: List[str]) -> Dict[str, Any]:
        """
        Delete vectors from FAISS index.

        Note: FAISS doesn't support efficient deletion. This implementation
        marks vectors as deleted but doesn't actually remove them.
        For true deletion, rebuild the index without these vectors.
        """
        if index_name not in self.indices:
            return {"success": False, "error": f"Index {index_name} does not exist"}

        try:
            metadata_store = self.metadata_store[index_name]
            id_map = self.id_map[index_name]
            reverse_id_map = self.reverse_id_map[index_name]

            deleted = 0
            for vector_id in vector_ids:
                if vector_id in metadata_store:
                    internal_id = id_map.get(vector_id)

                    # Remove from metadata and ID maps
                    del metadata_store[vector_id]
                    if vector_id in id_map:
                        del id_map[vector_id]
                    if internal_id in reverse_id_map:
                        del reverse_id_map[internal_id]

                    deleted += 1

            logger.info(f"Marked {deleted} vectors as deleted in {index_name}")

            return {
                "success": True,
                "deleted": deleted,
                "note": "FAISS deletion is logical. Rebuild index for physical deletion.",
            }

        except Exception as e:
            logger.error(f"Failed to delete vectors from {index_name}: {e}")
            return {"success": False, "error": str(e)}

    def get_index_metadata(self, index_name: str) -> Optional[VectorIndexMetadata]:
        """Get metadata for a FAISS index."""
        if index_name not in self.indices:
            return None

        try:
            index = self.indices[index_name]

            # Move to CPU to get dimension if on GPU
            if self.use_gpu:
                dimension = faiss.index_gpu_to_cpu(index).d
            else:
                dimension = index.d

            return VectorIndexMetadata(
                index_name=index_name,
                index_type="faiss",
                dimension=dimension,
                total_vectors=index.ntotal,
                metadata={
                    "index_type": self.index_type,
                    "use_gpu": self.use_gpu,
                    "is_trained": index.is_trained,
                },
            )

        except Exception as e:
            logger.error(f"Failed to get metadata for {index_name}: {e}")
            return None

    def list_indices(self) -> List[str]:
        """List all FAISS indices."""
        return list(self.indices.keys())

    def delete_index(self, index_name: str) -> bool:
        """Delete a FAISS index."""
        if index_name not in self.indices:
            return False

        try:
            del self.indices[index_name]
            del self.metadata_store[index_name]
            del self.id_map[index_name]
            del self.reverse_id_map[index_name]

            # Delete saved files
            index_path = os.path.join(self.storage_dir, f"{index_name}.index")
            metadata_path = os.path.join(self.storage_dir, f"{index_name}_metadata.json")

            if os.path.exists(index_path):
                os.remove(index_path)
            if os.path.exists(metadata_path):
                os.remove(metadata_path)

            logger.info(f"Deleted index {index_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to delete index {index_name}: {e}")
            return False

    def save_index(self, index_name: str, path: str = None) -> bool:
        """Save FAISS index to disk."""
        if index_name not in self.indices:
            return False

        try:
            if path is None:
                path = os.path.join(self.storage_dir, f"{index_name}.index")

            index = self.indices[index_name]

            # Move to CPU before saving if on GPU
            if self.use_gpu:
                index_cpu = faiss.index_gpu_to_cpu(index)
                faiss.write_index(index_cpu, path)
            else:
                faiss.write_index(index, path)

            # Save metadata
            metadata_path = path.replace(".index", "_metadata.json")
            metadata_data = {
                "metadata_store": self.metadata_store[index_name],
                "id_map": self.id_map[index_name],
                "reverse_id_map": {str(k): v for k, v in self.reverse_id_map[index_name].items()},
            }

            with open(metadata_path, "w") as f:
                json.dump(metadata_data, f)

            logger.info(f"Saved index {index_name} to {path}")
            return True

        except Exception as e:
            logger.error(f"Failed to save index {index_name}: {e}")
            return False

    def load_index(self, index_name: str, path: str = None) -> bool:
        """Load FAISS index from disk."""
        try:
            if path is None:
                path = os.path.join(self.storage_dir, f"{index_name}.index")

            if not os.path.exists(path):
                logger.error(f"Index file not found: {path}")
                return False

            # Load index
            index = faiss.read_index(path)

            # Move to GPU if enabled
            if self.use_gpu:
                index = faiss.index_cpu_to_gpu(self.gpu_resources, 0, index)

            self.indices[index_name] = index

            # Load metadata
            metadata_path = path.replace(".index", "_metadata.json")
            if os.path.exists(metadata_path):
                with open(metadata_path, "r") as f:
                    metadata_data = json.load(f)

                self.metadata_store[index_name] = metadata_data.get("metadata_store", {})
                self.id_map[index_name] = metadata_data.get("id_map", {})
                # Convert string keys back to int for reverse_id_map
                self.reverse_id_map[index_name] = {
                    int(k): v for k, v in metadata_data.get("reverse_id_map", {}).items()
                }
            else:
                self.metadata_store[index_name] = {}
                self.id_map[index_name] = {}
                self.reverse_id_map[index_name] = {}

            logger.info(f"Loaded index {index_name} from {path}")
            return True

        except Exception as e:
            logger.error(f"Failed to load index {index_name}: {e}")
            return False

    def _matches_filters(self, vector_metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        """Check if vector metadata matches the given filters."""
        for key, value in filters.items():
            metadata_value = vector_metadata.get("metadata", {}).get(key)
            if metadata_value != value:
                return False
        return True

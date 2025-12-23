"""
Vector Storage Manager.

Provides unified interface for managing multiple vector storage backends.
Supports simultaneous writes to multiple backends for redundancy.
"""

import logging
from typing import List, Dict, Any, Optional

from src.storage.backends.base_backend import VectorStorageBackend
from src.storage.backends.faiss_backend import FAISSBackend
from src.storage.backends.pinecone_backend import PineconeBackend
from src.schemas.data_models import (
    EmbeddedDocument,
    EmbeddingVector,
    VectorSearchRequest,
    VectorSearchResult,
)

logger = logging.getLogger(__name__)


class VectorStorageManager:
    """
    Manages multiple vector storage backends with a unified interface.

    Features:
    - Multi-backend support (FAISS, Pinecone)
    - Automatic backend selection
    - Simultaneous writes for redundancy
    - Error isolation (failure in one backend doesn't affect others)
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize vector storage manager.

        Args:
            config: Configuration dictionary with backend settings
        """
        self.config = config
        self.backends: Dict[str, VectorStorageBackend] = {}
        self.enabled_backends = config.get("enabled_backends", ["faiss"])
        self.primary_backend = config.get("primary_backend", "faiss")

        logger.info(f"Initializing VectorStorageManager with backends: {self.enabled_backends}")

        # Initialize enabled backends
        self._initialize_backends()

    def _initialize_backends(self):
        """Initialize configured storage backends."""
        for backend_name in self.enabled_backends:
            try:
                if backend_name == "faiss":
                    backend_config = self.config.get("faiss", {})
                    self.backends["faiss"] = FAISSBackend(backend_config)
                    logger.info("FAISS backend initialized")

                elif backend_name == "pinecone":
                    backend_config = self.config.get("pinecone", {})
                    self.backends["pinecone"] = PineconeBackend(backend_config)
                    logger.info("Pinecone backend initialized")

                else:
                    logger.warning(f"Unknown backend: {backend_name}")

            except Exception as e:
                logger.error(f"Failed to initialize {backend_name} backend: {e}")

        if not self.backends:
            raise RuntimeError("No storage backends initialized successfully")

    def store_embedded_document(
        self, embedded_doc: EmbeddedDocument
    ) -> Dict[str, Dict[str, Any]]:
        """
        Store all embeddings from an EmbeddedDocument.

        Creates separate indices for each embedding type (document, event, entity, storyline)
        and stores vectors in all enabled backends.

        Args:
            embedded_doc: EmbeddedDocument with all embeddings

        Returns:
            Dictionary mapping backend names to storage results
        """
        results = {}

        # Define index names by embedding type
        index_names = {
            "document": "documents",
            "event": "events",
            "entity": "entities",
            "storyline": "storylines",
        }

        # Collect all vectors by type
        vectors_by_type = {
            "document": [],
            "event": [],
            "entity": [],
            "storyline": [],
        }

        # Document embedding
        if embedded_doc.document_embedding:
            vectors_by_type["document"].append(
                EmbeddingVector(
                    vector_id=embedded_doc.document_embedding.vector_id,
                    vector=embedded_doc.document_embedding.vector,
                    embedding_type="document",
                    source_id=embedded_doc.document_embedding.document_id,
                    metadata=embedded_doc.document_embedding.metadata,
                )
            )

        # Event embeddings
        for event_emb in embedded_doc.event_embeddings:
            vectors_by_type["event"].append(
                EmbeddingVector(
                    vector_id=event_emb.vector_id,
                    vector=event_emb.vector,
                    embedding_type="event",
                    source_id=event_emb.event_id,
                    metadata={
                        "document_id": event_emb.document_id,
                        "event_type": event_emb.event_type,
                        "domain": event_emb.domain,
                        "storyline_id": event_emb.storyline_id,
                        **event_emb.metadata,
                    },
                )
            )

        # Entity embeddings
        for entity_emb in embedded_doc.entity_embeddings:
            vectors_by_type["entity"].append(
                EmbeddingVector(
                    vector_id=entity_emb.vector_id,
                    vector=entity_emb.vector,
                    embedding_type="entity",
                    source_id=entity_emb.entity_id,
                    metadata={
                        "document_id": entity_emb.document_id,
                        "entity_text": entity_emb.entity_text,
                        "entity_type": entity_emb.entity_type,
                        **entity_emb.metadata,
                    },
                )
            )

        # Storyline embeddings
        for storyline_emb in embedded_doc.storyline_embeddings:
            vectors_by_type["storyline"].append(
                EmbeddingVector(
                    vector_id=storyline_emb.vector_id,
                    vector=storyline_emb.vector,
                    embedding_type="storyline",
                    source_id=storyline_emb.storyline_id,
                    metadata={
                        "domain": storyline_emb.domain,
                        "event_count": len(storyline_emb.event_ids),
                        **storyline_emb.metadata,
                    },
                )
            )

        # Store vectors in all backends
        for backend_name, backend in self.backends.items():
            backend_results = {}

            for emb_type, vectors in vectors_by_type.items():
                if not vectors:
                    continue

                index_name = index_names[emb_type]
                dimension = embedded_doc.embedding_metadata.get("embedding_dimension", 768)

                # Create index if it doesn't exist
                try:
                    existing_indices = backend.list_indices()
                    if index_name not in existing_indices:
                        backend.create_index(index_name, dimension)
                except Exception as e:
                    logger.error(f"Failed to create index {index_name} in {backend_name}: {e}")

                # Insert vectors
                try:
                    result = backend.insert_vectors(index_name, vectors)
                    backend_results[emb_type] = result
                except Exception as e:
                    logger.error(
                        f"Failed to insert {emb_type} vectors into {backend_name}: {e}"
                    )
                    backend_results[emb_type] = {"success": False, "error": str(e)}

            results[backend_name] = backend_results

        return results

    def search_similar(
        self,
        embedding_type: str,
        query_vector: List[float],
        top_k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None,
        backend: Optional[str] = None,
    ) -> List[VectorSearchResult]:
        """
        Search for similar vectors.

        Args:
            embedding_type: Type of embedding (document, event, entity, storyline)
            query_vector: Query embedding vector
            top_k: Number of results to return
            filter_metadata: Optional metadata filters
            backend: Optional backend name (uses primary if not specified)

        Returns:
            List of VectorSearchResult objects
        """
        # Select backend
        backend_name = backend or self.primary_backend
        if backend_name not in self.backends:
            logger.error(f"Backend {backend_name} not available")
            return []

        storage_backend = self.backends[backend_name]

        # Map embedding type to index name
        index_names = {
            "document": "documents",
            "event": "events",
            "entity": "entities",
            "storyline": "storylines",
        }

        index_name = index_names.get(embedding_type)
        if not index_name:
            logger.error(f"Invalid embedding type: {embedding_type}")
            return []

        # Create search request
        search_request = VectorSearchRequest(
            query_vector=query_vector,
            top_k=top_k,
            filter_metadata=filter_metadata,
            embedding_type=embedding_type,
        )

        # Search
        try:
            results = storage_backend.search(index_name, search_request)
            return results
        except Exception as e:
            logger.error(f"Search failed in {backend_name}/{index_name}: {e}")
            return []

    def save_all_indices(self, backend: Optional[str] = None):
        """
        Save all indices to disk (for local backends).

        Args:
            backend: Optional backend name (saves all if not specified)
        """
        backends_to_save = [backend] if backend else self.backends.keys()

        for backend_name in backends_to_save:
            if backend_name not in self.backends:
                continue

            storage_backend = self.backends[backend_name]

            try:
                indices = storage_backend.list_indices()
                for index_name in indices:
                    storage_backend.save_index(index_name)
                    logger.info(f"Saved index {index_name} in {backend_name}")
            except Exception as e:
                logger.error(f"Failed to save indices in {backend_name}: {e}")

    def load_all_indices(self, backend: Optional[str] = None):
        """
        Load all indices from disk (for local backends).

        Args:
            backend: Optional backend name (loads all if not specified)
        """
        backends_to_load = [backend] if backend else self.backends.keys()

        for backend_name in backends_to_load:
            if backend_name not in self.backends:
                continue

            storage_backend = self.backends[backend_name]

            # For FAISS, we need to scan the storage directory
            if backend_name == "faiss":
                import os

                storage_dir = storage_backend.storage_dir
                if os.path.exists(storage_dir):
                    for filename in os.listdir(storage_dir):
                        if filename.endswith(".index"):
                            index_name = filename.replace(".index", "")
                            try:
                                storage_backend.load_index(index_name)
                                logger.info(f"Loaded index {index_name} from {backend_name}")
                            except Exception as e:
                                logger.error(
                                    f"Failed to load index {index_name} from {backend_name}: {e}"
                                )

    def get_backend_health(self) -> Dict[str, Dict[str, Any]]:
        """
        Get health status for all backends.

        Returns:
            Dictionary mapping backend names to health status
        """
        health_status = {}

        for backend_name, backend in self.backends.items():
            try:
                health_status[backend_name] = backend.health_check()
            except Exception as e:
                logger.error(f"Health check failed for {backend_name}: {e}")
                health_status[backend_name] = {
                    "backend": backend_name,
                    "status": "error",
                    "error": str(e),
                }

        return health_status

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics across all backends.

        Returns:
            Dictionary with aggregate statistics
        """
        stats = {
            "enabled_backends": list(self.backends.keys()),
            "primary_backend": self.primary_backend,
            "backends": {},
        }

        for backend_name, backend in self.backends.items():
            backend_stats = {
                "indices": [],
                "total_vectors": 0,
            }

            try:
                indices = backend.list_indices()
                for index_name in indices:
                    metadata = backend.get_index_metadata(index_name)
                    if metadata:
                        backend_stats["indices"].append(
                            {
                                "name": index_name,
                                "total_vectors": metadata.total_vectors,
                                "dimension": metadata.dimension,
                            }
                        )
                        backend_stats["total_vectors"] += metadata.total_vectors
            except Exception as e:
                logger.error(f"Failed to get statistics for {backend_name}: {e}")

            stats["backends"][backend_name] = backend_stats

        return stats

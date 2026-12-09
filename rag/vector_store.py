
"""
CommercePilot AI - FAISS Vector Store.

Features:
- Existing embedding cache validation
- L2 vector normalization
- Exact cosine similarity search
- Persistent FAISS index
- Chunk-to-vector mapping
- SHA-256 integrity verification
- Index reload and self-search testing
"""

import os
import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import faiss
import numpy as np

from rag.embedding_service import (
    EmbeddingService,
    EXPECTED_DIMENSIONS
)


ROOT = Path(__file__).resolve().parent.parent

INDEX_DIR = ROOT / "rag" / "index"

FAISS_FILE = INDEX_DIR / "knowledge.faiss"

METADATA_FILE = INDEX_DIR / "faiss_metadata.json"

EXPECTED_CHUNKS = 1020

INDEX_TYPE = "IndexFlatIP"


class VectorStore:

    def __init__(self):

        self.index = None

        self.chunks = []

        self.metadata = {}

    @staticmethod
    def file_checksum(path):

        """Calculate SHA-256 file checksum."""

        return hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    def load_embedding_data(self):

        """Load previously generated embeddings."""

        service = EmbeddingService()

        chunks = service.load_chunks()

        fingerprint = service.generate_fingerprint(
            chunks
        )

        embeddings = service.load_cached_embeddings(
            chunks,
            fingerprint
        )

        if embeddings is None:

            raise RuntimeError(
                "Valid embedding cache not found. "
                "Run python -m rag.embedding_service "
                "before creating the FAISS index."
            )

        if len(chunks) != EXPECTED_CHUNKS:

            raise ValueError(
                f"Expected {EXPECTED_CHUNKS} chunks."
            )

        self.chunks = chunks

        print(
            f"Loaded embedding vectors: "
            f"{len(embeddings)}"
        )

        print(
            f"Embedding dimensions: "
            f"{embeddings.shape[1]}"
        )

        print("PASS: Embedding cache integrity")

        return embeddings, fingerprint, service.model

    @staticmethod
    def normalize_vectors(embeddings):

        """Normalize vectors for cosine similarity."""

        # Create an independent contiguous copy.
        # Do not modify the original cached embeddings.
        vectors = np.array(
            embeddings,
            dtype=np.float32,
            order="C",
            copy=True
        )

        if vectors.ndim != 2:

            raise ValueError(
                "Expected a two-dimensional matrix."
            )

        if not np.isfinite(vectors).all():

            raise ValueError(
                "Invalid vector values detected."
            )

        norms = np.linalg.norm(
            vectors,
            axis=1
        )

        if not np.isfinite(norms).all():

            raise ValueError(
                "Invalid vector norms."
            )

        if np.any(norms <= 0):

            raise ValueError(
                "Zero-length vectors detected."
            )

        # FAISS performs normalization in-place.
        faiss.normalize_L2(vectors)

        normalized_norms = np.linalg.norm(
            vectors,
            axis=1
        )

        if not np.allclose(
            normalized_norms,
            1.0,
            atol=1e-5
        ):

            raise ValueError(
                "Vector normalization failed."
            )

        print("PASS: All vectors normalized")

        return vectors

    def create_index(self, vectors):

        """Create an exact inner-product FAISS index."""

        dimensions = vectors.shape[1]

        if dimensions != EXPECTED_DIMENSIONS:

            raise ValueError(
                f"Unexpected dimensions: {dimensions}"
            )

        self.index = faiss.IndexFlatIP(
            dimensions
        )

        self.index.add(vectors)

        if self.index.ntotal != len(self.chunks):

            raise ValueError(
                "Vector and chunk counts do not match."
            )

        print(f"FAISS index type: {INDEX_TYPE}")

        print(f"Index dimensions: {self.index.d}")

        print(
            f"Total indexed vectors: "
            f"{self.index.ntotal}"
        )

        print(
            f"Index trained: "
            f"{self.index.is_trained}"
        )

        print("PASS: FAISS index creation")

        return self.index

    def save_index(self, fingerprint, model):

        """Persist the FAISS index and metadata."""

        if self.index is None:

            raise RuntimeError(
                "FAISS index has not been created."
            )

        INDEX_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        temp_index = (
            INDEX_DIR / "knowledge.tmp.faiss"
        )

        temp_metadata = (
            INDEX_DIR / "faiss_metadata.tmp.json"
        )

        try:

            faiss.write_index(
                self.index,
                str(temp_index)
            )

            metadata = {
                "index_type": INDEX_TYPE,
                "similarity_metric": "cosine",
                "normalized": True,
                "embedding_model": model,
                "dimensions": self.index.d,
                "total_vectors": self.index.ntotal,
                "fingerprint": fingerprint,
                "chunk_ids": [
                    chunk["chunk_id"]
                    for chunk in self.chunks
                ],
                "index_checksum": self.file_checksum(
                    temp_index
                ),
                "created_at": datetime.now(
                    timezone.utc
                ).isoformat()
            }

            temp_metadata.write_text(
                json.dumps(
                    metadata,
                    indent=2,
                    ensure_ascii=False
                ),
                encoding="utf-8"
            )

            os.replace(
                temp_index,
                FAISS_FILE
            )

            os.replace(
                temp_metadata,
                METADATA_FILE
            )

            self.metadata = metadata

        finally:

            temp_index.unlink(
                missing_ok=True
            )

            temp_metadata.unlink(
                missing_ok=True
            )

        print(f"FAISS index saved: {FAISS_FILE}")

        print(f"Metadata saved: {METADATA_FILE}")

        print("PASS: Index persistence")

    def load_index(self):

        """Reload and validate the persisted FAISS index."""

        if not FAISS_FILE.exists():

            raise FileNotFoundError(
                "knowledge.faiss not found. "
                "Run python -m rag.vector_store."
            )

        if not METADATA_FILE.exists():

            raise FileNotFoundError(
                "faiss_metadata.json not found."
            )

        service = EmbeddingService()

        self.chunks = service.load_chunks()

        self.metadata = json.loads(
            METADATA_FILE.read_text(
                encoding="utf-8"
            )
        )

        fingerprint = service.generate_fingerprint(
            self.chunks
        )

        if self.metadata.get("fingerprint") != fingerprint:

            raise ValueError(
                "FAISS index is outdated. "
                "Rebuild embeddings and FAISS index."
            )

        if self.metadata.get("embedding_model") != service.model:

            raise ValueError(
                "Embedding model mismatch."
            )

        if self.metadata.get("index_type") != INDEX_TYPE:

            raise ValueError(
                "Unexpected FAISS index type."
            )

        if self.metadata.get("similarity_metric") != "cosine":

            raise ValueError(
                "Unexpected similarity metric."
            )

        if self.metadata.get("normalized") is not True:

            raise ValueError(
                "Index normalization metadata is invalid."
            )

        if self.metadata.get("dimensions") != EXPECTED_DIMENSIONS:

            raise ValueError(
                "Metadata dimension mismatch."
            )

        if self.metadata.get("total_vectors") != len(self.chunks):

            raise ValueError(
                "Metadata vector count mismatch."
            )

        expected_ids = [
            chunk["chunk_id"]
            for chunk in self.chunks
        ]

        if self.metadata.get("chunk_ids") != expected_ids:

            raise ValueError(
                "Chunk-to-vector mapping mismatch."
            )

        actual_checksum = self.file_checksum(
            FAISS_FILE
        )

        if self.metadata.get("index_checksum") != actual_checksum:

            raise ValueError(
                "FAISS index checksum mismatch."
            )

        # Only load trusted, locally generated index files.
        self.index = faiss.read_index(
            str(FAISS_FILE)
        )

        if not isinstance(
            self.index,
            faiss.IndexFlatIP
        ):

            raise ValueError(
                "Unexpected persisted index class."
            )

        if self.index.d != EXPECTED_DIMENSIONS:

            raise ValueError(
                "FAISS dimension mismatch."
            )

        if self.index.ntotal != len(self.chunks):

            raise ValueError(
                "FAISS vector count mismatch."
            )

        if self.index.metric_type != faiss.METRIC_INNER_PRODUCT:

            raise ValueError(
                "Unexpected FAISS similarity metric."
            )

        if not self.index.is_trained:

            raise ValueError(
                "FAISS index is not ready."
            )

        print("PASS: Index checksum verification")
        print("PASS: Chunk-to-vector mapping")
        print("PASS: Index reload validation")

        return self.index

    def search_by_vector(
        self,
        query_vector,
        top_k=5
    ):

        """Retrieve relevant chunks using a query vector."""

        if self.index is None:

            raise RuntimeError(
                "FAISS index is not loaded."
            )

        if type(top_k) is not int or top_k < 1:

            raise ValueError(
                "top_k must be a positive integer."
            )

        top_k = min(
            top_k,
            self.index.ntotal
        )

        query = np.array(
            query_vector,
            dtype=np.float32,
            copy=True,
            order="C"
        )

        if query.ndim == 1:

            query = query.reshape(1, -1)

        if query.shape != (
            1,
            EXPECTED_DIMENSIONS
        ):

            raise ValueError(
                f"Invalid query shape: {query.shape}"
            )

        query = self.normalize_vectors(query)

        scores, indices = self.index.search(
            query,
            top_k
        )

        results = []

        for score, position in zip(
            scores[0],
            indices[0]
        ):

            if position < 0:

                continue

            chunk = self.chunks[int(position)]

            result = {
                **chunk,
                "similarity_score": round(
                    float(np.clip(score, -1.0, 1.0)),
                    6
                )
            }

            results.append(result)

        return results

    def test_self_search(self):

        """Test index retrieval without OpenAI API calls."""

        if self.index is None:

            raise RuntimeError(
                "FAISS index is not loaded."
            )

        test_positions = [
            0,
            499,
            999,
            1000,
            1019
        ]

        for position in test_positions:

            # Retrieve an existing indexed vector.
            query_vector = self.index.reconstruct(
                position
            )

            expected_chunk_id = (
                self.chunks[position]["chunk_id"]
            )

            results = self.search_by_vector(
                query_vector,
                top_k=5
            )

            if not results:

                raise AssertionError(
                    "Self-search returned no results."
                )

            if results[0]["similarity_score"] < 0.999:

                raise AssertionError(
                    "Self-search similarity too low."
                )

            matching_results = [
                result
                for result in results
                if result["chunk_id"] == expected_chunk_id
            ]

            if not matching_results:

                # Identical vectors can produce tied results.
                # Verify the expected chunk across the full index.
                all_results = self.search_by_vector(
                    query_vector,
                    top_k=self.index.ntotal
                )

                matching_results = [
                    result
                    for result in all_results
                    if result["chunk_id"] == expected_chunk_id
                ]

            if not matching_results:

                raise AssertionError(
                    f"Chunk not retrieved: "
                    f"{expected_chunk_id}"
                )

            if matching_results[0]["similarity_score"] < 0.999:

                raise AssertionError(
                    "Expected chunk similarity too low."
                )

            print(
                f"PASS: Self-search "
                f"{expected_chunk_id} | "
                f"Score: "
                f"{matching_results[0]['similarity_score']}"
            )

        print("PASS: All five self-search tests")

    def build(self):

        """Build, persist, reload and test the index."""

        embeddings, fingerprint, model = (
            self.load_embedding_data()
        )

        vectors = self.normalize_vectors(
            embeddings
        )

        self.create_index(vectors)

        self.save_index(
            fingerprint,
            model
        )

        # Create a fresh object to verify disk persistence.
        reloaded_store = VectorStore()

        reloaded_store.load_index()

        reloaded_store.test_self_search()

        return reloaded_store


def main():

    print("=" * 60)
    print("COMMERCEPILOT AI - FAISS VECTOR INDEX")
    print("=" * 60)

    store = VectorStore()

    store = store.build()

    print("\nFINAL FAISS SUMMARY")

    print(f"Index type: {INDEX_TYPE}")

    print("Similarity metric: Cosine")

    print(
        f"Total indexed vectors: "
        f"{store.index.ntotal}"
    )

    print(
        f"Vector dimensions: "
        f"{store.index.d}"
    )

    print(
        f"Index file size: "
        f"{FAISS_FILE.stat().st_size / (1024 ** 2):.2f} MB"
    )

    print("OpenAI API requests: 0")

    print("=" * 60)
    print("SUCCESS: FAISS VECTOR INDEX CREATED")
    print("=" * 60)


if __name__ == "__main__":

    main()

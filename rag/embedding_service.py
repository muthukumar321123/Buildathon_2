
"""
CommercePilot AI - OpenAI Embedding Service.

Features:
- Batch embedding generation
- Automatic API retries
- Local embedding cache
- SHA-256 cache validation
- Token usage monitoring
- Vector validation
- NumPy persistence
"""

import os
import json
import hashlib
import time

from pathlib import Path
from datetime import datetime, timezone

import numpy as np

from dotenv import load_dotenv
from openai import OpenAI


ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")

INDEX_DIR = ROOT / "rag" / "index"

CHUNKS_FILE = INDEX_DIR / "chunks.json"

EMBEDDINGS_FILE = INDEX_DIR / "embeddings.npy"

METADATA_FILE = INDEX_DIR / "embedding_metadata.json"

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "text-embedding-3-small"
)

EXPECTED_DIMENSIONS = 1536

BATCH_SIZE = 100

# Conservative input-size limit for this demo dataset.
# UTF-8 bytes provide a conservative token-size proxy.
MAX_INPUT_BYTES = 8000


class EmbeddingService:

    def __init__(self):

        self.model = EMBEDDING_MODEL

        self.batch_size = BATCH_SIZE

        self.client = None

    def get_client(self):

        """Initialize OpenAI only when needed."""

        if self.client is None:

            if not os.getenv("OPENAI_API_KEY"):

                raise RuntimeError(
                    "OPENAI_API_KEY is not configured."
                )

            self.client = OpenAI(
                max_retries=3,
                timeout=60.0
            )

        return self.client

    @staticmethod
    def load_chunks():

        """Load and validate chunk metadata."""

        if not CHUNKS_FILE.exists():

            raise FileNotFoundError(
                "chunks.json not found. Run "
                "python -m rag.document_loader first."
            )

        chunks = json.loads(
            CHUNKS_FILE.read_text(
                encoding="utf-8"
            )
        )

        if not isinstance(chunks, list) or not chunks:

            raise ValueError(
                "Invalid or empty chunks file."
            )

        if len(chunks) != 1020:

            raise ValueError(
                f"Expected 1020 chunks, "
                f"found {len(chunks)}."
            )

        chunk_ids = [
            chunk["chunk_id"]
            for chunk in chunks
        ]

        if len(set(chunk_ids)) != len(chunk_ids):

            raise ValueError(
                "Duplicate chunk IDs detected."
            )

        for chunk in chunks:

            text = chunk["text"]

            if not isinstance(text, str) or not text.strip():

                raise ValueError(
                    f"Empty chunk: {chunk['chunk_id']}"
                )

            if len(text.encode("utf-8")) > MAX_INPUT_BYTES:

                raise ValueError(
                    f"Chunk exceeds safe input size: "
                    f"{chunk['chunk_id']}"
                )

        print(f"Loaded chunks: {len(chunks)}")

        print("PASS: Chunk input validation")

        return chunks

    def generate_fingerprint(self, chunks):

        """Identify changes in content or configuration."""

        payload = {
            "model": self.model,
            "dimensions": EXPECTED_DIMENSIONS,
            "chunks": chunks
        }

        serialized = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":")
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def file_checksum(path):

        """Verify the persisted embedding file."""

        return hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    @staticmethod
    def validate_embeddings(embeddings, expected_count):

        """Validate vector shape and numerical integrity."""

        expected_shape = (
            expected_count,
            EXPECTED_DIMENSIONS
        )

        if embeddings.shape != expected_shape:

            raise ValueError(
                f"Invalid embedding shape: "
                f"{embeddings.shape}. "
                f"Expected: {expected_shape}"
            )

        if embeddings.dtype != np.float32:

            raise ValueError(
                "Embeddings must use float32."
            )

        if not np.isfinite(embeddings).all():

            raise ValueError(
                "Embeddings contain invalid numbers."
            )

        norms = np.linalg.norm(
            embeddings,
            axis=1
        )

        if not np.isfinite(norms).all():

            raise ValueError(
                "Invalid vector norms detected."
            )

        if np.any(norms <= 0):

            raise ValueError(
                "Zero-length vectors detected."
            )

        print("PASS: Embedding shape validation")
        print("PASS: Float32 data type")
        print("PASS: All vector values are finite")
        print("PASS: No zero-length vectors")

    def load_cached_embeddings(
        self,
        chunks,
        fingerprint
    ):

        """Reuse embeddings when the cache is valid."""

        if not EMBEDDINGS_FILE.exists():

            return None

        if not METADATA_FILE.exists():

            return None

        try:

            metadata = json.loads(
                METADATA_FILE.read_text(
                    encoding="utf-8"
                )
            )

            if metadata.get("fingerprint") != fingerprint:

                print(
                    "Cache outdated: "
                    "knowledge base or model changed."
                )

                return None

            if metadata.get("model") != self.model:

                return None

            if metadata.get("dimensions") != EXPECTED_DIMENSIONS:

                return None

            if metadata.get("total_chunks") != len(chunks):

                return None

            expected_ids = [
                chunk["chunk_id"]
                for chunk in chunks
            ]

            if metadata.get("chunk_ids") != expected_ids:

                return None

            if metadata.get("file_checksum") != self.file_checksum(
                EMBEDDINGS_FILE
            ):

                print("Cache checksum mismatch.")

                return None

            embeddings = np.load(
                EMBEDDINGS_FILE,
                allow_pickle=False
            )

            self.validate_embeddings(
                embeddings,
                len(chunks)
            )

            print("CACHE HIT: Existing embeddings reused")
            print("New API requests: 0")
            print("New embedding tokens: 0")

            return embeddings

        except (OSError, ValueError, KeyError, TypeError, EOFError):

            print(
                "Invalid embedding cache. "
                "Embeddings will be regenerated."
            )

            return None

    def generate_embeddings(self, chunks):

        """Generate embeddings using batch API requests."""

        client = self.get_client()

        all_embeddings = []

        total_tokens = 0

        total_requests = 0

        total_batches = (
            len(chunks) + self.batch_size - 1
        ) // self.batch_size

        start_time = time.perf_counter()

        print(f"Embedding model: {self.model}")

        print(f"Batch size: {self.batch_size}")

        print(f"Total batches: {total_batches}")

        for start in range(
            0,
            len(chunks),
            self.batch_size
        ):

            batch = chunks[
                start:start + self.batch_size
            ]

            batch_number = (
                start // self.batch_size
            ) + 1

            texts = [
                chunk["text"]
                for chunk in batch
            ]

            print(
                f"\nProcessing batch "
                f"{batch_number}/{total_batches} "
                f"({len(texts)} chunks)...",
                flush=True
            )

            response = client.embeddings.create(
                model=self.model,
                input=texts,
                dimensions=EXPECTED_DIMENSIONS,
                encoding_format="float"
            )

            # Preserve the exact original chunk order.
            ordered_data = sorted(
                response.data,
                key=lambda item: item.index
            )

            returned_indices = [
                item.index
                for item in ordered_data
            ]

            if returned_indices != list(range(len(texts))):

                raise RuntimeError(
                    f"Invalid embedding response "
                    f"for batch {batch_number}"
                )

            batch_embeddings = [
                item.embedding
                for item in ordered_data
            ]

            batch_array = np.asarray(
                batch_embeddings,
                dtype=np.float32
            )

            if batch_array.shape != (
                len(texts),
                EXPECTED_DIMENSIONS
            ):

                raise RuntimeError(
                    f"Invalid dimensions in "
                    f"batch {batch_number}"
                )

            all_embeddings.append(batch_array)

            batch_tokens = response.usage.total_tokens

            total_tokens += batch_tokens

            total_requests += 1

            processed = start + len(batch)

            progress = (
                processed / len(chunks)
            ) * 100

            print(
                f"PASS: Batch {batch_number} completed"
            )

            print(
                f"Tokens used: {batch_tokens}"
            )

            print(
                f"Progress: {processed}/{len(chunks)} "
                f"({progress:.1f}%)"
            )

        embeddings = np.concatenate(
            all_embeddings,
            axis=0
        )

        elapsed_seconds = (
            time.perf_counter() - start_time
        )

        statistics = {
            "total_chunks": len(chunks),
            "dimensions": EXPECTED_DIMENSIONS,
            "model": self.model,
            "batch_size": self.batch_size,
            "total_batches": total_batches,
            "successful_api_requests": total_requests,
            "total_tokens": total_tokens,
            "elapsed_seconds": round(
                elapsed_seconds,
                2
            )
        }

        return embeddings, statistics

    def save_embeddings(
        self,
        embeddings,
        chunks,
        fingerprint,
        statistics
    ):

        """Persist vectors and their associated metadata."""

        INDEX_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        temp_embeddings = (
            INDEX_DIR / "embeddings.tmp.npy"
        )

        temp_metadata = (
            INDEX_DIR / "embedding_metadata.tmp.json"
        )

        try:

            np.save(
                temp_embeddings,
                embeddings,
                allow_pickle=False
            )

            metadata = {
                **statistics,
                "fingerprint": fingerprint,
                "chunk_ids": [
                    chunk["chunk_id"]
                    for chunk in chunks
                ],
                "file_checksum": self.file_checksum(
                    temp_embeddings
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
                temp_embeddings,
                EMBEDDINGS_FILE
            )

            os.replace(
                temp_metadata,
                METADATA_FILE
            )

        finally:

            temp_embeddings.unlink(
                missing_ok=True
            )

            temp_metadata.unlink(
                missing_ok=True
            )

        print(f"Embeddings saved: {EMBEDDINGS_FILE}")

        print(f"Metadata saved: {METADATA_FILE}")

    def build(self):

        """Execute the complete embedding pipeline."""

        chunks = self.load_chunks()

        fingerprint = self.generate_fingerprint(
            chunks
        )

        cached_embeddings = self.load_cached_embeddings(
            chunks,
            fingerprint
        )

        if cached_embeddings is not None:

            return cached_embeddings

        print("CACHE MISS: Generating new embeddings")

        embeddings, statistics = (
            self.generate_embeddings(chunks)
        )

        self.validate_embeddings(
            embeddings,
            len(chunks)
        )

        self.save_embeddings(
            embeddings,
            chunks,
            fingerprint,
            statistics
        )

        print("\nEMBEDDING STATISTICS")

        for key, value in statistics.items():

            print(f"{key}: {value}")

        return embeddings


def main():

    print("=" * 60)
    print("COMMERCEPILOT AI - EMBEDDING GENERATION")
    print("=" * 60)

    service = EmbeddingService()

    embeddings = service.build()

    print("\nFINAL VECTOR SUMMARY")

    print(f"Vector shape: {embeddings.shape}")

    print(f"Data type: {embeddings.dtype}")

    print(
        f"Vector memory: "
        f"{embeddings.nbytes / (1024 ** 2):.2f} MB"
    )

    print("=" * 60)
    print("SUCCESS: EMBEDDING GENERATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()


"""
CommercePilot AI - Semantic Retrieval Service.

Features:
- Natural-language query embeddings
- FAISS cosine similarity search
- Automatic product ID extraction
- Product and category metadata filtering
- Document type filtering
- Configurable similarity threshold
- Top-K retrieval
- In-memory query embedding cache
- Source citations
- Safe no-result handling
"""

import re
import json
import math

from functools import lru_cache

import numpy as np

from rag.embedding_service import (
    EmbeddingService,
    EXPECTED_DIMENSIONS
)

from rag.vector_store import VectorStore


DEFAULT_TOP_K = 5

DEFAULT_SIMILARITY_THRESHOLD = 0.40

MAX_TOP_K = 20

MAX_QUERY_BYTES = 4000

ALLOWED_DOCUMENT_TYPES = {
    "product_faq",
    "buying_guide",
    "support_policy"
}


class RetrievalService:

    def __init__(self):

        self.embedding_service = EmbeddingService()

        self.vector_store = VectorStore()

        # Load the existing index only once.
        self.vector_store.load_index()

        self.product_ids = {
            chunk["product_id"]
            for chunk in self.vector_store.chunks
            if chunk["product_id"]
        }

        self.categories = {
            chunk["category"].casefold(): chunk["category"]
            for chunk in self.vector_store.chunks
            if chunk["category"]
        }

        self.api_requests = 0

        self.total_query_tokens = 0

    @staticmethod
    def error(message):

        """Return a consistent error response."""

        return {
            "success": False,
            "found": False,
            "message": message,
            "results": [],
            "sources": [],
            "context": ""
        }

    @staticmethod
    def extract_product_ids(query):

        """Extract product IDs from customer questions."""

        matches = re.findall(
            r"\bPROD-\d+\b",
            query,
            flags=re.IGNORECASE
        )

        return sorted({
            product_id.upper()
            for product_id in matches
        })

    @staticmethod
    def normalize_query(query):

        """Normalize unnecessary whitespace."""

        return " ".join(query.strip().split())

    @lru_cache(maxsize=256)
    def embed_query(self, query):

        """Generate and cache a query embedding."""

        client = self.embedding_service.get_client()

        response = client.embeddings.create(
            model=self.embedding_service.model,
            input=[query],
            dimensions=EXPECTED_DIMENSIONS,
            encoding_format="float"
        )

        self.api_requests += 1

        self.total_query_tokens += (
            response.usage.total_tokens
        )

        if len(response.data) != 1:

            raise RuntimeError(
                "Unexpected query embedding response."
            )

        vector = np.asarray(
            response.data[0].embedding,
            dtype=np.float32
        )

        if vector.shape != (EXPECTED_DIMENSIONS,):

            raise ValueError(
                "Invalid query embedding dimensions."
            )

        if not np.isfinite(vector).all():

            raise ValueError(
                "Invalid query embedding values."
            )

        norm = np.linalg.norm(vector)

        if not np.isfinite(norm) or norm <= 0:

            raise ValueError(
                "Invalid query embedding norm."
            )

        # Prevent accidental modification of cached vectors.
        vector.setflags(write=False)

        return vector

    def validate_parameters(
        self,
        query,
        product_id,
        category,
        document_type,
        top_k,
        min_score
    ):

        """Validate retrieval inputs before API calls."""

        if not isinstance(query, str) or not query.strip():

            return "Customer question is required."

        if len(query.encode("utf-8")) > MAX_QUERY_BYTES:

            return "Customer question is too long."

        if type(top_k) is not int:

            return "top_k must be an integer."

        if not 1 <= top_k <= MAX_TOP_K:

            return (
                f"top_k must be between 1 "
                f"and {MAX_TOP_K}."
            )

        if (
            isinstance(min_score, bool)
            or not isinstance(min_score, (int, float))
            or not math.isfinite(min_score)
            or not 0 <= min_score <= 1
        ):

            return (
                "Similarity threshold must be "
                "between 0 and 1."
            )

        if not all(
            isinstance(value, str)
            for value in (
                product_id,
                category,
                document_type
            )
        ):

            return "Metadata filters must be strings."

        if product_id and product_id not in self.product_ids:

            return f"Unknown product ID: {product_id}"

        if category and category.casefold() not in self.categories:

            return f"Unknown category: {category}"

        if (
            document_type
            and document_type not in ALLOWED_DOCUMENT_TYPES
        ):

            return "Invalid document type."

        return None

    @staticmethod
    def matches_filters(
        chunk,
        product_id,
        category,
        document_type
    ):

        """Check whether a chunk matches all filters."""

        if product_id:

            if chunk["product_id"] != product_id:

                return False

        if category:

            chunk_category = (
                chunk.get("category") or ""
            )

            if (
                chunk_category.casefold()
                != category.casefold()
            ):

                return False

        if document_type:

            if chunk["document_type"] != document_type:

                return False

        return True

    @staticmethod
    def build_sources(results):

        """Build unique source references."""

        sources = []

        seen = set()

        for result in results:

            source = result["source"]

            if source in seen:

                continue

            seen.add(source)

            sources.append({
                "source": source,
                "document_type": result["document_type"],
                "product_id": result["product_id"]
            })

        return sources

    @staticmethod
    def build_context(results):

        """Build source-labelled context for the LLM."""

        context_blocks = []

        for number, result in enumerate(
            results,
            start=1
        ):

            block = (
                f"[Source {number}]\n"
                f"Chunk ID: {result['chunk_id']}\n"
                f"Source: {result['source']}\n"
                f"Similarity: "
                f"{result['similarity_score']:.4f}\n"
                f"Content:\n{result['text']}"
            )

            context_blocks.append(block)

        return "\n\n---\n\n".join(context_blocks)

    def retrieve(
        self,
        query,
        product_id="",
        category="",
        document_type="",
        top_k=DEFAULT_TOP_K,
        min_score=DEFAULT_SIMILARITY_THRESHOLD
    ):

        """Retrieve relevant knowledge base chunks."""

        if not isinstance(query, str):

            return self.error(
                "Customer question must be text."
            )

        if not all(
            isinstance(value, str)
            for value in (
                product_id,
                category,
                document_type
            )
        ):

            return self.error(
                "Metadata filters must be strings."
            )

        query = self.normalize_query(query)

        product_id = product_id.strip().upper()

        category = category.strip()

        document_type = (
            document_type.strip().lower()
        )

        extracted_ids = self.extract_product_ids(
            query
        )

        # This demo supports one product per retrieval.
        if len(extracted_ids) > 1:

            return self.error(
                "Multiple product IDs detected. "
                "Retrieve each product separately "
                "for an accurate comparison."
            )

        if extracted_ids:

            detected_id = extracted_ids[0]

            if product_id and product_id != detected_id:

                return self.error(
                    "Product ID conflicts with "
                    "the customer question."
                )

            product_id = detected_id

        validation_error = self.validate_parameters(
            query,
            product_id,
            category,
            document_type,
            top_k,
            min_score
        )

        if validation_error:

            return self.error(validation_error)

        filters = {
            "product_id": product_id or None,
            "category": category or None,
            "document_type": document_type or None
        }

        # Identify eligible chunks before spending API tokens.
        eligible_chunks = [
            chunk
            for chunk in self.vector_store.chunks
            if self.matches_filters(
                chunk,
                product_id,
                category,
                document_type
            )
        ]

        if not eligible_chunks:

            return {
                "success": True,
                "found": False,
                "query": query,
                "filters": filters,
                "top_k": top_k,
                "min_score": min_score,
                "eligible_chunks": 0,
                "returned_count": 0,
                "results": [],
                "sources": [],
                "context": "",
                "message": (
                    "No knowledge documents match "
                    "the requested filters."
                )
            }

        requests_before = self.api_requests

        try:

            query_vector = self.embed_query(query)

            # Search the full index before applying filters.
            # This avoids losing relevant product-specific
            # results because of premature Top-K selection.
            candidates = (
                self.vector_store.search_by_vector(
                    query_vector,
                    top_k=self.vector_store.index.ntotal
                )
            )

        except Exception as exc:

            # Do not expose credentials or raw API errors.
            print(
                "Retrieval error:",
                type(exc).__name__
            )

            return self.error(
                "Knowledge retrieval is temporarily "
                "unavailable. Please try again."
            )

        filtered_results = []

        for candidate in candidates:

            if not self.matches_filters(
                candidate,
                product_id,
                category,
                document_type
            ):

                continue

            if candidate["similarity_score"] < min_score:

                continue

            filtered_results.append(candidate)

            if len(filtered_results) >= top_k:

                break

        sources = self.build_sources(
            filtered_results
        )

        context = self.build_context(
            filtered_results
        )

        found = bool(filtered_results)

        return {
            "success": True,
            "found": found,
            "query": query,
            "filters": filters,
            "top_k": top_k,
            "min_score": min_score,
            "eligible_chunks": len(eligible_chunks),
            "returned_count": len(filtered_results),
            "embedding_cache_hit": (
                self.api_requests == requests_before
            ),
            "results": filtered_results,
            "sources": sources,
            "context": context,
            "message": (
                f"Retrieved {len(filtered_results)} "
                f"relevant knowledge chunks."
                if found
                else
                "No sufficiently relevant knowledge "
                "was found. Do not invent an answer."
            )
        }

    def get_statistics(self):

        """Return retrieval API and cache statistics."""

        cache_info = self.embed_query.cache_info()

        return {
            "query_embedding_api_requests": (
                self.api_requests
            ),
            "query_embedding_tokens": (
                self.total_query_tokens
            ),
            "cache_hits": cache_info.hits,
            "cache_misses": cache_info.misses,
            "cached_queries": cache_info.currsize
        }


def main():

    print("=" * 60)
    print("COMMERCEPILOT AI - SEMANTIC RETRIEVAL")
    print("=" * 60)

    service = RetrievalService()

    query = input(
        "\nEnter customer question: "
    ).strip()

    result = service.retrieve(query)

    print("\nRETRIEVAL RESPONSE")

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nRETRIEVAL STATISTICS")

    print(
        json.dumps(
            service.get_statistics(),
            indent=2
        )
    )


if __name__ == "__main__":

    main()

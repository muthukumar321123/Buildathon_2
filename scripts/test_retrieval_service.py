
"""
CommercePilot AI - Semantic Retrieval Tests.

Tests actual OpenAI query embeddings,
FAISS retrieval, metadata filters,
source citations and query caching.
"""

from pathlib import Path

from rag.retrieval_service import RetrievalService


ROOT = Path(__file__).resolve().parent.parent


def show_results(result):

    print("\nQuestion:", result.get("query"))

    print(
        "Returned chunks:",
        result.get("returned_count", 0)
    )

    for item in result.get("results", []):

        print(
            f"  {item['chunk_id']} | "
            f"Score: {item['similarity_score']:.4f} | "
            f"{item['source']}"
        )


def main():

    print("=" * 60)
    print("COMMERCEPILOT AI - RETRIEVAL TESTS")
    print("=" * 60)

    service = RetrievalService()

    # TEST 1: Index loading
    assert service.vector_store.index.ntotal == 1020
    assert service.vector_store.index.d == 1536

    print("PASS 01: FAISS index loaded")

    # TEST 2: Natural-language search
    result = service.retrieve(
        "What should I consider when buying a laptop?"
    )

    assert result["success"]
    assert result["found"]
    assert result["returned_count"] > 0

    show_results(result)

    print("PASS 02: Natural-language retrieval")

    # TEST 3: Automatic product ID extraction
    warranty_query = (
        "What is the warranty period of PROD-001?"
    )

    warranty = service.retrieve(warranty_query)

    assert warranty["success"]
    assert warranty["found"]

    assert (
        warranty["filters"]["product_id"]
        == "PROD-001"
    )

    assert warranty["eligible_chunks"] == 10

    assert all(
        item["product_id"] == "PROD-001"
        for item in warranty["results"]
    )

    show_results(warranty)

    print("PASS 03: Automatic product ID filtering")

    # TEST 4: Explicit product filter
    result = service.retrieve(
        "What are the product specifications?",
        product_id="PROD-002"
    )

    assert result["success"]
    assert result["found"]

    assert all(
        item["product_id"] == "PROD-002"
        for item in result["results"]
    )

    print("PASS 04: Explicit product ID filtering")

    # TEST 5: Category filtering
    result = service.retrieve(
        "Which smartphone features should I consider?",
        category="Smartphones",
        document_type="product_faq"
    )

    assert result["success"]
    assert result["found"]

    assert all(
        item["category"] == "Smartphones"
        for item in result["results"]
    )

    assert all(
        item["document_type"] == "product_faq"
        for item in result["results"]
    )

    print("PASS 05: Category filtering")

    # TEST 6: Support policy retrieval
    policy = service.retrieve(
        "What is the return policy?",
        document_type="support_policy"
    )

    assert policy["success"]
    assert policy["found"]

    assert all(
        item["document_type"] == "support_policy"
        for item in policy["results"]
    )

    assert any(
        item["source"].endswith("/returns.md")
        for item in policy["results"]
    )

    show_results(policy)

    print("PASS 06: Support policy retrieval")

    # TEST 7: Buying guide retrieval
    result = service.retrieve(
        "How do I choose a laptop for office work?",
        document_type="buying_guide"
    )

    assert result["success"]
    assert result["found"]

    assert all(
        item["document_type"] == "buying_guide"
        for item in result["results"]
    )

    print("PASS 07: Buying guide retrieval")

    # TEST 8: Top-K enforcement
    result = service.retrieve(
        warranty_query,
        top_k=2
    )

    assert result["success"]
    assert 1 <= result["returned_count"] <= 2

    print("PASS 08: Top-K enforcement")

    # TEST 9: Similarity threshold
    result = service.retrieve(
        warranty_query,
        min_score=0.50
    )

    assert result["success"]

    assert all(
        item["similarity_score"] >= 0.50
        for item in result["results"]
    )

    print("PASS 09: Similarity threshold enforcement")

    # TEST 10: Source citations
    assert warranty["sources"]
    assert warranty["context"]

    for source in warranty["sources"]:

        source_path = ROOT / source["source"]

        assert source_path.is_file()

    assert "[Source 1]" in warranty["context"]

    assert (
        "knowledge_base/products/PROD-001.md"
        in warranty["context"]
    )

    print("PASS 10: Source citations and context")

    # TEST 11: Query embedding cache
    requests_before = service.api_requests

    cached = service.retrieve(warranty_query)

    assert cached["success"]
    assert cached["embedding_cache_hit"]

    assert service.api_requests == requests_before

    assert cached["results"] == warranty["results"]

    print("PASS 11: Query cache prevents repeat API calls")

    # TEST 12: Unknown product
    requests_before = service.api_requests

    result = service.retrieve(
        "Tell me about PROD-999"
    )

    assert not result["success"]

    assert service.api_requests == requests_before

    print("PASS 12: Unknown product rejected")

    # TEST 13: Empty query
    result = service.retrieve("   ")

    assert not result["success"]

    print("PASS 13: Empty query rejected")

    # TEST 14: Invalid parameters
    assert not service.retrieve(
        "Warranty",
        top_k=0
    )["success"]

    assert not service.retrieve(
        "Warranty",
        top_k=100
    )["success"]

    assert not service.retrieve(
        "Warranty",
        min_score=1.5
    )["success"]

    assert not service.retrieve(
        "Warranty",
        document_type="unknown"
    )["success"]

    assert not service.retrieve(
        "Warranty",
        category="Unknown Category"
    )["success"]

    assert service.api_requests == requests_before

    print("PASS 14: Invalid parameters rejected")

    # TEST 15: Conflicting product IDs
    result = service.retrieve(
        "Warranty of PROD-001",
        product_id="PROD-002"
    )

    assert not result["success"]

    print("PASS 15: Conflicting product IDs rejected")

    # TEST 16: Multiple product IDs
    result = service.retrieve(
        "Compare PROD-001 and PROD-002"
    )

    assert not result["success"]

    print("PASS 16: Multiple product IDs handled safely")

    # TEST 17: No matching metadata
    result = service.retrieve(
        warranty_query,
        document_type="support_policy"
    )

    assert result["success"]
    assert not result["found"]
    assert result["returned_count"] == 0
    assert result["context"] == ""

    assert service.api_requests == requests_before

    print("PASS 17: No matching metadata handled")

    # TEST 18: Strict threshold no-result handling
    result = service.retrieve(
        "Explain the orbit of Neptune.",
        min_score=0.99
    )

    assert result["success"]
    assert not result["found"]
    assert result["returned_count"] == 0
    assert result["results"] == []
    assert result["sources"] == []
    assert result["context"] == ""

    print("PASS 18: Low-relevance results excluded")

    print("\nRETRIEVAL STATISTICS")

    for key, value in service.get_statistics().items():

        print(f"{key}: {value}")

    print("=" * 60)
    print("SUCCESS: ALL 18 RETRIEVAL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":

    main()

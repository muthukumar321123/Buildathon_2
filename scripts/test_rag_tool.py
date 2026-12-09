
"""
CommercePilot AI - Custom CrewAI RAG Tool Tests.
"""

import json

from pathlib import Path

from crewai.tools import BaseTool

from tools.rag_tool import (
    FAQRAGTool,
    RAGToolInput,
    get_retrieval_service
)


ROOT = Path(__file__).resolve().parent.parent


def main():

    print("=" * 60)
    print("COMMERCEPILOT AI - CREWAI RAG TOOL TESTS")
    print("=" * 60)

    tool = FAQRAGTool()

    # TEST 1: Native CrewAI tool registration
    assert isinstance(tool, BaseTool)

    assert (
        tool.name == "search_support_knowledge"
    )

    print("PASS 01: CrewAI custom tool registered")

    # TEST 2: Pydantic input schema
    schema = tool.args_schema.model_json_schema()

    assert "query" in schema["properties"]
    assert "product_id" in schema["properties"]
    assert "document_type" in schema["properties"]
    assert "top_k" in schema["properties"]

    print("PASS 02: Tool input schema verified")

    # TEST 3: Product-specific retrieval
    payload = json.loads(
        tool.run(
            query=(
                "What is the warranty period "
                "of PROD-001?"
            ),
            product_id="PROD-001"
        )
    )

    assert payload["success"]
    assert payload["found"]
    assert payload["evidence"]

    assert all(
        item["product_id"] == "PROD-001"
        for item in payload["evidence"]
    )

    print("PASS 03: Product-specific RAG retrieval")

    # TEST 4: Source citations
    assert payload["sources"]

    for source in payload["sources"]:

        assert (
            ROOT / source["source"]
        ).is_file()

    print("PASS 04: Source references verified")

    # TEST 5: Policy retrieval
    policy = json.loads(
        tool.run(
            query="What is the return policy?",
            document_type="support_policy"
        )
    )

    assert policy["success"]
    assert policy["found"]

    assert any(
        item["source"].endswith("/returns.md")
        for item in policy["evidence"]
    )

    print("PASS 05: Support policy retrieval")

    # TEST 6: Invalid product handling
    invalid = json.loads(
        tool.run(
            query="Tell me about PROD-999"
        )
    )

    assert not invalid["success"]
    assert not invalid["found"]
    assert invalid["evidence"] == []

    print("PASS 06: Invalid product rejected")

    # TEST 7: Safe no-result handling
    no_result = json.loads(
        tool.run(
            query="What is the warranty of PROD-001?",
            document_type="support_policy"
        )
    )

    assert no_result["success"]
    assert not no_result["found"]
    assert no_result["evidence"] == []

    print("PASS 07: Safe no-result handling")

    # TEST 8: Shared retrieval service
    service_one = get_retrieval_service()

    service_two = get_retrieval_service()

    assert service_one is service_two

    print("PASS 08: FAISS service reused")

    # TEST 9: Input validation
    try:

        RAGToolInput(
            query="Warranty information",
            top_k=0
        )

    except ValueError:

        print("PASS 09: Invalid Top-K rejected")

    else:

        raise AssertionError(
            "Invalid Top-K was accepted."
        )

    print("\nSAMPLE RETRIEVED EVIDENCE")

    print(
        json.dumps(
            payload["evidence"][0],
            indent=2,
            ensure_ascii=False
        )
    )

    print("=" * 60)
    print("SUCCESS: ALL 9 CREWAI RAG TOOL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":

    main()

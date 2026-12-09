
"""
CommercePilot AI - Product MCP Tool Tests.

Tests product search and product details
through the actual MCP protocol.
"""

import asyncio
import json
import sys

from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


ROOT = Path(__file__).resolve().parent.parent


async def call_tool(session, name, arguments):
    """Execute an MCP tool and extract its response."""

    result = await session.call_tool(
        name,
        arguments=arguments
    )

    assert not result.isError, (
        f"MCP execution failed: {name}"
    )

    payload = getattr(
        result,
        "structuredContent",
        None
    )

    if isinstance(payload, dict) and "success" in payload:
        return payload

    for content in result.content:

        if content.type == "text":

            try:
                payload = json.loads(content.text)

                if isinstance(payload, dict):
                    return payload

            except json.JSONDecodeError:
                continue

    raise AssertionError(
        f"Invalid MCP response: {name}"
    )


async def main():

    print("=" * 55)
    print("COMMERCEPILOT AI - PRODUCT MCP TOOL TEST")
    print("=" * 55)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=str(ROOT)
    )

    async with stdio_client(server_params) as (
        read_stream,
        write_stream
    ):

        async with ClientSession(
            read_stream,
            write_stream
        ) as session:

            await session.initialize()

            # Test 1: Discover MCP tools
            response = await session.list_tools()

            names = [
                tool.name for tool in response.tools
            ]

            assert "search_products" in names
            assert "get_product_details" in names

            print("PASS: Product MCP tools discovered")

            # Test 2: Retrieve all products
            result = await call_tool(
                session,
                "search_products",
                {
                    "limit": 100,
                    "in_stock_only": False
                }
            )

            assert result["success"]
            assert result["total_matches"] == 100
            assert len(result["products"]) == 100

            all_products = result["products"]

            print("PASS: All 100 products retrieved")

            # Test 3: Category filter
            result = await call_tool(
                session,
                "search_products",
                {
                    "category": "Smartphones",
                    "limit": 100
                }
            )

            assert result["success"]
            assert result["total_matches"] == 10

            assert all(
                p["category"] == "Smartphones"
                for p in result["products"]
            )

            print("PASS: Category filter - 10 smartphones")

            # Test 4: Case-insensitive keyword search
            result = await call_tool(
                session,
                "search_products",
                {"query": "SMARTPHONES"}
            )

            assert result["success"]
            assert result["total_matches"] >= 10

            print("PASS: Case-insensitive keyword search")

            # Test 5: Brand filter
            brand = all_products[0]["brand"]

            result = await call_tool(
                session,
                "search_products",
                {
                    "brand": brand,
                    "limit": 100,
                    "in_stock_only": False
                }
            )

            assert result["success"]
            assert result["total_matches"] > 0

            assert all(
                p["brand"] == brand
                for p in result["products"]
            )

            print(f"PASS: Brand filter - {brand}")

            # Test 6: Price range filter
            prices = [
                p["price"] for p in all_products
            ]

            budget = sorted(prices)[49]

            result = await call_tool(
                session,
                "search_products",
                {
                    "min_price": 0,
                    "max_price": budget,
                    "limit": 100
                }
            )

            assert result["success"]
            assert result["total_matches"] > 0

            assert all(
                0 <= p["price"] <= budget
                for p in result["products"]
            )

            print("PASS: Price range filter")

            # Test 7: Sorting and result limit
            result = await call_tool(
                session,
                "search_products",
                {"limit": 5}
            )

            assert result["success"]
            assert len(result["products"]) == 5

            prices = [
                p["price"]
                for p in result["products"]
            ]

            assert prices == sorted(prices)

            print("PASS: Price sorting and result limit")

            # Test 8: Stock availability
            result = await call_tool(
                session,
                "search_products",
                {
                    "in_stock_only": True,
                    "limit": 100
                }
            )

            assert result["success"]
            assert result["returned_count"] > 0

            assert all(
                p["stock"] > 0 and p["in_stock"]
                for p in result["products"]
            )

            print("PASS: Stock availability filter")

            # Test 9: Product details
            result = await call_tool(
                session,
                "get_product_details",
                {"product_id": "PROD-001"}
            )

            assert result["success"]

            product = result["product"]

            assert product["product_id"] == "PROD-001"
            assert "specifications" in product
            assert "warranty_months" in product
            assert "compatibility" in product
            assert "limitations" in product

            print("PASS: Complete product details")

            print("\nSample product response:")
            print(json.dumps(
                product,
                indent=4,
                ensure_ascii=True
            ))

            # Test 10: Invalid product ID
            result = await call_tool(
                session,
                "get_product_details",
                {"product_id": "PROD-999"}
            )

            assert not result["success"]

            print("\nPASS: Invalid product ID handled")

            # Test 11: No matching products
            result = await call_tool(
                session,
                "search_products",
                {"query": "nonexistent_xyz_product"}
            )

            assert result["success"]
            assert result["total_matches"] == 0
            assert result["products"] == []

            print("PASS: Empty search result handled")

            # Test 12: Invalid price range
            result = await call_tool(
                session,
                "search_products",
                {
                    "min_price": 50000,
                    "max_price": 10000
                }
            )

            assert not result["success"]

            print("PASS: Invalid price range rejected")

            # Test 13: Invalid result limit
            result = await call_tool(
                session,
                "search_products",
                {"limit": 0}
            )

            assert not result["success"]

            print("PASS: Invalid result limit rejected")

    print("=" * 55)
    print("SUCCESS: ALL PRODUCT MCP TOOL TESTS PASSED")
    print("=" * 55)


if __name__ == "__main__":
    asyncio.run(main())

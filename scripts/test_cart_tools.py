
"""
CommercePilot AI - Cart MCP Tool Tests.

Tests actual MCP cart operations using temporary
Excel files and separate customer contexts.
"""

import asyncio
import os
import shutil
import sys
import tempfile

from pathlib import Path
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from scripts.test_product_tools import call_tool
from services.excel_service import ExcelService


ROOT = Path(__file__).resolve().parent.parent


@asynccontextmanager
async def connect(data_dir, customer_id):

    env = {
        **os.environ,
        "COMMERCEPILOT_DATA_DIR": str(data_dir),
        "COMMERCEPILOT_CUSTOMER_ID": customer_id
    }

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=str(ROOT),
        env=env
    )

    async with stdio_client(params) as (
        read_stream,
        write_stream
    ):

        async with ClientSession(
            read_stream,
            write_stream
        ) as session:

            await session.initialize()

            yield session


async def main():

    print("=" * 55)
    print("COMMERCEPILOT AI - CART MCP TOOL TEST")
    print("=" * 55)

    original_service = ExcelService()

    original_cart = original_service.read_records(
        "cart.xlsx"
    )

    assert original_cart == []

    with tempfile.TemporaryDirectory() as temp:

        data_dir = Path(temp)

        for filename in [
            "products.xlsx",
            "customers.xlsx",
            "orders.xlsx",
            "cart.xlsx"
        ]:

            shutil.copy2(
                ROOT / "data" / filename,
                data_dir / filename
            )

        service = ExcelService(data_dir)

        products = service.read_records(
            "products.xlsx"
        )

        product = next(
            p for p in products
            if p["product_id"] == "PROD-001"
        )

        price = int(product["price"])
        stock = int(product["stock"])

        async with connect(
            data_dir, "CUST-001"
        ) as session:

            # Test 1: Tool discovery
            response = await session.list_tools()

            names = {
                tool.name
                for tool in response.tools
            }

            assert {
                "add_to_cart",
                "get_cart",
                "update_cart_quantity",
                "remove_from_cart"
            }.issubset(names)

            print("PASS: All four cart MCP tools discovered")

            # Test 2: Empty cart
            result = await call_tool(
                session, "get_cart", {}
            )

            assert result["success"]
            assert result["unique_items"] == 0
            assert result["cart_total"] == 0

            print("PASS: Initial cart is empty")

            # Test 3: Add product
            result = await call_tool(
                session,
                "add_to_cart",
                {
                    "product_id": "PROD-001",
                    "quantity": 2
                }
            )

            assert result["success"]
            assert result["unique_items"] == 1
            assert result["total_quantity"] == 2
            assert result["cart_total"] == price * 2

            print("PASS: Product added - quantity = 2")

            # Test 4: Add same product again
            result = await call_tool(
                session,
                "add_to_cart",
                {
                    "product_id": "PROD-001",
                    "quantity": 3
                }
            )

            assert result["success"]
            assert result["unique_items"] == 1
            assert result["total_quantity"] == 5
            assert result["cart_total"] == price * 5

            rows = service.read_records("cart.xlsx")

            assert len(rows) == 1
            assert rows[0]["quantity"] == 5

            print("PASS: Existing quantity incremented to 5")
            print("PASS: No duplicate Excel cart rows")

            # Test 5: Update absolute quantity
            result = await call_tool(
                session,
                "update_cart_quantity",
                {
                    "product_id": "PROD-001",
                    "quantity": 3
                }
            )

            assert result["success"]
            assert result["total_quantity"] == 3
            assert result["cart_total"] == price * 3

            print("PASS: Absolute quantity updated to 3")

            # Test 6: Stock validation
            result = await call_tool(
                session,
                "add_to_cart",
                {
                    "product_id": "PROD-001",
                    "quantity": stock + 1
                }
            )

            assert not result["success"]

            result = await call_tool(
                session, "get_cart", {}
            )

            assert result["total_quantity"] == 3

            print("PASS: Insufficient stock rejected")
            print("PASS: Cart unchanged after stock rejection")

            # Test 7: Invalid quantities
            for quantity in [0, -1]:

                result = await call_tool(
                    session,
                    "add_to_cart",
                    {
                        "product_id": "PROD-001",
                        "quantity": quantity
                    }
                )

                assert not result["success"]

            print("PASS: Zero and negative quantities rejected")

            # Test 8: Invalid product
            result = await call_tool(
                session,
                "add_to_cart",
                {
                    "product_id": "PROD-999",
                    "quantity": 1
                }
            )

            assert not result["success"]

            print("PASS: Invalid product ID rejected")

            # Test 9: Correct catalogue price
            result = await call_tool(
                session, "get_cart", {}
            )

            assert result["items"][0]["unit_price"] == price
            assert result["items"][0]["subtotal"] == price * 3
            assert result["cart_total"] == price * 3

            print("PASS: Catalogue price and totals verified")

            # Test 10: Customer isolation
            async with connect(
                data_dir, "CUST-002"
            ) as customer_two:

                result = await call_tool(
                    customer_two, "get_cart", {}
                )

                assert result["success"]
                assert result["unique_items"] == 0

                result = await call_tool(
                    customer_two,
                    "add_to_cart",
                    {
                        "product_id": "PROD-001",
                        "quantity": 1
                    }
                )

                assert result["success"]
                assert result["customer_id"] == "CUST-002"
                assert result["total_quantity"] == 1

            result = await call_tool(
                session, "get_cart", {}
            )

            assert result["customer_id"] == "CUST-001"
            assert result["total_quantity"] == 3

            print("PASS: Customer carts are isolated")

            # Test 11: Remove product
            result = await call_tool(
                session,
                "remove_from_cart",
                {"product_id": "PROD-001"}
            )

            assert result["success"]
            assert result["unique_items"] == 0
            assert result["cart_total"] == 0

            print("PASS: Product removed successfully")

            # Test 12: Remove nonexistent item
            result = await call_tool(
                session,
                "remove_from_cart",
                {"product_id": "PROD-001"}
            )

            assert not result["success"]

            print("PASS: Missing cart item handled")

        # Test 13: Other customer's cart remains intact
        rows = service.read_records("cart.xlsx")

        assert len(rows) == 1
        assert rows[0]["customer_id"] == "CUST-002"
        assert rows[0]["quantity"] == 1

        print("PASS: Other customer's cart remains intact")

        # Test 14: Invalid customer context
        async with connect(
            data_dir, "CUST-999"
        ) as invalid_customer:

            result = await call_tool(
                invalid_customer, "get_cart", {}
            )

            assert not result["success"]

        print("PASS: Invalid customer rejected")

    # Test 15: Original data remains unchanged
    assert original_service.read_records(
        "cart.xlsx"
    ) == original_cart

    print("PASS: Original cart remains empty")

    print("=" * 55)
    print("SUCCESS: ALL CART MCP TOOL TESTS PASSED")
    print("=" * 55)


if __name__ == "__main__":
    asyncio.run(main())

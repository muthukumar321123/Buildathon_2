
"""
CommercePilot AI - End-to-End MCP Integration Test.

Validates the complete customer journey across
Product, Cart and Order services using MCP.

Original Excel data is protected by temporary copies.
"""

import asyncio
import hashlib
import shutil
import tempfile

from pathlib import Path

from scripts.test_cart_tools import connect
from scripts.test_product_tools import call_tool
from services.excel_service import ExcelService


ROOT = Path(__file__).resolve().parent.parent

FILES = [
    "products.xlsx",
    "customers.xlsx",
    "cart.xlsx",
    "orders.xlsx"
]

EXPECTED_TOOLS = {
    "health_check",
    "search_products",
    "get_product_details",
    "add_to_cart",
    "get_cart",
    "update_cart_quantity",
    "remove_from_cart",
    "get_customer_orders",
    "get_order_status",
    "track_order"
}


def file_hash(path):
    """Generate a SHA-256 checksum for a file."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


async def main():

    print("=" * 60)
    print("COMMERCEPILOT AI - MCP INTEGRATION TEST")
    print("=" * 60)

    # Record original Excel file checksums
    original_hashes = {
        filename: file_hash(ROOT / "data" / filename)
        for filename in FILES
    }

    with tempfile.TemporaryDirectory() as temp:

        data_dir = Path(temp)

        # Create isolated test dataset
        for filename in FILES:

            shutil.copy2(
                ROOT / "data" / filename,
                data_dir / filename
            )

        excel = ExcelService(data_dir)

        print("PASS: Isolated test dataset created")

        async with connect(
            data_dir, "CUST-001"
        ) as session:

            # Test 1: Discover complete MCP inventory
            response = await session.list_tools()

            discovered = {
                tool.name for tool in response.tools
            }

            assert discovered == EXPECTED_TOOLS

            print("PASS: All 10 MCP tools discovered")

            # Test 2: Verify initial cart
            result = await call_tool(
                session, "get_cart", {}
            )

            assert result["success"]
            assert result["unique_items"] == 0

            print("PASS: Initial customer cart is empty")

            # Test 3: Search product catalogue
            result = await call_tool(
                session,
                "search_products",
                {
                    "category": "Smartphones",
                    "limit": 10
                }
            )

            assert result["success"]
            assert result["total_matches"] == 10

            product = next(
                p for p in result["products"]
                if p["stock"] >= 5
            )

            product_id = product["product_id"]
            price = product["price"]

            print(
                f"PASS: Product search - {product_id}"
            )

            # Test 4: Retrieve selected product details
            result = await call_tool(
                session,
                "get_product_details",
                {"product_id": product_id}
            )

            assert result["success"]
            assert result["product"]["price"] == price
            assert "specifications" in result["product"]

            print("PASS: Product details and price verified")

            # Test 5: Add product to cart
            result = await call_tool(
                session,
                "add_to_cart",
                {
                    "product_id": product_id,
                    "quantity": 2
                }
            )

            assert result["success"]
            assert result["total_quantity"] == 2
            assert result["cart_total"] == price * 2

            print("PASS: Product added to cart")

            # Test 6: Add same product again
            result = await call_tool(
                session,
                "add_to_cart",
                {
                    "product_id": product_id,
                    "quantity": 3
                }
            )

            assert result["success"]
            assert result["unique_items"] == 1
            assert result["total_quantity"] == 5
            assert result["cart_total"] == price * 5

            print("PASS: Existing quantity incremented to 5")

            # Test 7: Verify Excel persistence
            records = excel.read_records("cart.xlsx")

            customer_rows = [
                row for row in records
                if row["customer_id"] == "CUST-001"
            ]

            assert len(customer_rows) == 1
            assert customer_rows[0]["quantity"] == 5
            assert customer_rows[0]["product_id"] == product_id
            assert customer_rows[0]["unit_price"] == price

            print("PASS: Excel persistence and duplicate prevention")

            # Test 8: Update cart quantity
            result = await call_tool(
                session,
                "update_cart_quantity",
                {
                    "product_id": product_id,
                    "quantity": 3
                }
            )

            assert result["success"]
            assert result["total_quantity"] == 3
            assert result["cart_total"] == price * 3

            print("PASS: Cart quantity updated to 3")

            # Test 9: Retrieve order history
            result = await call_tool(
                session,
                "get_customer_orders",
                {}
            )

            assert result["success"]
            assert result["total_orders"] == 5

            assert all(
                order["customer_id"] == "CUST-001"
                for order in result["orders"]
            )

            print("PASS: Customer order history retrieved")

            # Test 10: Retrieve order status
            result = await call_tool(
                session,
                "get_order_status",
                {"order_id": "ORD-1001"}
            )

            assert result["success"]
            assert result["order"]["status"] == "PLACED"
            assert not result["order"]["ponr_reached"]

            print("PASS: Order status and pre-PONR verified")

            # Test 11: Shipment tracking
            result = await call_tool(
                session,
                "track_order",
                {"order_id": "ORD-1201"}
            )

            assert result["success"]
            assert result["tracking_available"]
            assert result["tracking_number"]
            assert result["ponr_reached"]
            assert not result["modification_allowed"]

            print("PASS: Shipment tracking and post-PONR verified")

            # Test 12: Customer isolation
            async with connect(
                data_dir, "CUST-002"
            ) as second_customer:

                result = await call_tool(
                    second_customer, "get_cart", {}
                )

                assert result["success"]
                assert result["unique_items"] == 0

                result = await call_tool(
                    second_customer,
                    "get_order_status",
                    {"order_id": "ORD-1001"}
                )

                assert not result["success"]

            print("PASS: Cross-customer access blocked")

            # Test 13: Verify cart after order operations
            result = await call_tool(
                session, "get_cart", {}
            )

            assert result["success"]
            assert result["unique_items"] == 1
            assert result["total_quantity"] == 3
            assert result["cart_total"] == price * 3

            print("PASS: Cart unchanged by order operations")

            # Test 14: Remove product
            result = await call_tool(
                session,
                "remove_from_cart",
                {"product_id": product_id}
            )

            assert result["success"]
            assert result["unique_items"] == 0
            assert result["cart_total"] == 0

            print("PASS: Product removed successfully")

            # Test 15: Final cart verification
            result = await call_tool(
                session, "get_cart", {}
            )

            assert result["success"]
            assert result["items"] == []
            assert result["total_quantity"] == 0

            print("PASS: Final cart is empty")

        assert excel.read_records("cart.xlsx") == []

        print("PASS: Excel cart cleanup verified")

    # Test 16: Verify original files byte-for-byte
    for filename in FILES:

        current_hash = file_hash(
            ROOT / "data" / filename
        )

        assert current_hash == original_hashes[filename], (
            f"Original file modified: {filename}"
        )

        print(f"PASS: Original {filename} unchanged")

    print("=" * 60)
    print("SUCCESS: ALL MCP INTEGRATION TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())

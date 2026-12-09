
"""
CommercePilot AI - Order MCP Tool Tests.

Tests order history, order status, tracking,
customer isolation and PONR validation.
"""

import asyncio
import json

from pathlib import Path

from scripts.test_cart_tools import connect
from scripts.test_product_tools import call_tool
from services.excel_service import ExcelService


ROOT = Path(__file__).resolve().parent.parent


async def main():

    print("=" * 55)
    print("COMMERCEPILOT AI - ORDER MCP TOOL TEST")
    print("=" * 55)

    service = ExcelService()

    original_orders = service.read_records(
        "orders.xlsx"
    )

    assert len(original_orders) == 250

    async with connect(
        ROOT / "data", "CUST-001"
    ) as session:

        # Test 1: Tool discovery
        response = await session.list_tools()

        names = {
            tool.name
            for tool in response.tools
        }

        assert {
            "get_customer_orders",
            "get_order_status",
            "track_order"
        }.issubset(names)

        assert len(names) == 10

        print("PASS: All 10 MCP tools discovered")

        # Test 2: Customer order history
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

        print("PASS: Customer order history - 5 orders")

        # Test 3: Order status filtering
        result = await call_tool(
            session,
            "get_customer_orders",
            {"status": "SHIPPED"}
        )

        assert result["success"]
        assert result["total_orders"] == 1

        assert all(
            order["status"] == "SHIPPED"
            for order in result["orders"]
        )

        print("PASS: Order status filter")

        # Test 4: Result limit
        result = await call_tool(
            session,
            "get_customer_orders",
            {"limit": 2}
        )

        assert result["success"]
        assert result["total_orders"] == 5
        assert result["returned_count"] == 2

        print("PASS: Order result limit")

        # Test 5: Retrieve order details
        result = await call_tool(
            session,
            "get_order_status",
            {"order_id": "ORD-1001"}
        )

        assert result["success"]

        order = result["order"]

        assert order["order_id"] == "ORD-1001"
        assert order["status"] == "PLACED"
        assert order["customer_id"] == "CUST-001"

        assert order["total_amount"] == (
            order["quantity"] * order["unit_price"]
        )

        print("PASS: Complete order details retrieved")

        # Test 6: Pre-PONR validation
        assert not order["ponr_reached"]
        assert order["modification_allowed"]

        print("PASS: Pre-PONR order identified")

        # Test 7: Unshipped order tracking
        result = await call_tool(
            session,
            "track_order",
            {"order_id": "ORD-1001"}
        )

        assert result["success"]
        assert not result["tracking_available"]
        assert result["tracking_number"] is None

        print("PASS: Pre-shipment tracking handled")

        # Test 8: Shipped order tracking
        result = await call_tool(
            session,
            "track_order",
            {"order_id": "ORD-1201"}
        )

        assert result["success"]
        assert result["status"] == "SHIPPED"
        assert result["tracking_available"]
        assert result["tracking_number"]
        assert result["expected_delivery"]

        print("PASS: Shipment tracking retrieved")

        # Test 9: Post-PONR validation
        assert result["ponr_reached"]
        assert not result["modification_allowed"]

        print("PASS: Post-PONR order identified")

        # Test 10: Lifecycle timeline
        timeline = result["timeline"]

        assert len(timeline) == 7

        current = [
            stage for stage in timeline
            if stage["state"] == "CURRENT"
        ]

        assert len(current) == 1
        assert current[0]["stage"] == "SHIPPED"

        print("PASS: Order lifecycle timeline")

        print("\nSample tracking response:")

        print(json.dumps(
            result,
            indent=4,
            ensure_ascii=True
        ))

        # Test 11: Invalid order ID
        result = await call_tool(
            session,
            "get_order_status",
            {"order_id": "ORD-9999"}
        )

        assert not result["success"]

        print("\nPASS: Invalid order ID rejected")

        # Test 12: Cross-customer order access
        result = await call_tool(
            session,
            "get_order_status",
            {"order_id": "ORD-1002"}
        )

        assert not result["success"]

        result = await call_tool(
            session,
            "track_order",
            {"order_id": "ORD-1002"}
        )

        assert not result["success"]

        print("PASS: Cross-customer order access blocked")

        # Test 13: Invalid status filter
        result = await call_tool(
            session,
            "get_customer_orders",
            {"status": "INVALID_STATUS"}
        )

        assert not result["success"]

        print("PASS: Invalid status filter rejected")

        # Test 14: Invalid result limit
        result = await call_tool(
            session,
            "get_customer_orders",
            {"limit": 0}
        )

        assert not result["success"]

        print("PASS: Invalid result limit rejected")

    # Test 15: Separate customer session
    async with connect(
        ROOT / "data", "CUST-002"
    ) as session:

        result = await call_tool(
            session,
            "get_customer_orders",
            {}
        )

        assert result["success"]
        assert result["total_orders"] == 5

        assert all(
            order["customer_id"] == "CUST-002"
            for order in result["orders"]
        )

        result = await call_tool(
            session,
            "get_order_status",
            {"order_id": "ORD-1002"}
        )

        assert result["success"]

        result = await call_tool(
            session,
            "get_order_status",
            {"order_id": "ORD-1001"}
        )

        assert not result["success"]

        print("PASS: Separate customer session verified")

    # Test 16: Invalid customer
    async with connect(
        ROOT / "data", "CUST-999"
    ) as session:

        result = await call_tool(
            session,
            "get_customer_orders",
            {}
        )

        assert not result["success"]

        print("PASS: Invalid customer rejected")

    # Test 17: Original orders unchanged
    final_orders = service.read_records(
        "orders.xlsx"
    )

    assert final_orders == original_orders

    print("PASS: All 250 original orders unchanged")

    print("=" * 55)
    print("SUCCESS: ALL ORDER MCP TOOL TESTS PASSED")
    print("=" * 55)


if __name__ == "__main__":
    asyncio.run(main())

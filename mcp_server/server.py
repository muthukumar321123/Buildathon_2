"""
CommercePilot AI - MCP Server.

Exposes Excel-based business tools
using Model Context Protocol.
"""

from mcp.server.fastmcp import FastMCP

from services.product_service import product_service
import os

from pathlib import Path

from services.excel_service import ExcelService, DATA_DIR
from services.cart_service import CartService
from services.order_service import OrderService


# Initialize MCP Server
mcp = FastMCP("CommercePilot-Excel-MCP")


# Cart data directory
cart_data_dir = Path(
    os.getenv("COMMERCEPILOT_DATA_DIR", str(DATA_DIR))
)

cart_service = CartService(
    ExcelService(cart_data_dir)
)

order_service = OrderService(
    ExcelService(cart_data_dir)
)


# Customer context supplied by the application.
# Default customer is for local development only.
ACTIVE_CUSTOMER_ID = os.getenv(
    "COMMERCEPILOT_CUSTOMER_ID",
    "CUST-001"
).strip().upper()


@mcp.tool()
def health_check() -> dict:
    """Check whether the CommercePilot MCP Server is operational."""

    return {
        "status": "healthy",
        "server": "CommercePilot-Excel-MCP",
        "version": "1.0.0",
        "message": "MCP Server is running successfully."
    }


@mcp.tool()
def search_products(
    query: str = "",
    category: str = "",
    brand: str = "",
    min_price: float = 0,
    max_price: float | None = None,
    in_stock_only: bool = True,
    limit: int = 10
) -> dict:
    """
    Search the ecommerce product catalogue.

    Use this tool when a customer wants to browse,
    find or filter products by keyword, category,
    brand, budget or stock availability.

    All prices are in Indian Rupees (INR).

    Args:
        query: Product name, ID or search keyword.
        category: Exact product category.
        brand: Exact product brand.
        min_price: Minimum acceptable price.
        max_price: Maximum acceptable price.
        in_stock_only: Return available products only.
        limit: Maximum number of results, from 1 to 100.
    """

    return product_service.search_products(
        query=query,
        category=category,
        brand=brand,
        min_price=min_price,
        max_price=max_price,
        in_stock_only=in_stock_only,
        limit=limit
    )


@mcp.tool()
def get_product_details(
    product_id: str
) -> dict:
    """
    Retrieve complete details for a specific product.

    Use this tool when a customer asks about a
    product's price, stock, specifications,
    warranty, compatibility or limitations.

    Args:
        product_id: Unique product ID, for example PROD-001.
    """

    return product_service.get_product_details(
        product_id=product_id
    )


@mcp.tool()
def add_to_cart(
    product_id: str,
    quantity: int = 1
) -> dict:
    """
    Add a product to the current customer's cart.

    If the product already exists in the cart,
    increment its existing quantity.

    Validate stock before updating.
    Use catalogue prices only.

    Args:
        product_id: Product ID, for example PROD-001.
        quantity: Additional quantity to add.
    """

    return cart_service.add_to_cart(
        customer_id=ACTIVE_CUSTOMER_ID,
        product_id=product_id,
        quantity=quantity
    )


@mcp.tool()
def get_cart() -> dict:
    """
    Retrieve the current customer's shopping cart.

    Returns product IDs, names, quantities,
    unit prices, subtotals and total cart amount.
    """

    return cart_service.get_cart(
        customer_id=ACTIVE_CUSTOMER_ID
    )


@mcp.tool()
def update_cart_quantity(
    product_id: str,
    quantity: int
) -> dict:
    """
    Set the absolute quantity of an existing cart item.

    This replaces the current quantity rather than
    incrementing it.

    Use remove_from_cart to remove an item.

    Args:
        product_id: Product ID.
        quantity: New total quantity, greater than zero.
    """

    return cart_service.update_cart_quantity(
        customer_id=ACTIVE_CUSTOMER_ID,
        product_id=product_id,
        quantity=quantity
    )


@mcp.tool()
def remove_from_cart(
    product_id: str
) -> dict:
    """
    Remove a product completely from the
    current customer's shopping cart.

    Args:
        product_id: Product ID to remove.
    """

    return cart_service.remove_from_cart(
        customer_id=ACTIVE_CUSTOMER_ID,
        product_id=product_id
    )


# ============================================================
# NEW TOOL - CLEAR SHOPPING CART
# ============================================================

@mcp.tool()
def clear_cart() -> dict:
    """
    Remove all products from the active customer's
    shopping cart.

    Use this tool only when the customer explicitly
    requests to clear, empty or remove all items
    from their shopping cart.

    Do not use this tool for removing an individual
    product or clearing conversation history.

    The customer identity is controlled by the
    application and cannot be overridden.

    Other customers' carts remain unchanged.

    Returns the updated cart, removed item count,
    total quantity and cart total.

    An already empty cart is a successful outcome.
    """

    return cart_service.clear_cart(
        customer_id=ACTIVE_CUSTOMER_ID
    )


@mcp.tool()
def get_customer_orders(
    status: str = "",
    limit: int = 20
) -> dict:
    """
    Retrieve the current customer's order history.

    Use this tool when the customer asks to see
    previous orders, recent orders or orders
    with a particular status.

    Args:
        status: Optional order status filter.
                PLACED, CONFIRMED, PROCESSING,
                PACKED, SHIPPED, OUT_FOR_DELIVERY
                or DELIVERED.
        limit: Maximum number of orders to return.
    """

    return order_service.get_customer_orders(
        customer_id=ACTIVE_CUSTOMER_ID,
        status=status,
        limit=limit
    )


@mcp.tool()
def get_order_status(
    order_id: str
) -> dict:
    """
    Retrieve details and status of a specific order
    belonging to the current customer.

    Returns product details, order amount, current
    status, expected delivery and PONR information.

    Args:
        order_id: Order ID, for example ORD-1001.
    """

    return order_service.get_order_status(
        customer_id=ACTIVE_CUSTOMER_ID,
        order_id=order_id
    )


@mcp.tool()
def track_order(
    order_id: str
) -> dict:
    """
    Retrieve shipment tracking information for
    an order belonging to the current customer.

    Use this tool when the customer asks where
    their order is, when it will arrive, or asks
    for the shipment tracking number.

    Returns shipment status, tracking reference,
    expected delivery and order lifecycle timeline.

    Args:
        order_id: Unique order ID.
    """

    return order_service.track_order(
        customer_id=ACTIVE_CUSTOMER_ID,
        order_id=order_id
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")

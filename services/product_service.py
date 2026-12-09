
"""
CommercePilot AI - Product Service.

Provides product search, filtering and
detailed product information.
"""

from services.excel_service import (
    excel_service,
    ExcelServiceError
)


class ProductService:

    def search_products(
        self,
        query: str = "",
        category: str = "",
        brand: str = "",
        min_price: float = 0,
        max_price: float | None = None,
        in_stock_only: bool = True,
        limit: int = 10
    ) -> dict:
        """Search and filter the product catalogue."""

        # Validate input
        if min_price < 0:
            return {
                "success": False,
                "message": "Minimum price cannot be negative."
            }

        if max_price is not None and max_price < min_price:
            return {
                "success": False,
                "message": "Invalid price range."
            }

        if not 1 <= limit <= 100:
            return {
                "success": False,
                "message": "Limit must be between 1 and 100."
            }

        try:
            products = excel_service.read_records(
                "products.xlsx"
            )

            query = query.strip().casefold()
            category = category.strip().casefold()
            brand = brand.strip().casefold()

            matches = []

            for product in products:

                searchable_text = " ".join([
                    str(product["product_id"]),
                    str(product["name"]),
                    str(product["brand"]),
                    str(product["category"]),
                    str(product["specifications"])
                ]).casefold()

                # Search keyword
                if query and query not in searchable_text:
                    continue

                # Category filter
                if category and category != str(
                    product["category"]
                ).casefold():
                    continue

                # Brand filter
                if brand and brand != str(
                    product["brand"]
                ).casefold():
                    continue

                # Price filters
                price = float(product["price"])

                if price < min_price:
                    continue

                if max_price is not None and price > max_price:
                    continue

                # Stock availability
                if in_stock_only and int(product["stock"]) <= 0:
                    continue

                matches.append({
                    "product_id": product["product_id"],
                    "name": product["name"],
                    "brand": product["brand"],
                    "category": product["category"],
                    "price": product["price"],
                    "currency": "INR",
                    "stock": product["stock"],
                    "in_stock": int(product["stock"]) > 0,
                    "warranty_months": product["warranty_months"]
                })

            # Sort from lowest to highest price
            matches.sort(
                key=lambda item: item["price"]
            )

            total_matches = len(matches)
            results = matches[:limit]

            return {
                "success": True,
                "total_matches": total_matches,
                "returned_count": len(results),
                "currency": "INR",
                "products": results,
                "message": (
                    f"Found {total_matches} matching products."
                    if total_matches
                    else "No matching products found."
                )
            }

        except ExcelServiceError:
            return {
                "success": False,
                "message": "Product catalogue is temporarily unavailable."
            }

    def get_product_details(
        self,
        product_id: str
    ) -> dict:
        """Retrieve complete product information."""

        product_id = product_id.strip().upper()

        if not product_id:
            return {
                "success": False,
                "message": "Product ID is required."
            }

        try:
            products = excel_service.read_records(
                "products.xlsx"
            )

            for product in products:

                if product["product_id"] == product_id:

                    return {
                        "success": True,
                        "product": {
                            **product,
                            "currency": "INR",
                            "in_stock": int(product["stock"]) > 0
                        },
                        "message": "Product details retrieved."
                    }

            return {
                "success": False,
                "message": f"Product {product_id} not found."
            }

        except ExcelServiceError:
            return {
                "success": False,
                "message": "Product catalogue is temporarily unavailable."
            }


# Shared product service instance
product_service = ProductService()


"""
CommercePilot AI - Cart Service.

Provides customer-specific cart management,
stock validation, duplicate prevention,
quantity updates and cart total calculation.
"""

from services.excel_service import (
    ExcelService,
    ExcelServiceError,
    excel_service
)


class CartService:

    def __init__(self, service: ExcelService = excel_service):
        self.excel = service

    @staticmethod
    def _error(message: str) -> dict:
        return {
            "success": False,
            "message": message
        }

    def _customer_exists(self, customer_id: str) -> bool:

        customers = self.excel.read_records(
            "customers.xlsx"
        )

        return any(
            c["customer_id"] == customer_id
            for c in customers
        )

    def _get_product(self, product_id: str):

        products = self.excel.read_records(
            "products.xlsx"
        )

        return next(
            (
                p for p in products
                if p["product_id"] == product_id
            ),
            None
        )

    @staticmethod
    def _valid_quantity(quantity: int) -> bool:

        return (
            type(quantity) is int
            and quantity > 0
        )

    def _build_cart(
        self,
        customer_id: str,
        records: list[dict],
        products: list[dict]
    ) -> dict:

        product_map = {
            p["product_id"]: p
            for p in products
        }

        items = []

        for record in records:

            if record["customer_id"] != customer_id:
                continue

            product = product_map.get(
                record["product_id"], {}
            )

            quantity = int(record["quantity"])
            unit_price = int(record["unit_price"])

            items.append({
                "product_id": record["product_id"],
                "name": product.get(
                    "name", "Unknown product"
                ),
                "category": product.get(
                    "category", ""
                ),
                "quantity": quantity,
                "unit_price": unit_price,
                "subtotal": quantity * unit_price
            })

        return {
            "success": True,
            "customer_id": customer_id,
            "currency": "INR",
            "unique_items": len(items),
            "total_quantity": sum(
                item["quantity"] for item in items
            ),
            "cart_total": sum(
                item["subtotal"] for item in items
            ),
            "items": items
        }

    def get_cart(self, customer_id: str) -> dict:
        """Retrieve a customer's shopping cart."""

        customer_id = customer_id.strip().upper()

        try:

            if not self._customer_exists(customer_id):
                return self._error("Customer not found.")

            records = self.excel.read_records(
                "cart.xlsx"
            )

            products = self.excel.read_records(
                "products.xlsx"
            )

            return self._build_cart(
                customer_id,
                records,
                products
            )

        except ExcelServiceError:
            return self._error(
                "Cart is temporarily unavailable."
            )

    def add_to_cart(
        self,
        customer_id: str,
        product_id: str,
        quantity: int = 1
    ) -> dict:
        """Add a product or increment existing quantity."""

        customer_id = customer_id.strip().upper()
        product_id = product_id.strip().upper()

        if not self._valid_quantity(quantity):
            return self._error(
                "Quantity must be a positive integer."
            )

        try:

            if not self._customer_exists(customer_id):
                return self._error("Customer not found.")

            products = self.excel.read_records(
                "products.xlsx"
            )

            product = next(
                (
                    p for p in products
                    if p["product_id"] == product_id
                ),
                None
            )

            if product is None:
                return self._error("Product not found.")

            stock = int(product["stock"])
            price = int(product["price"])

            def update(records):

                existing = next(
                    (
                        row for row in records
                        if row["customer_id"] == customer_id
                        and row["product_id"] == product_id
                    ),
                    None
                )

                current_quantity = (
                    int(existing["quantity"])
                    if existing else 0
                )

                new_quantity = current_quantity + quantity

                if new_quantity > stock:
                    return self._error(
                        f"Insufficient stock. Available: {stock}."
                    )

                if existing is not None:

                    existing["quantity"] = new_quantity
                    existing["unit_price"] = price

                    message = (
                        "Existing cart quantity increased."
                    )

                else:

                    records.append({
                        "customer_id": customer_id,
                        "product_id": product_id,
                        "quantity": quantity,
                        "unit_price": price
                    })

                    message = "Product added to cart."

                result = self._build_cart(
                    customer_id,
                    records,
                    products
                )

                result["message"] = message

                return result

            return self.excel.update_records(
                "cart.xlsx",
                update
            )

        except ExcelServiceError:
            return self._error(
                "Unable to update cart. Please try again."
            )

    def update_cart_quantity(
        self,
        customer_id: str,
        product_id: str,
        quantity: int
    ) -> dict:
        """Set an existing cart item's absolute quantity."""

        customer_id = customer_id.strip().upper()
        product_id = product_id.strip().upper()

        if not self._valid_quantity(quantity):
            return self._error(
                "Quantity must be a positive integer."
            )

        try:

            if not self._customer_exists(customer_id):
                return self._error("Customer not found.")

            products = self.excel.read_records(
                "products.xlsx"
            )

            product = next(
                (
                    p for p in products
                    if p["product_id"] == product_id
                ),
                None
            )

            if product is None:
                return self._error("Product not found.")

            stock = int(product["stock"])

            if quantity > stock:
                return self._error(
                    f"Insufficient stock. Available: {stock}."
                )

            def update(records):

                existing = next(
                    (
                        row for row in records
                        if row["customer_id"] == customer_id
                        and row["product_id"] == product_id
                    ),
                    None
                )

                if existing is None:
                    return self._error(
                        "Product is not in the cart."
                    )

                existing["quantity"] = quantity
                existing["unit_price"] = int(
                    product["price"]
                )

                result = self._build_cart(
                    customer_id,
                    records,
                    products
                )

                result["message"] = (
                    "Cart quantity updated."
                )

                return result

            return self.excel.update_records(
                "cart.xlsx",
                update
            )

        except ExcelServiceError:
            return self._error(
                "Unable to update cart quantity."
            )

    def remove_from_cart(
        self,
        customer_id: str,
        product_id: str
    ) -> dict:
        """Remove a specific product from the cart."""

        customer_id = customer_id.strip().upper()
        product_id = product_id.strip().upper()

        try:

            if not self._customer_exists(customer_id):
                return self._error("Customer not found.")

            products = self.excel.read_records(
                "products.xlsx"
            )

            def update(records):

                original_count = len(records)

                records[:] = [
                    row for row in records
                    if not (
                        row["customer_id"] == customer_id
                        and row["product_id"] == product_id
                    )
                ]

                if len(records) == original_count:
                    return self._error(
                        "Product is not in the cart."
                    )

                result = self._build_cart(
                    customer_id,
                    records,
                    products
                )

                result["message"] = (
                    "Product removed from cart."
                )

                return result

            return self.excel.update_records(
                "cart.xlsx",
                update
            )

        except ExcelServiceError:
            return self._error(
                "Unable to remove product from cart."
            )


    def clear_cart(self, customer_id: str) -> dict:
        """Remove all cart items for the specified customer only."""

        customer_id = customer_id.strip().upper()

        try:
            if not self._customer_exists(customer_id):
                return self._error("Customer not found.")

            def update(records):
                original_count = len(records)

                records[:] = [
                    row for row in records
                    if row["customer_id"] != customer_id
                ]

                removed_items = original_count - len(records)
                result = self._build_cart(customer_id, records, [])
                result["removed_items"] = removed_items
                result["message"] = (
                    "Shopping cart cleared successfully."
                    if removed_items else "Shopping cart is already empty."
                )
                return result

            return self.excel.update_records("cart.xlsx", update)

        except ExcelServiceError:
            return self._error(
                "Unable to clear cart. Verify cart status before retrying."
            )


# Shared cart service instance
cart_service = CartService()

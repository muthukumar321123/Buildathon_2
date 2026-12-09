
"""
CommercePilot AI - Order Service.

Provides customer-specific order history,
order status, shipment tracking and PONR details.
"""

from services.excel_service import (
    ExcelService,
    ExcelServiceError,
    excel_service
)


ORDER_STATUSES = (
    "PLACED",
    "CONFIRMED",
    "PROCESSING",
    "PACKED",
    "SHIPPED",
    "OUT_FOR_DELIVERY",
    "DELIVERED"
)

# Order modification is restricted from PACKED onward.
PONR_STATUSES = {
    "PACKED",
    "SHIPPED",
    "OUT_FOR_DELIVERY",
    "DELIVERED"
}

# Shipment tracking is available only after shipping.
SHIPMENT_STATUSES = {
    "SHIPPED",
    "OUT_FOR_DELIVERY",
    "DELIVERED"
}

STATUS_MESSAGES = {
    "PLACED": "Your order has been placed.",
    "CONFIRMED": "Your order has been confirmed.",
    "PROCESSING": "Your order is being prepared.",
    "PACKED": "Your order is packed for shipment.",
    "SHIPPED": "Your order has been shipped.",
    "OUT_FOR_DELIVERY": "Your order is out for delivery.",
    "DELIVERED": "Your order has been delivered."
}


class OrderService:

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
            customer["customer_id"] == customer_id
            for customer in customers
        )

    def _get_product_map(self) -> dict:

        products = self.excel.read_records(
            "products.xlsx"
        )

        return {
            product["product_id"]: product
            for product in products
        }

    def _format_order(
        self,
        order: dict,
        product_map: dict
    ) -> dict:

        product = product_map.get(
            order["product_id"], {}
        )

        status = str(order["status"]).upper()

        ponr_reached = status in PONR_STATUSES

        return {
            "order_id": order["order_id"],
            "customer_id": order["customer_id"],
            "product_id": order["product_id"],
            "product_name": product.get(
                "name", "Unknown product"
            ),
            "quantity": int(order["quantity"]),
            "unit_price": int(order["unit_price"]),
            "total_amount": int(order["total_amount"]),
            "currency": "INR",
            "status": status,
            "status_message": STATUS_MESSAGES.get(
                status, "Order status unavailable."
            ),
            "order_date": str(order["order_date"]),
            "expected_delivery": str(
                order["expected_delivery"]
            ),
            "tracking_number": (
                order.get("tracking_number") or None
            ),
            "ponr_reached": ponr_reached,
            "modification_allowed": (
                status in ORDER_STATUSES
                and not ponr_reached
            )
        }

    def get_customer_orders(
        self,
        customer_id: str,
        status: str = "",
        limit: int = 20
    ) -> dict:
        """Retrieve orders belonging to one customer."""

        customer_id = customer_id.strip().upper()

        status = (
            status.strip()
            .upper()
            .replace(" ", "_")
            .replace("-", "_")
        )

        if status and status not in ORDER_STATUSES:

            return self._error(
                "Invalid order status filter."
            )

        if not 1 <= limit <= 100:

            return self._error(
                "Limit must be between 1 and 100."
            )

        try:

            if not self._customer_exists(customer_id):
                return self._error("Customer not found.")

            orders = self.excel.read_records(
                "orders.xlsx"
            )

            product_map = self._get_product_map()

            matches = [
                self._format_order(order, product_map)
                for order in orders
                if order["customer_id"] == customer_id
                and (
                    not status
                    or order["status"] == status
                )
            ]

            # Most recent orders first.
            matches.sort(
                key=lambda order: (
                    order["order_date"],
                    order["order_id"]
                ),
                reverse=True
            )

            return {
                "success": True,
                "customer_id": customer_id,
                "total_orders": len(matches),
                "returned_count": len(matches[:limit]),
                "orders": matches[:limit],
                "message": (
                    f"Found {len(matches)} matching orders."
                    if matches
                    else "No matching orders found."
                )
            }

        except ExcelServiceError:

            return self._error(
                "Order history is temporarily unavailable."
            )

    def get_order_status(
        self,
        customer_id: str,
        order_id: str
    ) -> dict:
        """Retrieve a specific customer's order."""

        customer_id = customer_id.strip().upper()
        order_id = order_id.strip().upper()

        if not order_id:
            return self._error("Order ID is required.")

        try:

            if not self._customer_exists(customer_id):
                return self._error("Customer not found.")

            orders = self.excel.read_records(
                "orders.xlsx"
            )

            order = next(
                (
                    row for row in orders
                    if row["order_id"] == order_id
                    and row["customer_id"] == customer_id
                ),
                None
            )

            if order is None:

                return self._error(
                    "Order not found for the current customer."
                )

            product_map = self._get_product_map()

            return {
                "success": True,
                "order": self._format_order(
                    order,
                    product_map
                ),
                "message": "Order details retrieved."
            }

        except ExcelServiceError:

            return self._error(
                "Order information is temporarily unavailable."
            )

    def track_order(
        self,
        customer_id: str,
        order_id: str
    ) -> dict:
        """Retrieve shipment and delivery information."""

        result = self.get_order_status(
            customer_id=customer_id,
            order_id=order_id
        )

        if not result["success"]:
            return result

        order = result["order"]

        status = order["status"]

        tracking_available = (
            status in SHIPMENT_STATUSES
            and bool(order["tracking_number"])
        )

        if status == "DELIVERED":

            message = "Your order has been delivered."

        elif tracking_available:

            message = STATUS_MESSAGES[status]

        elif status in SHIPMENT_STATUSES:

            message = (
                "Shipment tracking reference is unavailable."
            )

        else:

            message = (
                "Tracking will become available "
                "after the order is shipped."
            )

        current_stage = (
            ORDER_STATUSES.index(status)
            if status in ORDER_STATUSES
            else -1
        )

        timeline = []

        for index, stage in enumerate(ORDER_STATUSES):

            if index < current_stage:
                state = "COMPLETED"

            elif index == current_stage:
                state = "CURRENT"

            else:
                state = "PENDING"

            timeline.append({
                "stage": stage,
                "state": state
            })

        return {
            "success": True,
            "order_id": order["order_id"],
            "product_name": order["product_name"],
            "status": status,
            "tracking_available": tracking_available,
            "tracking_number": (
                order["tracking_number"]
                if tracking_available
                else None
            ),
            "order_date": order["order_date"],
            "expected_delivery": (
                None if status == "DELIVERED"
                else order["expected_delivery"]
            ),
            "ponr_reached": order["ponr_reached"],
            "modification_allowed": (
                order["modification_allowed"]
            ),
            "timeline": timeline,
            "message": message
        }


# Shared order service instance.
order_service = OrderService()
